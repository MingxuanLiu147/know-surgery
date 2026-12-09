"""Validate repository-backed requests and composed configurations."""

from __future__ import annotations

import json
import os
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

from know_surgery.core.operations import DATASET_ROLES

from ..schemas import ComposeRequest
from .inventory import (
    EVALUATION_SUPPORT,
    CatalogError,
    _declared_unlearning_role,
    _yaml,
)


class RequestValidation:
    """Validate typed request selections and their composed configuration."""

    @staticmethod
    def _require(value: str | None, allowed: set[str], label: str) -> str:
        if not value or value not in allowed:
            raise CatalogError(f"Unknown or missing {label}: {value!r}")
        return value

    def validate_request(self, request: ComposeRequest) -> None:
        snapshot = self.snapshot()
        if request.recipe_id:
            recipe = self.recipe(request.recipe_id)
            if recipe["modality"] != request.modality:
                raise CatalogError(
                    "Recipe modality does not match the request. / 配方模态与请求不一致。"
                )
            if recipe["operation"] != request.operation:
                raise CatalogError("Recipe operation does not match the request.")
            if recipe["status"] != "configured":
                raise CatalogError("Recipe is not currently composable.")
        elif request.experiment:
            experiments = {
                item["id"]: (item["operation"], item["modality"])
                for item in snapshot["experiments"]
            }
            if experiments.get(request.experiment) != (
                request.operation,
                request.modality,
            ):
                raise CatalogError(
                    "Experiment is unknown or belongs to another operation."
                )
        # A model group cannot override an experiment's inline checkpoint path.
        # Refuse an ambiguous cross-model change instead of displaying one model
        # while loading another. Matching-family fine-tuned checkpoints remain valid.
        base_experiment = (
            self.recipe(request.recipe_id)["experiment"]
            if request.recipe_id
            else request.experiment
        )
        if base_experiment and request.model:
            base_config = _yaml(self.configs / "experiment" / f"{base_experiment}.yaml")
            inline_model = base_config.get("model")
            if isinstance(inline_model, dict) and inline_model:
                base_model = next(
                    (
                        value
                        for item in base_config.get("defaults", [])
                        if isinstance(item, dict)
                        for key, value in item.items()
                        if key.replace("override ", "").strip("/") == "model"
                    ),
                    None,
                )
                if base_model and base_model != request.model:
                    raise CatalogError(
                        "This experiment includes model-specific settings. Choose a matching experiment "
                        "or manual composition to change models. / 该实验包含模型专用设置，请选择匹配实验或手动配置。"
                    )
        has_base = bool(request.recipe_id or request.experiment)
        models = {
            item["id"]
            for item in snapshot["models"]
            if item["modality"] == request.modality
        }
        trainers = {
            item["id"]
            for item in snapshot["trainers"][request.operation]
            if item["modality"] == request.modality
        }
        if request.model is not None or not has_base:
            self._require(request.model, models, "model")
        if request.trainer is not None or not has_base:
            self._require(request.trainer, trainers, "trainer")
        if (
            request.modality == "multimodal"
            and request.operation == "unlearning"
            and not has_base
        ):
            raise CatalogError(
                "Use a multimodal benchmark experiment for unlearning. / 多模态遗忘请选择对应基准实验。"
            )
        if request.modality == "multimodal" and request.operation == "inject":
            if request.evaluation is not None:
                raise CatalogError(
                    "Multimodal injection uses its configured probes, not a text evaluation suite. / 多模态注入使用配置中的探针。"
                )
        elif request.evaluation is not None or not has_base:
            evaluations = set(snapshot["evaluations"])
            self._require(request.evaluation, evaluations, "evaluation")
            support = EVALUATION_SUPPORT.get(request.evaluation)
            if support and (
                request.modality != support[0] or request.operation not in support[1]
            ):
                raise CatalogError(
                    f"Evaluation {request.evaluation!r} does not support "
                    f"{request.modality}/{request.operation}; choose a matching evaluation. / "
                    "该评测与当前操作或模态不匹配，请选择对应评测。"
                )
        datasets = {
            item["id"]
            for item in snapshot["datasets"]
            if item["modality"] == request.modality
            and request.operation in item["operations"]
        }
        required_roles = set(DATASET_ROLES[request.operation])
        if not set(request.datasets).issubset(required_roles) or (
            not has_base and set(request.datasets) != required_roles
        ):
            raise CatalogError(
                f"{request.operation} requires dataset roles: {', '.join(sorted(required_roles))}"
            )
        for role, value in request.datasets.items():
            self._require(value, datasets, "dataset")
            declared_role = _declared_unlearning_role(value)
            if request.operation == "unlearning" and declared_role not in (None, role):
                raise CatalogError(
                    f"Dataset {value!r} is declared for {declared_role}, not {role}. / "
                    "遗忘集与保留集的用途不匹配，请检查数据集选择。"
                )
        if request.modality == "multimodal" and request.operation != "edit":
            replacements = {
                "trainer.args.learning_rate": "trainer.args.lr",
                "trainer.args.num_train_epochs": "trainer.args.num_epochs",
                "trainer.args.per_device_train_batch_size": "data.batch_size",
            }
            for key in request.overrides:
                if key.lstrip("+") in replacements:
                    raise CatalogError(
                        f"For multimodal training use {replacements[key.lstrip('+')]}. / 多模态训练请使用该字段。"
                    )
        self._validate_overrides(request.overrides, smoke=request.smoke)

    def validate_composed(self, request: ComposeRequest, resolved_config: str) -> None:
        """Reject known runtime prerequisites after experiment defaults are merged.

        These checks do not load models or certify arbitrary model/method pairs.
        They prevent known mismatches from passing a configuration-only preview.
        """
        config = yaml.safe_load(resolved_config)
        if not isinstance(config, dict):
            raise CatalogError("Expected a composed configuration. / 未得到完整配置。")
        self._validate_local_model_weights(config.get("model") or {})
        data = config.get("data") or {}
        if request.operation == "unlearning" and request.modality == "text":
            scopes = {}
            for role in ("forget", "retain"):
                scope = data.get(role)
                if not isinstance(scope, dict) or not scope:
                    raise CatalogError(
                        f"Unlearning requires explicit {role} data. / 遗忘操作需要分别配置遗忘集与保留集。"
                    )
                # Configuration keys may differ while the same dataset is loaded.
                scopes[role] = [
                    node.get("args", {})
                    for node in scope.values()
                    if isinstance(node, dict) and node.get("handler")
                ]
                for name in scope:
                    declared = _declared_unlearning_role(name)
                    if declared not in (None, role):
                        raise CatalogError(
                            f"Composed {role} data contains {name!r}, declared for {declared}. / "
                            "实验配置中的遗忘集与保留集用途不匹配。"
                        )
            if scopes["forget"] and scopes["forget"] == scopes["retain"]:
                raise CatalogError(
                    "Forget and retain resolve to identical dataset inputs; choose separate scopes. / "
                    "遗忘集与保留集指向相同输入，请分别选择不同的数据范围。"
                )
        if request.modality != "text":
            return
        trainer = config.get("trainer") or {}
        method = trainer.get("method_args") or {}
        handler = trainer.get("handler")
        model = request.model or ""
        source = str(
            (config.get("model") or {})
            .get("model_args", {})
            .get("pretrained_model_name_or_path", "")
        )
        # Prefer the actual source if it explicitly identifies a registered family.
        family_hint = source.rsplit("/", 1)[-1].lower()
        if not family_hint.startswith(("gpt2", "qwen", "llama")):
            family_hint = model.lower()
        if request.operation == "inject" and family_hint.startswith("gpt2"):
            targets = method.get("target_modules")
            foreign_projections = {
                "q_proj",
                "v_proj",
                "k_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            }
            if (
                handler in {"LoRATrainer", "AdaLoRATrainer", "DoRATrainer"}
                and isinstance(targets, list)
                and targets
                and all(
                    isinstance(target, str)
                    and target.rsplit(".", 1)[-1] in foreign_projections
                    for target in targets
                )
            ):
                raise CatalogError(
                    "GPT-2 has no q_proj/v_proj-style modules. Select a GPT-2 experiment "
                    "or set trainer.method_args.target_modules to its actual modules (for example [c_attn]). / "
                    "GPT-2 不包含所选投影层，请使用 GPT-2 实验配置或指定实际模块（如 [c_attn]）。"
                )
        if request.operation != "edit":
            return
        self._validate_statistics_corpus(handler, method)
        checkpoint_field = None
        if handler == "MENDEditor" and method.get("require_pretrained", True):
            checkpoint_field = "edit_network_path"
        elif handler == "SERACEditor":
            checkpoint_field = "archive"
        if checkpoint_field:
            value = method.get(checkpoint_field)
            if not isinstance(value, str) or not value.strip() or value == "???":
                raise CatalogError(
                    f"{handler} requires trainer.method_args.{checkpoint_field}; "
                    "provide its trained auxiliary checkpoint before execution. / "
                    "该方法需要已训练的辅助权重，请先填写对应 checkpoint 路径。"
                )
            if (
                "${" not in value
                and not (self.root / Path(value).expanduser()).is_file()
            ):
                raise CatalogError(
                    f"trainer.method_args.{checkpoint_field} is not an existing local file. / "
                    "辅助权重文件不存在，请检查 checkpoint 路径。"
                )
        if handler not in {
            "ROMEEditor",
            "MEMITEditor",
            "AlphaEditEditor",
            "AnyEditEditor",
        }:
            return
        expected_prefix = (
            "transformer.h."
            if family_hint.startswith("gpt2")
            else "model.layers."
            if family_hint.startswith(("qwen", "llama"))
            else None
        )
        for key in ("rewrite_module_tmp", "layer_module_tmp"):
            value = method.get(key)
            if (
                expected_prefix
                and isinstance(value, str)
                and not value.startswith(expected_prefix)
            ):
                raise CatalogError(
                    f"{key}={value!r} does not match the selected model family; "
                    "choose a model-specific experiment or supply the correct layer mapping. / "
                    "编辑层映射与所选模型不匹配，请使用对应模型的实验配置或修改层映射。"
                )

    @staticmethod
    def _validate_statistics_corpus(handler: str, method: dict[str, Any]) -> None:
        """Reject missing known AnyEdit corpora without collecting statistics."""
        if (
            handler != "AnyEditEditor"
            or not method.get("mom2_adjustment", True)
            or method.get("strategy", "memit") not in {"memit", "memit_are"}
        ):
            return
        corpus = method.get("mom2_dataset", "wikipedia")
        defaults = {
            "wikipedia": "20220301.en",
            "wikitext": "wikitext-103-raw-v1",
        }
        if corpus not in defaults:
            return  # Custom dataset loaders have their own input contracts.
        dataset_config = method.get("mom2_dataset_config") or defaults[corpus]
        hf_home = Path(
            os.getenv("HF_HOME")
            or Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache")
            / "huggingface"
        ).expanduser()
        cache = Path(
            os.getenv("HF_DATASETS_CACHE") or hf_home / "datasets"
        ).expanduser()
        # Prepared HF datasets record their exact configuration and train shard
        # layout here. Lock files, other configurations and old mom2 .npz files
        # are not evidence that the requested corpus is locally available.
        if isinstance(dataset_config, str) and PurePosixPath(dataset_config).parts == (
            dataset_config,
        ):
            for info_path in (cache / corpus / dataset_config).glob(
                "*/*/dataset_info.json"
            ):
                try:
                    info = json.loads(info_path.read_text())
                    train = info.get("splits", {}).get("train", {})
                    if (
                        info.get("config_name") != dataset_config
                        or train.get("num_examples", 0) <= 0
                    ):
                        continue
                    from datasets.naming import filenames_for_dataset_split

                    files = filenames_for_dataset_split(
                        str(info_path.parent),
                        info.get("dataset_name") or info.get("builder_name") or corpus,
                        "train",
                        filetype_suffix="arrow",
                        shard_lengths=train.get("shard_lengths"),
                    )
                    if files and all(
                        Path(file).is_file() and Path(file).stat().st_size > 0
                        for file in files
                    ):
                        return
                except (OSError, ValueError, TypeError, AttributeError):
                    continue
        raise CatalogError(
            f"AnyEdit needs the {corpus}/{dataset_config} statistics corpus. "
            "Prepare its complete train split in the server's Hugging Face datasets cache first. "
            "max_edits limits edited cases, not covariance corpus collection. / "
            f"AnyEdit 需要 {corpus}/{dataset_config} 统计语料，请先准备服务端 "
            "Hugging Face 数据缓存中的完整 train 数据。max_edits 只限制编辑数，"
            "不限制协方差语料；无需提前生成协方差统计。"
        )
