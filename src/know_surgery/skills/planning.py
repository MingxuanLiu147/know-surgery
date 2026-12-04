"""Build operation-aware surgery plans and bind checked source cases."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable

import yaml

from know_surgery.resources import resource_root
from .io import _records, config_path, input_path, recipe_rows

OPERATIONS = {"unlearning", "inject", "edit"}

KNOWN_METHODS = (
    "GradAscent",
    "GradDiff",
    "NPO",
    "SimNPO",
    "RMU",
    "PDU",
    "LoRA",
    "DoRA",
    "AdaLoRA",
    "LoReFT",
    "FT",
    "ROME",
    "MEMIT",
    "MEND",
    "GRACE",
    "WISE",
    "IKE",
    "SERAC",
    "AlphaEdit",
    "UNKE",
    "AnyEdit",
)

LONG_TEXT_MARKERS = (
    "long text",
    "long-form",
    "long form",
    "unstructured",
    "free text",
    "长文本",
    "非结构化",
    "自由文本",
)


def _operation_from_intent(text: str) -> str:
    lowered = text.lower()
    if any(
        token in lowered
        for token in (
            "rome",
            "memit",
            "counterfact",
            "replace",
            "update",
            "edit",
            "修改",
            "替换",
            "编辑",
        )
    ):
        return "edit"
    if any(
        token in lowered
        for token in (
            "unlearn",
            "forget",
            "remove knowledge",
            "delete knowledge",
            "遗忘",
            "删除知识",
        )
    ):
        return "unlearning"
    if any(
        token in lowered
        for token in (
            "inject",
            "fine-tune",
            "finetune",
            "add knowledge",
            "注入",
            "新增知识",
        )
    ):
        return "inject"
    raise ValueError(
        "Cannot determine operation; specify --operation unlearning|inject|edit"
    )


def _model_from_intent(text: str, *, root=None) -> str:
    root = root or resource_root()
    lowered = text.lower().replace("_", "-")
    # Honor explicit registered Llama IDs before size/family fallbacks.
    for path in sorted(
        (root / "configs/model").glob("Llama*.yaml"),
        key=lambda path: (-len(path.stem), path.stem),
    ):
        if re.search(
            r"(?<![a-z0-9])" + re.escape(path.stem.lower()) + r"(?![a-z0-9])",
            lowered,
        ):
            return path.stem
    for model in (
        "Qwen2.5-VL-3B",
        "Qwen2VL-2B",
        "Qwen2VL-7B",
        "Qwen3-VL-4B",
        "LLaVA-1.5-7B",
    ):
        if re.sub(r"[^a-z0-9]", "", model.lower()) in re.sub(r"[^a-z0-9]", "", lowered):
            return model
    if "deepseek" in lowered and "7b" in lowered:
        return "DeepSeek-R1-Distill-Qwen-7B"
    if re.search(r"(?:qwen(?:2\.5)?|qwen25).{0,12}7b", lowered):
        return "Qwen2.5-7B-Instruct"
    if re.search(r"llama[ -]?2.{0,12}7b", lowered):
        return "Llama-2-7b-chat-hf" if "chat" in lowered else "Llama-2-7b-hf"
    if "gemma" in lowered and "7b" in lowered:
        return "gemma-7b-it"
    if "zephyr" in lowered and "7b" in lowered:
        return "zephyr-7b-beta"
    if "qwen2.5-1.5b" in lowered or "qwen25-1.5b" in lowered:
        if re.search(r"qwen(?:2\.5|25)-1\.5b\s+base\b", lowered):
            return "Qwen2.5-1.5B"
        return "Qwen2.5-1.5B-Instruct"
    if "qwen2.5-3b" in lowered or "qwen25-3b" in lowered:
        return "Qwen2.5-3B-Instruct"
    if "llama-3.2-1b" in lowered:
        return "Llama-3.2-1B-Instruct"
    if "gpt2" in lowered or "gpt-2" in lowered:
        return "gpt2"
    if re.search(r"\b7b\b", lowered):
        return "Qwen2.5-7B-Instruct"
    if "wikidyk" in lowered:
        return "Qwen2.5-1.5B"
    return "gpt2"


def _is_long_text(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in LONG_TEXT_MARKERS)


def _dataset_from_intent(text: str, operation: str) -> tuple[str, str]:
    lowered = text.lower()
    workbench_datasets = {
        "unlearning": ("TOFU_workbench_forget", "fact"),
        "inject": ("RuleTaker_workbench_inject", "rule"),
        "edit": ("CounterFact_workbench_edit", "fact"),
    }
    dataset_id, knowledge_type = workbench_datasets[operation]
    if dataset_id.lower() in lowered:
        return dataset_id, knowledge_type
    if operation == "edit" and "zsre" in lowered:
        return (
            ("LEME_zsre_edit", "free_text")
            if "leme" in lowered
            else ("ZSRE_edit", "fact")
        )
    if operation == "edit" and "akew" in lowered:
        return "AKEW_counterfact_unstructured_edit", "free_text"
    if operation == "edit" and "leme" in lowered:
        return "LEME_counterfact_edit", "free_text"
    if operation == "edit" and (
        "unke" in lowered or "anyedit" in lowered or _is_long_text(text)
    ):
        return "UnKE_edit", "free_text"
    if "counterfact" in lowered:
        return "CounterFact_edit", "fact"
    if operation == "inject" and "wikidyk" in lowered:
        return "WikiDYK_train_inject", "fact"
    if "tofu" in lowered:
        return "TOFU_workbench_forget", "fact"
    if "ruletaker" in lowered or "rule" in lowered or "规则" in lowered:
        return "RuleTaker_train_inject", "rule"
    if "wikihow" in lowered or "procedure" in lowered or "过程" in lowered:
        return "WikiHow_train_inject", "procedural"
    defaults = {
        "unlearning": ("TOFU_workbench_forget", "fact"),
        "inject": ("Alpaca_inject", "free_text"),
        "edit": ("CounterFact_edit", "fact"),
    }
    return defaults[operation]


def _methods_from_intent(text: str, operation: str, *, root=None) -> list[str]:
    root = root or resource_root()
    # The dataset ID and benchmark name can appear beside an explicit editor.
    lowered = re.sub(r"\bunke(?:_edit|bench|\s+dataset)\b", "", text.lower())
    found = sorted(
        (
            method
            for method in KNOWN_METHODS
            if re.search(
                r"(?<![a-z])" + re.escape(method.lower()) + r"(?![a-z])", lowered
            )
        ),
        key=lambda method: lowered.index(method.lower()),
    )
    if found:
        return found
    if operation == "inject" and any(
        marker in lowered
        for marker in (
            "representation fine-tuning",
            "representation finetuning",
            "representation tuning",
            "representational fine-tuning",
            "表示微调",
            "表征微调",
        )
    ):
        return ["LoReFT"]
    if _is_long_text(text):
        if operation == "inject":
            return ["LoReFT"]
        if operation == "edit":
            return [
                method
                for method in ("UNKE", "AnyEdit")
                if (root / "configs/trainer/edit" / f"{method}.yaml").is_file()
            ]
    return {"unlearning": ["NPO"], "inject": ["LoRA"], "edit": ["FT"]}[operation]


def _num_cases(text: str) -> int:
    match = re.search(
        r"(?<!\d)(\d+)\s*(?:(?:edits?|cases?|samples?|records?|facts?)\b|条|个\s*(?:样本|记录|事实))",
        text,
        flags=re.I,
    )
    if match is None:
        match = re.search(
            r"\b(?:edit|inject|unlearn|forget|update|replace)\s+(\d+)\b",
            text,
            flags=re.I,
        )
    return max(1, int(match.group(1))) if match else 1


def _task_name(plan: dict[str, Any], method: str, *, prefix: str = "skill") -> str:
    explicit = plan.get("overrides", {}).get("task_name")
    if explicit:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", str(explicit)):
            raise ValueError("Invalid task_name in plan overrides.")
        return f"{explicit}_{method.lower()}"
    raw = f"{prefix}_{plan['operation']}_{method}_{plan['num_cases']}".lower()
    return re.sub(r"[^a-z0-9_-]+", "_", raw).strip("_")


def _experiments(
    model: str,
    dataset: str,
    methods: Iterable[str],
    operation: str | None = None,
    *,
    root=None,
) -> dict[str, str | None]:
    root = root or resource_root()
    result: dict[str, str | None] = {}
    for method in methods:
        experiment = None
        if dataset == "CounterFact_edit" and model == "Qwen2.5-1.5B-Instruct":
            if method == "ROME":
                experiment = "edit/counterfact/qwen25_1_5b_rome_100"
            elif method == "MEMIT":
                experiment = "edit/counterfact/qwen25_1_5b_memit_100"
            elif method == "FT":
                experiment = "edit/model_coverage/qwen25_1_5b_ft_counterfact"
        elif dataset == "CounterFact_edit" and model == "gpt2":
            candidates = {
                "FT": "edit/counterfact/workbench",
                "ROME": "edit/counterfact/gpt2_rome_real",
                "MEMIT": "edit/counterfact/gpt2_memit_real",
                "IKE": "edit/model_coverage/gpt2_ike_counterfact",
                "SERAC": "edit/model_coverage/gpt2_serac_counterfact",
            }
            experiment = candidates.get(method)
        elif dataset == "Alpaca_inject" and model == "Qwen2.5-7B-Instruct":
            candidates = {
                "LoRA": "inject/alpaca/default",
                "DoRA": "inject/alpaca/dora",
                "AdaLoRA": "inject/alpaca/adalora",
                "LoReFT": "inject/alpaca/qwen25_7b_loreft",
            }
            experiment = candidates.get(method)
        elif dataset == "UnKE_edit" and model == "Qwen2.5-7B-Instruct":
            candidates = {
                "AnyEdit": "edit/unke/anyedit",
                "ROME": "edit/unke/rome",
                "MEMIT": "edit/unke/memit",
                "AlphaEdit": "edit/unke/alphaedit",
            }
            experiment = candidates.get(method)
        elif (
            dataset == "AKEW_counterfact_unstructured_edit"
            and model == "Qwen2.5-7B-Instruct"
            and method == "AnyEdit"
        ):
            experiment = "edit/akew/anyedit"
        elif (
            dataset == "LEME_counterfact_edit"
            and model == "Qwen2.5-7B-Instruct"
            and method == "MEMIT"
        ):
            experiment = "edit/leme/memit"
        if experiment is None:
            for row in recipe_rows(root):
                if (operation is None or row.get("operation") == operation) and (
                    Path(row.get("model", "")).stem == model
                    and Path(row.get("method", "")).stem
                    in {
                        method,
                        f"{method}_Official",
                        f"{method}Official",
                        f"{method}_official",
                    }
                    and any(
                        Path(value).stem == dataset
                        for value in row.get("datasets", {}).values()
                    )
                ):
                    experiment = row["experiment"]
                    break
        result[method] = experiment
    return result


def _bind_plan_cases(
    plan: dict[str, Any], source: Path, plan_path: Path, *, root=None
) -> None:
    """Bind validated custom cases to explicit generic adapters and immutable inputs."""
    from know_surgery.data_contract import build_cases

    root = root or resource_root()
    cases, manifest = build_cases(_records(source), plan["operation"])
    if plan.get("modality", "text") == "multimodal":
        if plan["operation"] != "inject":
            raise ValueError(
                "Custom multimodal cases currently support injection; use a benchmark recipe for editing/unlearning."
            )
        from PIL import Image

        for index, case in enumerate(cases):
            images = case.get("images") or (
                [case["image"]] if case.get("image") else []
            )
            if not isinstance(images, list) or not images:
                raise ValueError(f"Case {index} requires image or images.")
            resolved = []
            for image_path in images:
                path = Path(image_path)
                if not path.is_absolute():
                    path = source.parent / path
                with Image.open(path) as image:
                    image.verify()
                resolved.append(str(path.resolve()))
            case["images"] = resolved
            case.pop("image", None)
    if plan["operation"] == "edit" and set(plan["methods"]) & {
        "ROME",
        "MEMIT",
        "AlphaEdit",
        "AnyEdit",
    }:
        if any(
            not isinstance(case.get("subject"), str) or not case["subject"].strip()
            for case in cases
        ):
            raise ValueError(
                "The selected rank editor requires an explicit subject for every case."
            )
    roles = (
        ("forget", "retain")
        if plan["operation"] == "unlearning"
        else ("edit",)
        if plan["operation"] == "edit"
        else ("train",)
    )
    inputs = {}
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    for role in roles:
        selected = [case for case in cases if case["dataset_role"] == role]
        if len(selected) < plan["num_cases"]:
            raise ValueError(
                f"Requested {plan['num_cases']} cases but {role} contains {len(selected)}."
            )
        selected = selected[: plan["num_cases"]]
        path = plan_path.with_name(plan_path.stem + f".{role}.jsonl")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "".join(json.dumps(case, ensure_ascii=False) + "\n" for case in selected)
        )
        inputs[role] = {
            "path": str(path.relative_to(root))
            if path.is_relative_to(root)
            else str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "records": len(selected),
            "source_sha256": source_hash,
        }
    kinds = {case["knowledge_type"] for case in cases}
    if len(kinds) == 1:
        plan["knowledge_type"] = kinds.pop()
    plan["inputs"] = inputs
    plan["warnings"].append(
        "Custom cases use canonical adapters; original dataset_id records the selected logical dataset. "
        f"Missing probes: {', '.join(manifest['missing_probes']) or 'none'}."
    )


def build_plan(args: argparse.Namespace, *, root: Path) -> dict[str, Any]:
    """Build a reviewable plan from registered components and optional cases."""
    operation = args.operation or _operation_from_intent(args.intent)
    if operation not in OPERATIONS:
        raise ValueError(f"Unsupported operation: {operation}")
    model = args.model_id or _model_from_intent(args.intent, root=root)
    modality = getattr(args, "modality", None)
    if modality is None:
        model_config = yaml.safe_load(
            (root / "configs/model" / f"{model}.yaml").read_text()
        )
        modality = (
            "multimodal"
            if model_config.get("model_family")
            or any(
                word in args.intent.lower()
                for word in ("multimodal", "image-text", "多模态", "图文")
            )
            else "text"
        )
    if (
        modality == "multimodal"
        and args.model_id is None
        and model == "gpt2"
        and not re.search(r"gpt[ -]?2", args.intent, flags=re.I)
    ):
        model = "Qwen2.5-VL-3B"
    dataset, knowledge_type = _dataset_from_intent(args.intent, operation)
    dataset = args.dataset_id or dataset
    methods = (
        [method.strip() for method in args.methods.split(",")]
        if args.methods
        else _methods_from_intent(args.intent, operation, root=root)
    )
    if modality == "multimodal":
        knowledge_type = "multimodal"
        dataset = (
            args.dataset_id
            or {
                "inject": "Canonical_MM_inject",
                "edit": "MMEdit_VQA",
                "unlearning": "MLLMU_Bench_unlearn",
            }[operation]
        )
        explicit_methods = (
            methods
            if args.methods
            else [
                method
                for method in KNOWN_METHODS
                if re.search(
                    r"(?<![a-z])" + re.escape(method.lower()) + r"(?![a-z])",
                    args.intent.lower(),
                )
            ]
        )
        if explicit_methods:
            methods = [
                method
                if method.startswith("MM")
                else (
                    "MM_LoRA"
                    if operation == "inject" and method == "LoRA"
                    else "MM_LORA"
                    if operation == "edit" and method == "LoRA"
                    else f"MM_{method}"
                    if operation == "edit"
                    else f"MM{method}"
                )
                for method in explicit_methods
            ]
        else:
            methods = [
                {"inject": "MM_LoRA", "edit": "MM_LORA", "unlearning": "MMGradAscent"}[
                    operation
                ]
            ]
    num_cases = (
        args.num_cases if args.num_cases is not None else _num_cases(args.intent)
    )
    if num_cases < 1:
        raise ValueError("num_cases must be positive")
    evaluators = {
        "unlearning": ["forget_efficacy", "retention", "privacy", "utility"],
        "inject": ["task_accuracy", "knowledge_retention"],
        "edit": ["reliability", "generalization", "locality", "portability"],
    }[operation]
    if operation == "inject" and dataset == "WikiDYK_train_inject":
        evaluators = ["acquisition", "generalization", "retention"]
    if modality == "multimodal" and operation == "inject":
        evaluators = [
            "train_tf_token_accuracy_before_after",
            "retain_tf_token_accuracy_before_after",
        ]
    warnings = []
    if args.model_id is None and model == "gpt2" and "gpt" not in args.intent.lower():
        warnings.append("No model was explicit; selected GPT-2.")
    lowered_intent = args.intent.lower()
    if (
        model == "Qwen2.5-7B-Instruct"
        and re.search(r"\b7b\b", lowered_intent)
        and not any(
            family in lowered_intent
            for family in ("qwen", "llama", "deepseek", "gemma", "zephyr")
        )
    ):
        warnings.append(
            "Only the 7B size was explicit; selected Qwen2.5-7B-Instruct because registered long-text recipes target it."
        )
    experiments = _experiments(model, dataset, methods, operation, root=root)
    if (
        modality == "multimodal"
        and operation == "unlearning"
        and model == "Qwen2.5-VL-3B"
        and dataset == "MLLMU_Bench_unlearn"
    ):
        recipes = {
            "MMGradAscent": "mllmu_ga_qwen25vl3b",
            "MMGradDiff": "mllmu_mip_qwen25vl3b",
            "MMNPO": "mllmu_npo_rt_qwen25vl3b",
            "MMManu": "manu_mip_qwen25vl3b_mllmu",
            "MMVKD": "vkd_qwen25vl3b_mllmu",
        }
        for method in methods:
            if method in recipes:
                experiments[method] = "unlearn/multimodal/" + recipes[method]
    if args.dataset_id:
        kinds = {
            kind
            for row in recipe_rows(root)
            if any(
                Path(value).stem == dataset
                for value in row.get("datasets", {}).values()
            )
            for kind in row.get("knowledge_types", [])
        }
        if len(kinds) == 1:
            knowledge_type = kinds.pop()
    for method, experiment in experiments.items():
        if experiment is None:
            warnings.append(
                f"{method} has no curated exact recipe for this model/dataset; manual compose is required."
            )
    if model == "Qwen2.5-7B-Instruct":
        warnings.append(
            "Check the local Qwen2.5-7B model path and available GPU memory before running."
        )
    if operation == "inject" and "LoReFT" in methods:
        warnings.append("LoReFT requires pyreft and the ReFT data collator.")
    if operation == "edit" and any(method.upper() == "UNKE" for method in methods):
        if not (root / "src/trainer/edit/unke_editor.py").is_file():
            raise ValueError(
                "The UnKE editor is unavailable in this distribution. "
                "Use AnyEdit with MEMIT or AlphaEdit for UnKEBench records."
            )
        warnings.append("UNKE requires preservation data.")
    if operation == "edit" and "AnyEdit" in methods:
        warnings.append(
            "AnyEdit MEMIT/AlphaEdit backends require method-specific statistics when enabled."
        )
    if modality == "multimodal" and operation == "inject":
        warnings.append(
            "Multimodal injection requires local image-text cases; review target and retention probes separately."
        )
    sequence = ["plan-surgery", "inspect-repo"]
    if modality == "multimodal":
        sequence.append("add-multimodal-case")
    if re.search(
        r"\b(?:new|add|onboard|register)\b.{0,32}\bdataset\b", args.intent, flags=re.I
    ):
        sequence.append("add-dataset")
    sequence.extend(["normalize-knowledge", "build-cases", "smoke-test"])
    sequence.extend(
        {"unlearning": ["run-unlearn"], "inject": ["run-inject"], "edit": ["run-edit"]}[
            operation
        ]
    )
    if len(methods) > 1:
        sequence.extend(["aggregate-results", "compare-methods"])
    sequence.extend(["generate-report", "reproduce-run"])
    payload = {
        "schema_version": "1.0",
        "intent": args.intent,
        "operation": operation,
        "modality": modality,
        "knowledge_type": knowledge_type,
        "model_id": model,
        "dataset_id": dataset,
        "methods": methods,
        "num_cases": num_cases,
        "evaluators": evaluators,
        "experiments": experiments,
        "overrides": {},
        "steps": [
            {
                "skill": name,
                "status": "completed" if name == "plan-surgery" else "ready",
                "reason": "Workflow steps selected for the requested operation.",
            }
            for name in sequence
        ],
        "warnings": warnings,
        "requires_confirmation": True,
    }
    for kind, ids in (
        ("model", [model]),
        ("data/datasets", [dataset]),
        (
            "trainer",
            [
                (
                    "edit/"
                    if operation == "edit"
                    else "inject/"
                    if operation == "inject"
                    else ""
                )
                + m
                for m in methods
            ],
        ),
    ):
        for component in ids:
            config_path(root, kind, component)
    model_config = yaml.safe_load(
        (root / "configs/model" / f"{model}.yaml").read_text()
    )
    model_modality = (
        "text"
        if model_config.get("model_args") and model_config.get("tokenizer_args")
        else "multimodal"
    )
    if model_modality != modality:
        raise ValueError("Model does not match the selected modality.")
    if any(method.startswith("MM") != (modality == "multimodal") for method in methods):
        raise ValueError("Method does not match the selected modality.")
    if modality == "multimodal" and operation == "unlearning":
        from mm_registry import get_mm_algorithm

        for method in methods:
            get_mm_algorithm(method)
    dataset_config = yaml.safe_load(
        (root / "configs/data/datasets" / f"{dataset}.yaml").read_text()
    )
    dataset_is_mm = bool(dataset_config.get("benchmark")) or any(
        isinstance(value, dict)
        and str(value.get("handler", "")).startswith(("MM", "VLKEB"))
        for value in dataset_config.values()
    )
    if dataset_is_mm != (modality == "multimodal"):
        raise ValueError("Dataset does not match the selected modality.")
    if getattr(args, "cases", None):
        _bind_plan_cases(
            payload,
            input_path(args.cases, root),
            input_path(args.output, root),
            root=root,
        )
    return payload
