"""Local model metadata, input fingerprints and architecture checks."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from .common import (
    AUXILIARY_MODEL_KEYS,
    LAYER_KEYS,
    MODULE_KEYS,
    Review,
    _identity,
    _path,
)


_TOKENIZER_SUFFIXES = {".json", ".model", ".txt", ".jinja"}
_MODEL_SUFFIXES = _TOKENIZER_SUFFIXES | {".safetensors", ".bin"}


def _record_files(review, paths, suffixes):
    for path in sorted(paths):
        if path.is_file() and path.suffix in suffixes:
            review.inputs[str(path)] = _identity(path)


def _local_model(source: str, root: Path, revision=None) -> Path | None:
    candidate = _path(source, root)
    if candidate.is_dir():
        return candidate
    if source.startswith(("/", ".", "~")):
        return None
    for base in os.environ.get("KNOW_SURGERY_MODEL_ROOTS", "").split(os.pathsep):
        if base:
            for suffix in (source, source.rsplit("/", 1)[-1]):
                candidate = _path(base, root) / suffix
                if (candidate / "config.json").is_file():
                    return candidate.resolve()
    try:
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(source, "config.json", revision=revision)
        if isinstance(cached, str):
            return Path(cached).parent.resolve()
    except (ImportError, OSError, ValueError):
        pass
    return None


def inspect_model(review: Review):
    """Read local checkpoint and tokenizer files without loading weights."""
    config, root = review.config, review.root
    model_args = (config.get("model") or {}).get("model_args") or {}
    source = str(model_args.get("pretrained_model_name_or_path") or "")
    model_dir = (
        _local_model(source, root, model_args.get("revision")) if source else None
    )
    metadata = {}
    if model_dir and (model_dir / "config.json").is_file():
        try:
            metadata = json.loads(
                (model_dir / "config.json").read_text(encoding="utf-8")
            )
            if not isinstance(metadata, dict):
                raise ValueError("config.json must contain an object")
        except (OSError, ValueError) as exc:
            review.issue(
                "model_metadata_invalid",
                "model",
                str(exc),
                "模型配置读取失败：" + str(exc),
            )
            metadata = {}
        # The text tower supplies editing layers for supported multimodal models.
        metadata = metadata.get("text_config", metadata)
        _record_files(review, model_dir.iterdir(), _MODEL_SUFFIXES)
    # Tokenizers/processors can live outside the model directory. Their files
    # affect token boundaries and must invalidate a previous parameter review.
    for component in ("tokenizer_args", "processor_args"):
        args = (config.get("model") or {}).get(component) or {}
        component_source = args.get("pretrained_model_name_or_path")
        local = (
            _local_model(str(component_source), root, args.get("revision"))
            if component_source
            else None
        )
        if local and local != model_dir:
            _record_files(review, local.iterdir(), _TOKENIZER_SUFFIXES)

    auxiliary_models = inspect_auxiliary_models(review)
    depth = inspect_depth(review, metadata)
    return (
        {
            "source": source,
            "local_path": str(model_dir) if model_dir else None,
            "model_type": metadata.get("model_type"),
            "num_hidden_layers": depth,
        },
        metadata,
        auxiliary_models,
    )


def inspect_auxiliary_models(review: Review):
    """Collect the encoder and other checkpoints actually selected by the editor."""
    params, root = review.params, review.root
    auxiliary_models = []
    for key in AUXILIARY_MODEL_KEYS:
        value = params.get(key)
        if not value:
            continue
        if review.archive_auxiliaries and key in {
            "scope_model_name_or_path",
            "counterfactual_model_name_or_path",
        }:
            continue  # A self-contained archive supplies both trained models.
        # Lexical IKE does not load its inherited sentence encoder setting.
        if (
            key == "sentence_model_name"
            and params.get("retrieval_backend") == "token_overlap"
        ):
            continue
        local = _local_model(str(value), root)
        auxiliary_models.append(
            {
                "key": "trainer.method_args." + key,
                "source": str(value),
                "local_path": str(local) if local else None,
            }
        )
        if local is None:
            explicit_path = str(value).startswith(("/", ".", "~"))
            review.issue(
                "auxiliary_model_missing"
                if explicit_path
                else "auxiliary_model_unresolved",
                "trainer.method_args." + key,
                "Auxiliary model is unavailable locally. Select a complete local model before execution; no retrieval fallback is allowed.",
                "本地尚未找到辅助模型，请在运行前选择完整模型；不能自动退回其他检索方式。",
                warning=not explicit_path,
            )
        else:
            # SentenceTransformer pooling/tokenizer settings can be nested.
            # Replacing either these settings or weights invalidates review.
            _record_files(review, local.rglob("*"), _MODEL_SUFFIXES)
    return auxiliary_models


def inspect_depth(review: Review, metadata):
    """Check that an editor can review its layer indices against a known depth."""
    config, params = review.config, review.params
    depth = metadata.get(
        "num_hidden_layers", metadata.get("n_layer", metadata.get("num_layers"))
    )
    needs_layers = review.uses_layers and any(
        params.get(key) is not None for key in LAYER_KEYS
    )
    if type(depth) is not int or depth < 1:
        depth = None
        review.issue(
            "model_metadata_unavailable",
            "model.model_args.pretrained_model_name_or_path",
            "Model depth is unavailable locally. Select a local checkpoint/config before reviewing layers.",
            "尚未读取到模型总层数，请选择本地模型并核对层数。",
            warning=not needs_layers
            and config.get("operation", config.get("mode")) != "edit",
        )
    return depth


def inspect_layers(review: Review, depth):
    """Validate active edit layers and the requested loss readout."""
    params = review.params
    layers = []
    for key in LAYER_KEYS:
        if not review.uses_layers or params.get(key) is None:
            continue
        values = params[key] if isinstance(params[key], list) else [params[key]]
        layers.extend(values)
        if (
            not values
            or any(
                type(value) is not int
                or value < 0
                or (depth is not None and value >= depth)
                for value in values
            )
            or len({str(v) for v in values}) != len(values)
        ):
            review.issue(
                "invalid_layers",
                "trainer.method_args." + key,
                f"Choose distinct zero-based layer indices within 0..{depth - 1 if depth else '?' }.",
                f"请填写互不重复的层号，编号从 0 开始，上限为 {depth - 1 if depth else '待核实'}。",
            )
    if review.method == "ROMEEditor" and len(layers) != 1:
        review.issue(
            "rome_single_layer",
            "trainer.method_args.layers",
            "ROME requires exactly one edit layer.",
            "ROME 必须指定一个编辑层。",
        )
    loss_layer = params.get("v_loss_layer")
    if review.intermediate_loss and (
        type(loss_layer) is not int
        or loss_layer < 0
        or (depth is not None and loss_layer >= depth)
        or any(type(layer) is int and loss_layer < layer for layer in layers)
    ):
        review.issue(
            "invalid_loss_layer",
            "trainer.method_args.v_loss_layer",
            "The intermediate loss layer must exist and be at or after the edit layers.",
            "中间损失读取层必须存在，且不能早于编辑层。",
        )
    return layers


def inspect_module_paths(review: Review, model_type, depth, layers):
    """Check configured module families and indices before loading a model."""
    params = review.params
    module_values = []
    for key in MODULE_KEYS:
        value = params.get(key)
        for item in value if isinstance(value, list) else [value]:
            if isinstance(item, str) and item != "auto":
                module_values.append((key, item))
    for key, value in module_values:
        mismatch = (
            model_type == "gpt2" and value.startswith(("model.layers", "model.norm"))
        ) or (
            model_type in {"qwen2", "llama", "mistral"}
            and value.startswith(("transformer.h", "transformer.ln_f"))
        )
        if mismatch:
            review.issue(
                "module_family_mismatch",
                "trainer.method_args." + key,
                "This module path belongs to another model family; edit the mapping.",
                "该模块路径属于其他模型结构，请修改模块映射。",
            )
        for number in re.findall(r"(?:layers|h)\.(\d+)\.", value):
            if depth is not None and int(number) >= depth:
                review.issue(
                    "module_layer_out_of_range",
                    "trainer.method_args." + key,
                    "The module contains an out-of-range layer index.",
                    "模块路径中的层号超过当前模型范围。",
                )
            elif key == "inner_params" and layers and int(number) not in layers:
                review.issue(
                    "module_layer_mismatch",
                    "trainer.method_args." + key,
                    "The fixed module layer differs from layers; update both together.",
                    "模块路径中的层号与 layers 不一致，请一起修改。",
                )
