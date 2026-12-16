"""Local asset resolution and reproducible review fingerprints."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from omegaconf import OmegaConf, open_dict

from know_surgery.edit_data import (
    EDITING_DATA_DEFAULTS,
    default_edit_data_path,
    file_sha256,
    resolve_data_path,
)

AUXILIARY_MODEL_KEYS = (
    "sentence_model_name",
    "scope_model_name_or_path",
    "counterfactual_model_name_or_path",
)
ASSET_KEYS = (
    "archive",
    "demonstration_path",
    "memory_path",
    "projection_path",
    "scope_training_path",
    "edit_network_path",
    "preservation_data_path",
    "mom2_data_path",
)
FILE_KEYS = {
    "data_path",
    "data_files",
    "edit_data_path",
    "eval_data_path",
    "benchmark_data_path",
    "train_path",
    "retain_path",
    "forget_path",
    *ASSET_KEYS,
}


def _plain_config(cfg, root: Path) -> dict:
    config = (
        OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
        if OmegaConf.is_config(cfg)
        else OmegaConf.create(cfg)
    )
    # Hydra runtime metadata is not an experimental parameter.
    with open_dict(config):
        if "paths" in config:
            config.paths.work_dir = str(root)
    return OmegaConf.to_container(config, resolve=True)


def _path(value: str, root: Path) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else root / path).resolve()


def _identity(path: Path) -> dict:
    stat = path.stat()
    result = {
        "path": str(path),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "ctime_ns": stat.st_ctime_ns,
    }
    if stat.st_size <= 64 * 1024 * 1024:
        result["sha256"] = file_sha256(path)
    else:
        result["identity_method"] = (
            "size_mtime_ctime; full asset compatibility checked by loader"
        )
    return result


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
    from huggingface_hub import try_to_load_from_cache
    from huggingface_hub.utils import HFValidationError

    try:
        cached = try_to_load_from_cache(source, "config.json", revision=revision)
    except HFValidationError:
        return None
    return Path(cached).parent.resolve() if isinstance(cached, str) else None


def prepare_config(cfg, *, root=None):
    """Resolve configured local data/model roots in memory; never rewrite recipes."""
    root = Path(root or Path.cwd()).resolve()
    with open_dict(cfg):
        if (
            "paths" in cfg
            and OmegaConf.to_container(cfg.paths, resolve=False).get("work_dir")
            == "${hydra:runtime.cwd}"
        ):
            cfg.paths.work_dir = str(root)
        roots = OmegaConf.select(cfg, "paths.data_roots", default=None)
        for group in cfg.get("data", {}).values():
            if not OmegaConf.is_dict(group):
                continue
            for node in group.values():
                if (
                    not OmegaConf.is_dict(node)
                    or node.get("handler") not in EDITING_DATA_DEFAULTS
                ):
                    continue
                args = node.setdefault("args", {})
                path = resolve_data_path(
                    args.get("data_path"),
                    default_edit_data_path(node.handler, args),
                    root=root,
                    data_roots=args.get("data_roots", roots),
                )
                if path is not None:
                    args.data_path = str(path)
        for field in ("model.model_args", "model.tokenizer_args"):
            args = OmegaConf.select(cfg, field)
            if args is None:
                continue
            source = args.get("pretrained_model_name_or_path")
            if source:
                local = _local_model(str(source), root, args.get("revision"))
                if local:
                    args.pretrained_model_name_or_path = str(local)
        model = cfg.get("model")
        if model is not None:
            for key in ("model_path", "processor_path"):
                if model.get(key):
                    local = _local_model(str(model[key]), root)
                    if local:
                        model[key] = str(local)
        params = OmegaConf.select(cfg, "trainer.method_args", default={})
        for key in AUXILIARY_MODEL_KEYS:
            source = params.get(key)
            if source:
                local = _local_model(str(source), root)
                if local:
                    params[key] = str(local)
    return cfg


_TOKENIZER_FILES = {".json", ".model", ".txt", ".jinja"}
_MODEL_FILES = _TOKENIZER_FILES | {".safetensors", ".bin"}


def _record_assets(paths, inputs, suffixes):
    for path in sorted(paths):
        if path.suffix in suffixes and path.is_file():
            inputs[str(path)] = _identity(path)


def inspect_models(model, method, params, root, inputs, issue):
    """Fingerprint model weights, separate tokenizers and active auxiliary assets."""
    auxiliary_models = []
    model_args = model.get("model_args", {})
    source = str(
        model_args.get("pretrained_model_name_or_path") or model.get("model_path") or ""
    )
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
            issue(
                "model_metadata_invalid",
                "model",
                str(exc),
                "模型配置读取失败：" + str(exc),
            )
            metadata = {}
        # The text tower supplies editing layers for supported multimodal models.
        index = model_dir / "model.safetensors.index.json"
        if index.is_file():
            try:
                weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
                if not isinstance(weight_map, dict) or not weight_map:
                    raise ValueError("Expected a nonempty safetensors weight map")
                shards = set(weight_map.values())
                if any(
                    not isinstance(name, str) or Path(name).name != name
                    for name in shards
                ):
                    raise ValueError("Expected local shard filenames in the weight map")
                missing = [name for name in shards if not (model_dir / name).is_file()]
                if missing:
                    issue(
                        "missing_model_shards",
                        "model",
                        f"Missing weight shards: {sorted(missing)}",
                        "本地权重分片不完整。",
                    )
            except (OSError, TypeError, ValueError, KeyError) as exc:
                issue("model_index_invalid", "model", str(exc), "模型索引读取失败。")
        metadata = metadata.get("text_config", metadata)
        _record_assets(model_dir.iterdir(), inputs, _MODEL_FILES)
    for component in ("tokenizer_args", "processor_args"):
        args = model.get(component, {})
        component_source = args.get("pretrained_model_name_or_path")
        if component == "processor_args":
            component_source = component_source or model.get("processor_path")
        if component_source and component_source != source:
            local = _local_model(str(component_source), root, args.get("revision"))
            if local and local != model_dir:
                _record_assets(local.iterdir(), inputs, _TOKENIZER_FILES)
    archive_auxiliaries = method == "SERACEditor" and bool(params.get("archive"))
    for key in AUXILIARY_MODEL_KEYS:
        value = params.get(key)
        if not value:
            continue
        if archive_auxiliaries and key in {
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
            issue(
                "auxiliary_model_missing"
                if explicit_path
                else "auxiliary_model_unresolved",
                "trainer.method_args." + key,
                "Auxiliary model is unavailable locally. Select a complete local model before execution; no retrieval fallback is allowed.",
                "本地尚未找到辅助模型，请在运行前选择完整模型；不能自动退回其他检索方式。",
                warning=not explicit_path,
            )
        else:
            _record_assets(local.rglob("*"), inputs, _MODEL_FILES)
    return source, model_dir, metadata, auxiliary_models


def review_digest(config, inputs):
    """Hash semantic configuration and file identities, excluding invocation metadata."""

    def semantic_config(value):
        if isinstance(value, dict):
            return {
                key: semantic_config(item)
                for key, item in value.items()
                if key
                not in {
                    "invocation_command",
                    "task_name",
                    "hydra",
                    "output_dir",
                    "work_dir",
                    "logging_dir",
                    "reviewed_config_hash",
                }
            }
        if isinstance(value, list):
            return [semantic_config(item) for item in value]
        return value

    semantic = semantic_config(config)
    identity = {"schema_version": "1.0", "configuration": semantic, "inputs": inputs}
    digest = hashlib.sha256(
        json.dumps(
            identity, sort_keys=True, ensure_ascii=False, allow_nan=False
        ).encode()
    ).hexdigest()
    return digest
