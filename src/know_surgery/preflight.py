"""Shared, offline configuration review before model surgery.

Defaults are candidates, not architecture adaptation. A review digest records
the exact parameters and local inputs a user checked. No weights are loaded,
downloaded, edited or trained while producing this report.
"""

from __future__ import annotations

from pathlib import Path

from omegaconf import OmegaConf, open_dict
from omegaconf.errors import OmegaConfBaseException

from know_surgery.edit_data import (
    EDITING_DATA_DEFAULTS,
    default_edit_data_path,
    resolve_data_path,
)

from .checks import datasets, method, model, statistics
from .checks.common import AUXILIARY_MODEL_KEYS, MODULE_KEYS, PreflightError, Review
from .checks.common import (
    ASSET_KEYS as ASSET_KEYS,
    FILE_KEYS as FILE_KEYS,
    LAYER_KEYS as LAYER_KEYS,
    LAYERLESS_EDITORS as LAYERLESS_EDITORS,
)
from .checks.common import _identity as _identity, _path as _path
from .checks.digest import review_digest
from .checks.model import _local_model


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
        params = OmegaConf.select(cfg, "trainer.method_args", default={})
        for key in AUXILIARY_MODEL_KEYS:
            source = params.get(key)
            if source:
                local = _local_model(str(source), root)
                if local:
                    params[key] = str(local)
    return cfg


def inspect_configuration(cfg, *, root=None) -> dict:
    """Return effective parameters, input identities and actionable review issues."""
    root = Path(root or Path.cwd()).resolve()
    try:
        config = _plain_config(cfg, root)
    except (ValueError, TypeError, KeyError, OmegaConfBaseException) as exc:
        raise PreflightError(
            f"Cannot resolve configuration / 无法展开配置: {exc}"
        ) from exc

    review = Review(root, config)
    model_info, metadata, auxiliary_models = model.inspect_model(review)
    depth = model_info["num_hidden_layers"]
    layers = model.inspect_layers(review, depth)
    parameters = method.review_parameters(review)
    model.inspect_module_paths(review, model_info["model_type"], depth, layers)
    datasets.inspect_inputs(review)
    dataset_reports = datasets.inspect_datasets(review)
    method.inspect_required_archives(review)
    method.inspect_mend_archive(review)
    method.inspect_edit_resume(review)
    method.inspect_serac_archive(review)
    method.inspect_demonstrations(review)
    statistics.inspect_statistics(review, metadata)
    role_audit = datasets.inspect_roles(review)
    return {
        "schema_version": "1.0",
        "valid": not review.errors,
        "review_hash": review_digest(config, review.inputs),
        "model": model_info,
        "method": review.method,
        "operation": config.get("operation", config.get("mode")),
        "parameters": parameters,
        "datasets": dataset_reports,
        "role_audit": role_audit,
        "auxiliary_models": auxiliary_models,
        "inputs": review.inputs,
        "errors": review.errors,
        "warnings": review.warnings,
        "requires_confirmation": True,
        "module_check": "checked against actual model modules before editing",
    }


def require_review(report: dict, reviewed_hash: str | None) -> None:
    """Reject invalid or unreviewed parameters; confirmation cannot bypass errors."""
    if not report["valid"]:
        raise PreflightError(
            "Preflight failed / 运行前检查未通过:\n"
            + "\n".join(
                f"{issue['key']}: {issue['en']} / {issue['zh']}"
                for issue in report["errors"]
            )
        )
    if reviewed_hash != report["review_hash"]:
        raise PreflightError(
            "Review the actual model, method, layers and data with --preflight, then pass --reviewed-config <review_hash>. Changing inputs invalidates the review. / 请先预检、检查并修改层数等参数，再明确确认当前配置；参数或输入变化后须重新确认。"
        )


def validate_model_modules(cfg, model) -> None:
    """Verify configured module paths on the loaded model before any update."""
    params = cfg.trainer.get("method_args", {})
    layers = params.get("layers", [])
    for key in MODULE_KEYS:
        value = params.get(key)
        if not isinstance(value, str) or not value or value == "auto":
            continue
        paths = [value.format(layer) for layer in layers] if "{}" in value else [value]
        for path in paths:
            try:
                model.get_submodule(path)
            except (AttributeError, KeyError) as exc:
                raise PreflightError(
                    f"Configured module {key}={path} does not exist in this model. / 当前模型不存在该模块，请修改配置。"
                ) from exc
