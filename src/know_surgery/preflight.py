"""Shared, offline configuration review before model surgery.

Defaults are candidates, not architecture adaptation. A review digest records
the exact parameters and local inputs a user checked. No weights are loaded,
downloaded, edited or trained while producing this report.
"""

from __future__ import annotations

import re
import shlex
from pathlib import Path

from omegaconf.errors import OmegaConfBaseException

from .core.review import (
    ASSET_KEYS,
    _plain_config,
    inspect_models,
    prepare_config,
    review_digest,
)
from .core.review_data import inspect_data, inspect_roles
from .core.review_methods import check_archives, check_method, check_resume

__all__ = [
    "PreflightError",
    "prepare_config",
    "inspect_configuration",
    "require_review",
    "validate_model_modules",
]


LAYER_KEYS = ("layers", "edit_layers", "layer", "layer_id")
LAYERLESS_EDITORS = {"IKEEditor", "SERACEditor"}
MODULE_KEYS = (
    "rewrite_module_tmp",
    "layer_module_tmp",
    "mlp_module_tmp",
    "inner_params",
    "ln_f_module",
    "lm_head_module",
)


class PreflightError(ValueError):
    """The configuration or its user review cannot be used for execution."""


def _review_layers(config, method, params, metadata, issue):
    depth = metadata.get(
        "num_hidden_layers", metadata.get("n_layer", metadata.get("num_layers"))
    )
    model_type = metadata.get("model_type")
    uses_layers = method not in LAYERLESS_EDITORS
    needs_layers = uses_layers and any(
        params.get(key) is not None for key in LAYER_KEYS
    )
    if type(depth) is not int or depth < 1:
        depth = None
        issue(
            "model_metadata_unavailable",
            "model.model_args.pretrained_model_name_or_path",
            "Model depth is unavailable locally. Select a local checkpoint/config before reviewing layers.",
            "尚未读取到模型总层数，请选择本地模型并核对层数。",
            warning=not needs_layers
            and config.get("operation", config.get("mode")) != "edit",
        )
    layers = []
    for key in LAYER_KEYS:
        if not uses_layers or params.get(key) is None:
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
            issue(
                "invalid_layers",
                "trainer.method_args." + key,
                f"Choose distinct zero-based layer indices within 0..{depth - 1 if depth else '?' }.",
                f"请填写互不重复的层号，编号从 0 开始，上限为 {depth - 1 if depth else '待核实'}。",
            )
    if method == "ROMEEditor" and len(layers) != 1:
        issue(
            "rome_single_layer",
            "trainer.method_args.layers",
            "ROME requires exactly one edit layer.",
            "ROME 必须指定一个编辑层。",
        )
    intermediate = params.get("v_loss_mode") == "intermediate_logits" or (
        method == "AnyEditEditor"
        and params.get("implementation_variant") == "official_reference"
    )
    loss_layer = params.get("v_loss_layer")
    if intermediate and (
        type(loss_layer) is not int
        or loss_layer < 0
        or (depth is not None and loss_layer >= depth)
        or any(type(layer) is int and loss_layer < layer for layer in layers)
    ):
        issue(
            "invalid_loss_layer",
            "trainer.method_args.v_loss_layer",
            "The intermediate loss layer must exist and be at or after the edit layers.",
            "中间损失读取层必须存在，且不能早于编辑层。",
        )
    # Known module families can reject an inherited architecture mapping before
    # weights are loaded. Actual module existence is also checked after loading.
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
            model_type
            in {"qwen2", "qwen3", "llama", "mistral", "gemma2", "gemma3_text", "phi3"}
            and value.startswith(("transformer.h", "transformer.ln_f"))
        )
        if mismatch:
            issue(
                "module_family_mismatch",
                "trainer.method_args." + key,
                "This module path belongs to another model family; edit the mapping.",
                "该模块路径属于其他模型结构，请修改模块映射。",
            )
        for number in re.findall(r"(?:layers|h)\.(\d+)\.", value):
            if depth is not None and int(number) >= depth:
                issue(
                    "module_layer_out_of_range",
                    "trainer.method_args." + key,
                    "The module contains an out-of-range layer index.",
                    "模块路径中的层号超过当前模型范围。",
                )
            elif key == "inner_params" and layers and int(number) not in layers:
                issue(
                    "module_layer_mismatch",
                    "trainer.method_args." + key,
                    "The fixed module layer differs from layers; update both together.",
                    "模块路径中的层号与 layers 不一致，请一起修改。",
                )

    return depth, intermediate


def _review_parameters(config, trainer, method, params, intermediate):
    parameters = []
    uses_layers = method not in LAYERLESS_EDITORS
    archive_auxiliaries = method == "SERACEditor" and bool(params.get("archive"))
    command = shlex.split(str(config.get("invocation_command", "")))
    explicit = {arg.lstrip("+").split("=", 1)[0] for arg in command if "=" in arg}
    review_keys = (
        *LAYER_KEYS,
        *MODULE_KEYS,
        "v_loss_layer",
        "v_loss_mode",
        "implementation_variant",
        "strategy",
        "ft_lr",
        "num_steps",
        "v_lr",
        "v_num_grad_steps",
        "edit_lr",
        "n_iter",
        "mom2_adjustment",
        "mom2_dataset",
        "mom2_dataset_config",
        "mom2_n_samples",
        "mom2_max_length",
        "mom2_update_weight",
        "nullspace_threshold",
        "l2",
        "window_size",
        "overlap",
        "retrieval_backend",
        "k",
        *ASSET_KEYS,
    )
    for key in dict.fromkeys((*review_keys, *params)):
        if key in params:
            full_key = "trainer.method_args." + key
            parameters.append(
                {
                    "key": full_key,
                    "value": params[key],
                    "source": "explicit_override"
                    if full_key in explicit
                    else "recipe_default",
                    "active": (key not in LAYER_KEYS or uses_layers)
                    and (key != "v_loss_layer" or intermediate)
                    and not (
                        archive_auxiliaries
                        and key
                        in {
                            "scope_model_name_or_path",
                            "counterfactual_model_name_or_path",
                        }
                    ),
                }
            )
    for key in (
        "learning_rate",
        "per_device_train_batch_size",
        "gradient_accumulation_steps",
        "per_device_eval_batch_size",
        "max_steps",
        "seed",
        "bf16",
    ):
        if key in trainer.get("args", {}):
            parameters.append(
                {
                    "key": "trainer.args." + key,
                    "value": trainer["args"][key],
                    "source": "configuration",
                    "active": True,
                }
            )
    if "edit_reference_device" in config:
        parameters.append(
            {
                "key": "edit_reference_device",
                "value": config["edit_reference_device"],
                "source": "explicit_override"
                if "edit_reference_device" in explicit
                else "configuration",
                "active": bool(trainer.get("args", {}).get("do_eval", False)),
            }
        )
    return parameters


def inspect_configuration(cfg, *, root=None) -> dict:
    """Return effective parameters, input identities and actionable review issues."""
    root = Path(root or Path.cwd()).resolve()
    errors, warnings, inputs = [], [], {}

    def issue(code, key, en, zh, *, warning=False):
        (warnings if warning else errors).append(
            {"code": code, "key": key, "en": en, "zh": zh}
        )

    try:
        config = _plain_config(cfg, root)
    except (ValueError, TypeError, KeyError, OmegaConfBaseException) as exc:
        raise PreflightError(
            f"Cannot resolve configuration / 无法展开配置: {exc}"
        ) from exc
    trainer = config.get("trainer", {})
    method = trainer.get("handler", "")
    params = trainer.get("method_args", {})
    source, model_dir, metadata, auxiliary_models = inspect_models(
        config.get("model", {}), method, params, root, inputs, issue
    )
    depth, intermediate = _review_layers(config, method, params, metadata, issue)
    parameters = _review_parameters(config, trainer, method, params, intermediate)
    datasets = inspect_data(config, method, params, root, inputs, issue)
    check_archives(method, params, root, inputs, issue)
    check_resume(config, root, inputs, issue)
    check_method(config, method, params, metadata, issue)
    role_audit = inspect_roles(config, root, issue)
    digest = review_digest(config, inputs)
    return {
        "schema_version": "1.0",
        "valid": not errors,
        "review_hash": digest,
        "model": {
            "source": source,
            "local_path": str(model_dir) if model_dir else None,
            "model_type": metadata.get("model_type"),
            "num_hidden_layers": depth,
        },
        "method": method,
        "operation": config.get("operation", config.get("mode")),
        "parameters": parameters,
        "datasets": datasets,
        "role_audit": role_audit,
        "auxiliary_models": auxiliary_models,
        "inputs": inputs,
        "errors": errors,
        "warnings": warnings,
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
