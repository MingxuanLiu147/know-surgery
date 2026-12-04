"""Effective trainer parameters, auxiliary archives and edit-run constraints."""

from __future__ import annotations

import json
import shlex

from .common import ASSET_KEYS, LAYER_KEYS, MODULE_KEYS, Review, _identity, _path


def review_parameters(review: Review):
    """List defaults and overrides in the stable order used by review clients."""
    config, params, trainer = review.config, review.params, review.trainer
    parameters = []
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
                    "active": (key not in LAYER_KEYS or review.uses_layers)
                    and (key != "v_loss_layer" or review.intermediate_loss)
                    and not (
                        review.archive_auxiliaries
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


def inspect_required_archives(review: Review):
    """Check that the selected editor has its required auxiliary checkpoint."""
    params, method = review.params, review.method
    if method == "SERACEditor" and not params.get("archive"):
        review.issue(
            "serac_archive_required",
            "trainer.method_args.archive",
            "Select a trained, compatible SERAC auxiliary archive.",
            "请选择经过训练且与当前模型匹配的 SERAC 辅助模型。",
        )
    if (
        method in {"MENDEditor", "MENDFactorEditor"}
        and params.get("require_pretrained", True)
        and not params.get("edit_network_path")
    ):
        review.issue(
            "mend_network_required",
            "trainer.method_args.edit_network_path",
            "Select a trained MEND network compatible with the base model and edited matrices.",
            "请选择与当前基础模型、编辑层和矩阵匹配的已训练 MEND 网络。",
        )


def inspect_mend_archive(review: Review):
    """Validate the training receipt and parameter identity of a factor-MEND archive."""
    params, method, root = review.params, review.method, review.root
    if method == "MENDFactorEditor" and params.get("edit_network_path"):
        archive = _path(str(params["edit_network_path"]), root)
        receipt = archive.with_name(archive.name + ".metadata.json")
        if receipt.is_file():
            review.inputs[str(receipt)] = _identity(receipt)
            try:
                saved = json.loads(receipt.read_text(encoding="utf-8"))
                if not isinstance(saved, dict):
                    raise ValueError("MEND metadata must be a JSON object")
                training = saved["training_metadata"]
                if not isinstance(training, dict):
                    raise ValueError("MEND training metadata must be an object")
                validation = training["validation"]
                if not isinstance(validation, dict):
                    raise ValueError("MEND validation metadata must be an object")
                contract = training.get("training_contract")
                if not isinstance(contract, dict):
                    raise ValueError("MEND training contract must be an object")
                if (
                    saved.get("schema_version") != 1
                    or saved.get("format") != "know_surgery_factor_mend_v1"
                    or saved.get("implementation") != "factor_mend"
                    or training.get("purpose") != "training"
                    or training.get("completed") is not True
                    or type(training.get("optimizer_steps")) is not int
                    or training["optimizer_steps"] < 1
                    or training["optimizer_steps"] != training.get("requested_steps")
                    or training.get("requested_steps") != contract.get("max_steps")
                    or type(validation.get("sample_count")) is not int
                    or validation["sample_count"] < 1
                    or training.get("initial_network_sha256")
                    == training.get("trained_network_sha256")
                    or training.get("initial_parameters_sha256")
                    == training.get("trained_parameters_sha256")
                ):
                    raise ValueError(
                        "MEND metadata lacks completed training and validation"
                    )
                saved_config = saved["config"]
                if not isinstance(saved_config, dict):
                    raise ValueError("MEND saved config must be an object")
                for key in (
                    "layers",
                    "inner_params",
                    "rank",
                    "n_hidden",
                    "normalize",
                    "shared",
                    "edit_lr",
                    "cedit",
                    "cloc",
                    "max_length",
                    "max_locality_samples",
                ):
                    if saved_config[key] != params.get(key):
                        review.issue(
                            "mend_network_parameter_mismatch",
                            "trainer.method_args." + key,
                            f"MEND network was trained with {key}={saved_config[key]!r}; select matching settings and review again.",
                            f"MEND 网络训练时 {key}={saved_config[key]!r}，请使用匹配参数并重新检查。",
                        )
                if (
                    saved_config.get("outer_objective")
                    != "first_rephrase_nll_and_attention_mask_locality_kl"
                    or saved_config.get("factor_dtype") != "float32"
                ):
                    raise ValueError(
                        "MEND objective or factor precision is incompatible"
                    )
                if archive.is_file():
                    actual = review.inputs[str(archive)]
                    if saved.get("checkpoint_size_bytes") != actual["size"] or (
                        actual.get("sha256")
                        and saved.get("checkpoint_sha256") != actual["sha256"]
                    ):
                        raise ValueError(
                            "MEND metadata does not match the checkpoint file"
                        )
            except (OSError, ValueError, KeyError, TypeError) as exc:
                review.issue(
                    "mend_network_metadata_invalid",
                    "trainer.method_args.edit_network_path",
                    str(exc),
                    "MEND 网络说明无效：" + str(exc),
                )
        elif archive.is_file():
            review.issue(
                "mend_network_metadata_required",
                "trainer.method_args.edit_network_path",
                "Factor MEND requires the .metadata.json saved with the trained network; compact MEND and training-state checkpoints cannot be substituted.",
                "需要训练时生成的 .metadata.json；简化版 MEND 或训练状态检查点不能替代该网络。",
            )


def inspect_edit_resume(review: Review):
    """Check independent case-boundary pause and resume settings."""
    config, root = review.config, review.root
    if config.get("operation", config.get("mode")) == "edit":
        checkpoint_every = config.get("edit_checkpoint_every", 1)
        stop_after = config.get("edit_stop_after_cases")
        if type(checkpoint_every) is not int or checkpoint_every < 1:
            review.issue(
                "invalid_checkpoint_interval",
                "edit_checkpoint_every",
                "Checkpoint interval must be a positive integer.",
                "检查点间隔必须为正整数。",
            )
        if stop_after is not None and (type(stop_after) is not int or stop_after < 1):
            review.issue(
                "invalid_stop_after",
                "edit_stop_after_cases",
                "A bounded run needs a positive case count.",
                "分段运行的样本数必须为正整数。",
            )
        resume = config.get("edit_resume_from")
        if resume or stop_after is not None:
            if config.get("edit_type") != "independent":
                review.issue(
                    "resume_requires_independent",
                    "edit_type",
                    "Case-boundary resume and bounded pauses require independent editing.",
                    "逐例恢复和分段运行仅适用于 independent 编辑。",
                )
        if resume:
            path = _path(str(resume), root)
            path = path / "independent_checkpoint.json" if path.is_dir() else path
            if path.is_file():
                review.inputs[str(path)] = _identity(path)
            else:
                review.issue(
                    "resume_checkpoint_missing",
                    "edit_resume_from",
                    f"No independent-edit checkpoint exists at {path}.",
                    f"未找到独立编辑检查点：{path}。",
                )


def inspect_serac_archive(review: Review):
    """Compare the supplied SERAC archive receipt with the reviewed settings."""
    params, method, root = review.params, review.method, review.root
    if method == "SERACEditor" and params.get("archive"):
        archive = _path(str(params["archive"]), root)
        receipt = archive.with_name(archive.name + ".metadata.json")
        if receipt.is_file():
            review.inputs[str(receipt)] = _identity(receipt)
            try:
                saved = json.loads(receipt.read_text(encoding="utf-8"))
                saved_config = saved["config"]
                for key in (
                    "scope_threshold",
                    "distance_heads",
                    "distance_scale",
                    "max_length",
                    "soft_weighting",
                ):
                    if saved_config[key] != params.get(key):
                        review.issue(
                            "serac_archive_parameter_mismatch",
                            "trainer.method_args." + key,
                            f"SERAC archive metadata specifies {saved_config[key]!r}; select matching parameters and review again. The archive loader also validates the embedded values.",
                            f"SERAC 归档参数为 {saved_config[key]!r}，请选择匹配参数后重新检查；加载时还会核验归档内实际值。",
                        )
                training = saved["training_metadata"]
                if not isinstance(training, dict):
                    raise ValueError("SERAC training metadata must be a JSON object")
                if (
                    saved.get("state_version") != 3
                    or saved.get("variant") != "supervised_biencoder_causal_v1"
                    or training.get("status") != "trained"
                    or type(training.get("optimizer_steps")) is not int
                    or training["optimizer_steps"] < 1
                ):
                    raise ValueError(
                        "SERAC archive metadata does not describe a trained v3 archive"
                    )
            except (OSError, ValueError, KeyError, TypeError) as exc:
                review.issue(
                    "serac_archive_metadata_invalid",
                    "trainer.method_args.archive",
                    str(exc),
                    "SERAC 归档说明无效：" + str(exc),
                )
        elif archive.is_file():
            review.issue(
                "serac_archive_metadata_unavailable",
                "trainer.method_args.archive",
                "No lightweight archive metadata is available. Compatibility and embedded parameters must pass validation when the archive is loaded.",
                "归档没有轻量参数说明，加载时必须核验兼容性与归档内参数。",
                warning=True,
            )


def inspect_demonstrations(review: Review):
    """Check the independent demonstrations required by the IKE paper protocol."""
    method, params = review.method, review.params
    if (
        method == "IKEEditor"
        and params.get("protocol") == "paper_copy_update_retain"
        and not params.get("demonstration_path")
    ):
        review.issue(
            "ike_demonstrations_required",
            "trainer.method_args.demonstration_path",
            "Select an independent IKE demonstration corpus.",
            "请选择与测试集隔离的 IKE 示例库。",
        )
