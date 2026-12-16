"""Check method assets, resume boundaries and statistical estimation policies."""

from __future__ import annotations

import json

from .review import _identity, _path


def check_archives(method, params, root, inputs, issue):
    if method == "SERACEditor" and not params.get("archive"):
        issue(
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
        issue(
            "mend_network_required",
            "trainer.method_args.edit_network_path",
            "Select a trained MEND network compatible with the base model and edited matrices.",
            "请选择与当前基础模型、编辑层和矩阵匹配的已训练 MEND 网络。",
        )
    if method == "MENDFactorEditor" and params.get("edit_network_path"):
        archive = _path(str(params["edit_network_path"]), root)
        receipt = archive.with_name(archive.name + ".metadata.json")
        if receipt.is_file():
            inputs[str(receipt)] = _identity(receipt)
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
                        issue(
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
                    actual = inputs[str(archive)]
                    if saved.get("checkpoint_size_bytes") != actual["size"] or (
                        actual.get("sha256")
                        and saved.get("checkpoint_sha256") != actual["sha256"]
                    ):
                        raise ValueError(
                            "MEND metadata does not match the checkpoint file"
                        )
            except (OSError, ValueError, KeyError, TypeError) as exc:
                issue(
                    "mend_network_metadata_invalid",
                    "trainer.method_args.edit_network_path",
                    str(exc),
                    "MEND 网络说明无效：" + str(exc),
                )
        elif archive.is_file():
            issue(
                "mend_network_metadata_required",
                "trainer.method_args.edit_network_path",
                "Factor MEND requires the .metadata.json saved with the trained network; compact MEND and training-state checkpoints cannot be substituted.",
                "需要训练时生成的 .metadata.json；简化版 MEND 或训练状态检查点不能替代该网络。",
            )

    if method == "SERACEditor" and params.get("archive"):
        archive = _path(str(params["archive"]), root)
        receipt = archive.with_name(archive.name + ".metadata.json")
        if receipt.is_file():
            inputs[str(receipt)] = _identity(receipt)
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
                        issue(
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
                issue(
                    "serac_archive_metadata_invalid",
                    "trainer.method_args.archive",
                    str(exc),
                    "SERAC 归档说明无效：" + str(exc),
                )
        elif archive.is_file():
            issue(
                "serac_archive_metadata_unavailable",
                "trainer.method_args.archive",
                "No lightweight archive metadata is available. Compatibility and embedded parameters must pass validation when the archive is loaded.",
                "归档没有轻量参数说明，加载时必须核验兼容性与归档内参数。",
                warning=True,
            )


def check_resume(config, root, inputs, issue):
    if config.get("operation", config.get("mode")) == "edit":
        checkpoint_every = config.get("edit_checkpoint_every", 1)
        stop_after = config.get("edit_stop_after_cases")
        if type(checkpoint_every) is not int or checkpoint_every < 1:
            issue(
                "invalid_checkpoint_interval",
                "edit_checkpoint_every",
                "Checkpoint interval must be a positive integer.",
                "检查点间隔必须为正整数。",
            )
        if stop_after is not None and (type(stop_after) is not int or stop_after < 1):
            issue(
                "invalid_stop_after",
                "edit_stop_after_cases",
                "A bounded run needs a positive case count.",
                "分段运行的样本数必须为正整数。",
            )
        resume = config.get("edit_resume_from")
        if resume or stop_after is not None:
            if config.get("edit_type") != "independent":
                issue(
                    "resume_requires_independent",
                    "edit_type",
                    "Case-boundary resume and bounded pauses require independent editing.",
                    "逐例恢复和分段运行仅适用于 independent 编辑。",
                )
        if resume:
            path = _path(str(resume), root)
            path = path / "independent_checkpoint.json" if path.is_dir() else path
            if path.is_file():
                inputs[str(path)] = _identity(path)
            else:
                issue(
                    "resume_checkpoint_missing",
                    "edit_resume_from",
                    f"No independent-edit checkpoint exists at {path}.",
                    f"未找到独立编辑检查点：{path}。",
                )


def check_method(config, method, params, metadata, issue):
    model_type = metadata.get("model_type")
    if (
        method == "IKEEditor"
        and params.get("protocol") == "paper_copy_update_retain"
        and not params.get("demonstration_path")
    ):
        issue(
            "ike_demonstrations_required",
            "trainer.method_args.demonstration_path",
            "Select an independent IKE demonstration corpus.",
            "请选择与测试集隔离的 IKE 示例库。",
        )
    if params.get("mom2_adjustment") is False:
        issue(
            "adapted_covariance",
            "trainer.method_args.mom2_adjustment",
            "Covariance adjustment is disabled; this is an adapted update rule.",
            "已关闭协方差调整，本次使用适配后的更新规则。",
            warning=True,
        )
    if (
        method in {"ROMEEditor", "MEMITEditor", "AlphaEditEditor", "AnyEditEditor"}
        and (params.get("mom2_adjustment") or method == "AlphaEditEditor")
        and not params.get("mom2_data_path")
    ):
        issue(
            "statistics_corpus_unbound",
            "trainer.method_args.mom2_data_path",
            "Statistics corpus is selected by dataset/config name only. Bind a local corpus for offline reproducibility and budget its actual sample count and sequence length.",
            "统计语料目前仅按名称/版本选择，请绑定本地语料，并核对实际样本数、序列长度和统计计算预算。",
            warning=True,
        )
    if (
        method in {"ROMEEditor", "MEMITEditor", "AlphaEditEditor"}
        and (params.get("mom2_adjustment") or method == "AlphaEditEditor")
        and params.get("mom2_max_length") is None
        and metadata.get("max_position_embeddings", 0) > 4096
    ):
        issue(
            "statistics_context_budget",
            "trainer.method_args.mom2_max_length",
            "Statistics inherit the model context limit; the editing dataset's max_length does not cap this work. Review mom2_max_length and mom2_batch_tokens before computing statistics.",
            "统计阶段沿用模型上下文上限，不受编辑数据 max_length 限制；请另行检查 mom2_max_length、mom2_batch_tokens 和显存预算。",
            warning=True,
        )
    if params.get("retrieval_backend") == "token_overlap":
        issue(
            "lexical_retrieval",
            "trainer.method_args.retrieval_backend",
            "This recipe uses lexical retrieval, not semantic demonstration retrieval.",
            "此配置使用词项检索，请核对是否符合实验协议。",
            warning=True,
        )

    statistics_attention = params.get("mom2_attention_policy", "model_default")
    statistics_placement = params.get("mom2_placement_policy", "model_default")
    if statistics_attention not in {"model_default", "qwen2_eager_query_chunked"}:
        issue(
            "statistics_attention_policy_invalid",
            "trainer.method_args.mom2_attention_policy",
            "Select a supported statistics attention policy.",
            "请选择已支持的统计注意力实现。",
        )
    if statistics_placement not in {"model_default", "qwen2_prefix"}:
        issue(
            "statistics_placement_policy_invalid",
            "trainer.method_args.mom2_placement_policy",
            "Select a supported statistics placement policy.",
            "请选择已支持的统计模型放置方式。",
        )
    if (
        statistics_attention == "qwen2_eager_query_chunked"
        or statistics_placement == "qwen2_prefix"
    ):
        if model_type != "qwen2":
            issue(
                "statistics_model_family_mismatch",
                "trainer.method_args.mom2_attention_policy",
                "This statistics policy requires Qwen2. Review the policy and layer mapping when changing models.",
                "当前统计实现仅支持 Qwen2。更换模型时，请重新检查统计方式及层号。",
            )
    if statistics_attention == "qwen2_eager_query_chunked":
        chunk_size = params.get("mom2_query_chunk_size", 256)
        if type(chunk_size) is not int or chunk_size <= 0:
            issue(
                "statistics_query_chunk_invalid",
                "trainer.method_args.mom2_query_chunk_size",
                "Statistics query chunk size must be a positive integer.",
                "统计查询分块大小必须为正整数。",
            )
        if (
            config.get("model", {}).get("model_args", {}).get("attn_implementation")
            != "eager"
        ):
            issue(
                "statistics_eager_required",
                "model.model_args.attn_implementation",
                "The query-chunked statistics implementation requires eager model attention.",
                "当前分块统计实现要求模型使用 eager 注意力。",
            )
        issue(
            "statistics_numerical_variant",
            "trainer.method_args.mom2_attention_policy",
            "Query chunking is an explicit numerical variant. Its caches are separate from unchunked eager statistics.",
            "查询分块属于明确的数值实现变体；其缓存与未分块 eager 统计分别保存。",
            warning=True,
        )
