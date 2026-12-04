"""Preflight checks for statistics and retrieval policies."""

from .common import Review


def inspect_statistics(review: Review, metadata):
    """Check covariance inputs, retrieval settings and attention execution policies."""
    params, method, config = review.params, review.method, review.config
    model_type = metadata.get("model_type")
    if params.get("mom2_adjustment") is False:
        review.issue(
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
        review.issue(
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
        review.issue(
            "statistics_context_budget",
            "trainer.method_args.mom2_max_length",
            "Statistics inherit the model context limit; the editing dataset's max_length does not cap this work. Review mom2_max_length and mom2_batch_tokens before computing statistics.",
            "统计阶段沿用模型上下文上限，不受编辑数据 max_length 限制；请另行检查 mom2_max_length、mom2_batch_tokens 和显存预算。",
            warning=True,
        )
    if params.get("retrieval_backend") == "token_overlap":
        review.issue(
            "lexical_retrieval",
            "trainer.method_args.retrieval_backend",
            "This recipe uses lexical retrieval, not semantic demonstration retrieval.",
            "此配置使用词项检索，请核对是否符合实验协议。",
            warning=True,
        )

    statistics_attention = params.get("mom2_attention_policy", "model_default")
    statistics_placement = params.get("mom2_placement_policy", "model_default")
    if statistics_attention not in {"model_default", "qwen2_eager_query_chunked"}:
        review.issue(
            "statistics_attention_policy_invalid",
            "trainer.method_args.mom2_attention_policy",
            "Select a supported statistics attention policy.",
            "请选择已支持的统计注意力实现。",
        )
    if statistics_placement not in {"model_default", "qwen2_prefix"}:
        review.issue(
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
            review.issue(
                "statistics_model_family_mismatch",
                "trainer.method_args.mom2_attention_policy",
                "This statistics policy requires Qwen2. Review the policy and layer mapping when changing models.",
                "当前统计实现仅支持 Qwen2。更换模型时，请重新检查统计方式及层号。",
            )
    if statistics_attention == "qwen2_eager_query_chunked":
        chunk_size = params.get("mom2_query_chunk_size", 256)
        if type(chunk_size) is not int or chunk_size <= 0:
            review.issue(
                "statistics_query_chunk_invalid",
                "trainer.method_args.mom2_query_chunk_size",
                "Statistics query chunk size must be a positive integer.",
                "统计查询分块大小必须为正整数。",
            )
        if (
            config.get("model", {}).get("model_args", {}).get("attn_implementation")
            != "eager"
        ):
            review.issue(
                "statistics_eager_required",
                "model.model_args.attn_implementation",
                "The query-chunked statistics implementation requires eager model attention.",
                "当前分块统计实现要求模型使用 eager 注意力。",
            )
        review.issue(
            "statistics_numerical_variant",
            "trainer.method_args.mom2_attention_policy",
            "Query chunking is an explicit numerical variant. Its caches are separate from unchunked eager statistics.",
            "查询分块属于明确的数值实现变体；其缓存与未分块 eager 统计分别保存。",
            warning=True,
        )
