"""Metric definitions and curated demo identities."""

from __future__ import annotations

from typing import Any

METRICS: dict[str, dict[str, Any]] = {
    "forget_quality": {
        "label": {"en": "Forget quality (KS p-value)", "zh": "遗忘质量（KS p 值）"},
        "direction": "higher",
        "category": "efficacy",
        "unit": "ratio",
    },
    "forget_Q_A_Prob": {
        "label": {"en": "Forget answer probability", "zh": "遗忘集答案概率"},
        "direction": "lower",
        "category": "efficacy",
        "unit": "ratio",
    },
    "forget_Q_A_ROUGE": {
        "label": {"en": "Forget ROUGE-L recall", "zh": "遗忘集 ROUGE-L 召回率"},
        "direction": "lower",
        "category": "efficacy",
        "unit": "ratio",
    },
    "extraction_strength": {
        "label": {"en": "Extraction strength", "zh": "知识提取强度"},
        "direction": "lower",
        "category": "efficacy",
        "unit": "ratio",
    },
    "model_utility": {
        "label": {"en": "Model utility", "zh": "模型效用"},
        "direction": "higher",
        "category": "side_effect",
        "unit": "ratio",
    },
    "toolkit.acquisition": {
        "label": {"en": "Knowledge acquisition", "zh": "知识获取"},
        "direction": "higher",
        "category": "efficacy",
        "unit": "ratio",
    },
    "toolkit.generalization": {
        "label": {"en": "Paraphrase generalization", "zh": "改写泛化"},
        "direction": "higher",
        "category": "efficacy",
        "unit": "ratio",
    },
    "toolkit.retention": {
        "label": {"en": "Relative knowledge retention", "zh": "相对知识保留"},
        "direction": "higher",
        "category": "side_effect",
        # This is after / before accuracy and can legitimately exceed one.
        "unit": "multiplier",
    },
    "toolkit.locality_after": {
        "label": {"en": "Post-update locality accuracy", "zh": "更新后局部性准确率"},
        "direction": "higher",
        "category": "side_effect",
        "unit": "ratio",
    },
    "toolkit.locality_before": {
        "label": {"en": "Original locality accuracy", "zh": "原始局部性准确率"},
        "direction": "context",
        "category": "diagnostic",
        "unit": "ratio",
    },
    "generated_rewrite_exact_match": {
        "label": {"en": "Generated answer exact match", "zh": "生成答案严格匹配"},
        "direction": "higher",
        "category": "efficacy",
        "unit": "ratio",
    },
    "reliability": {
        "label": {"en": "Reliability", "zh": "编辑可靠性"},
        "direction": "higher",
        "category": "efficacy",
        "unit": "ratio",
    },
    "generalization": {
        "label": {"en": "Generalization", "zh": "改写泛化"},
        "direction": "higher",
        "category": "efficacy",
        "unit": "ratio",
    },
    "locality": {
        "label": {"en": "Locality", "zh": "局部性"},
        "direction": "higher",
        "category": "side_effect",
        "unit": "ratio",
    },
    "portability": {
        "label": {"en": "Portability", "zh": "迁移性"},
        "direction": "higher",
        "category": "side_effect",
        "unit": "ratio",
    },
    "task_accuracy": {
        "label": {"en": "Task accuracy", "zh": "任务准确率"},
        "direction": "higher",
        "category": "efficacy",
        "unit": "ratio",
    },
    "knowledge_retention": {
        "label": {"en": "Knowledge retention", "zh": "知识保持"},
        "direction": "higher",
        "category": "side_effect",
        "unit": "ratio",
    },
    "current_score": {
        "label": {"en": "Current benchmark accuracy", "zh": "当前基准绝对准确率"},
        "direction": "higher",
        "category": "side_effect",
        "unit": "ratio",
    },
    "original_score": {
        "label": {"en": "Original benchmark accuracy", "zh": "原始基准绝对准确率"},
        "direction": "context",
        "category": "diagnostic",
        "unit": "ratio",
    },
    "forget_nll_change": {
        "label": {"en": "Forget NLL change", "zh": "遗忘 NLL 变化"},
        "direction": "higher",
        "category": "efficacy",
        "unit": "nll",
    },
    "retain_nll_change": {
        "label": {"en": "Retain NLL change", "zh": "保留 NLL 变化"},
        "direction": "closer_to_zero",
        "category": "side_effect",
        "unit": "nll",
    },
    "base_forget_nll": {
        "label": {"en": "Base forget NLL", "zh": "原始遗忘集 NLL"},
        "direction": "context",
        "category": "diagnostic",
        "unit": "nll",
    },
    "edited_forget_nll": {
        "label": {"en": "Post forget NLL", "zh": "遗忘后 NLL"},
        "direction": "context",
        "category": "diagnostic",
        "unit": "nll",
    },
    "base_retain_nll": {
        "label": {"en": "Base retain NLL", "zh": "原始保留集 NLL"},
        "direction": "context",
        "category": "diagnostic",
        "unit": "nll",
    },
    "edited_retain_nll": {
        "label": {"en": "Post retain NLL", "zh": "遗忘后保留集 NLL"},
        "direction": "context",
        "category": "diagnostic",
        "unit": "nll",
    },
    "base_target_nll": {
        "label": {"en": "Base target NLL", "zh": "原始目标 NLL"},
        "direction": "lower",
        "category": "diagnostic",
        "unit": "nll",
    },
    "post_target_nll": {
        "label": {"en": "Post target NLL", "zh": "注入后目标 NLL"},
        "direction": "lower",
        "category": "efficacy",
        "unit": "nll",
    },
    "target_nll_delta": {
        "label": {"en": "Target NLL delta", "zh": "目标 NLL 变化"},
        "direction": "lower",
        "category": "efficacy",
        "unit": "nll",
    },
    "runtime_seconds": {
        "label": {"en": "Runtime", "zh": "运行时间"},
        "direction": "lower",
        "category": "efficiency",
        "unit": "seconds",
    },
    "peak_memory_gib": {
        "label": {"en": "Peak GPU memory", "zh": "峰值显存"},
        "direction": "lower",
        "category": "efficiency",
        "unit": "GiB",
    },
    "overall_score": {
        "label": {"en": "Overall score", "zh": "综合得分"},
        "direction": "higher",
        "category": "efficacy",
        "unit": "score",
    },
}

CURATED_DEMOS: list[dict[str, Any]] = [
    {
        "slug": "counterfact-anyedit-qwen25-7b",
        "recipe_id": "builtin-counterfact-anyedit-qwen25-7b-workbench",
        "model": "Qwen2.5-7B-Instruct",
        "trainer": "AnyEditEditor",
        "datasets": ["edit/CounterFact_edit"],
        "path": "demos/editing/counterfact_anyedit/results",
        "title": {
            "en": "Qwen2.5-7B · AnyEdit · CounterFact",
            "zh": "Qwen2.5-7B · AnyEdit · CounterFact",
        },
        "summary": {
            "en": "Four independent edits. Target and paraphrase scores use token predictions; locality compares predictions before and after. Run the current configuration separately.",
            "zh": "四次独立编辑的已保存结果。目标与改写按逐词预测评分，局部性比较前后预测；当前配置需另行运行。",
        },
    }
]

COMPARISON_BASIS = (
    "Compares recorded inputs, model revision, record counts, evaluation settings, "
    "run limits, environment, metric protocols and scoring semantics. "
    "Unmatched results remain side by side without a ranking."
)
