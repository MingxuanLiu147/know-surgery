"""Read measured scalar metrics and evaluation evidence."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from know_surgery.core.fs_safety import contained

from .context import (
    METRIC_CONTEXT_FIELDS,
    _metric_context,
    _metric_identity,
    _unlearning_metric_context,
)
from .definitions import METRICS
from .discovery import _independent_cases, _read_json, _summary_paths


def _scalar_metrics(run_dir: Path) -> list[dict[str, Any]]:
    rows = []

    def append(key, value, source, context=None):
        context = context or {}
        if type(value) not in (int, float) or not math.isfinite(value):
            value = None
        definition = dict(
            METRICS.get(
                key,
                {
                    "label": {"en": key.replace("_", " ").title(), "zh": key},
                    "direction": "context",
                    "category": "diagnostic",
                    "unit": "value",
                },
            )
        )
        if (
            key == "knowledge_retention"
            and context.get("protocol_version") == "inject-v2"
        ):
            definition["unit"] = "multiplier"
        row = {
            **_metric_identity(source, key, context),
            "value": value,
            "source": source,
            **definition,
            **{field: context.get(field) for field in METRIC_CONTEXT_FIELDS},
        }
        rows.append(row)
        return row

    for path in _summary_paths(run_dir):
        summary = _read_json(path)
        if path.name.startswith("wikidyk") and (
            isinstance(summary.get("toolkit"), dict)
            or isinstance(summary.get("native"), dict)
        ):
            # Flatten these explicitly named score views, not arbitrary nested
            # counters/configuration. Values always come from the saved summary.
            toolkit = summary.get("toolkit") or {}
            counts = toolkit.get("counts") or {}
            source = path.relative_to(run_dir).as_posix()
            for name in (
                "acquisition",
                "generalization",
                "retention",
                "locality_after",
                "locality_before",
            ):
                if name not in toolkit:
                    continue
                context = {
                    "protocol_version": summary.get("protocol_version"),
                    "measurement_kind": "score_ratio"
                    if name == "retention"
                    else "generation_accuracy",
                    "denominator": toolkit.get("locality_before")
                    if name == "retention"
                    else counts.get(
                        name,
                        counts.get("retention")
                        if name.startswith("locality_")
                        else None,
                    ),
                    "numerator": toolkit.get("locality_after")
                    if name == "retention"
                    else None,
                    "unavailable_reason": toolkit.get("unavailable_reason")
                    if name == "retention"
                    else None,
                }
                # The versioned scorer defines substring accuracy and the ratio;
                # unknown versions keep unknown scoring rather than borrowing it.
                if summary.get("protocol_version") == "wikidyk-dual-v1":
                    context["scoring"] = (
                        "post / original locality accuracy"
                        if name == "retention"
                        else "case-insensitive primary-reference substring accuracy"
                    )
                append(f"toolkit.{name}", toolkit[name], source, context)
            for group, item in (summary.get("native") or {}).items():
                if not isinstance(item, dict):
                    continue
                for score in ("match", "f1"):
                    if score not in item:
                        continue
                    context = {
                        "protocol_version": summary.get("protocol_version"),
                        "denominator": item.get("count"),
                        "measurement_kind": "generation_accuracy"
                        if score == "match"
                        else "generation_token_f1",
                    }
                    if summary.get("protocol_version") == "wikidyk-dual-v1":
                        context["scoring"] = (
                            "case-sensitive any-reference substring match"
                            if score == "match"
                            else "primary-reference normalized token F1"
                        )
                    row = append(
                        f"native.{group}.{score}", item[score], source, context
                    )
                    labels = {
                        "reliability": "可靠性",
                        "generality": "泛化",
                        "paraphrase": "改写",
                        "portability": "迁移性",
                        "locality": "局部性",
                    }
                    row.update(
                        label={
                            "en": f"Native {group} · {score.upper()}",
                            "zh": f"原生{labels.get(group, group)} · {score.upper()}",
                        },
                        direction="higher",
                        category="side_effect"
                        if group in {"locality", "portability"}
                        else "efficacy",
                        unit="ratio",
                    )
            continue
        if path.name == "independent_SUMMARY.json":
            recorded = _read_json(run_dir / "independent_results.json")
            if recorded.get("aggregate") != summary or not isinstance(
                summary.get("metrics"), dict
            ):
                continue
            children = [
                (
                    _read_json(case / "edit_SUMMARY.json"),
                    _read_json(case / "edit_EVAL.json"),
                )
                for _, case in _independent_cases(run_dir)
                if (case / "edit_EVAL.json").resolve().parent == case.resolve()
            ]
            for key, item in summary["metrics"].items():
                if not isinstance(item, dict) or "mean" not in item:
                    continue
                contexts = [
                    _metric_context(key, child_summary, child_detail)
                    for child_summary, child_detail in children
                    if child_summary.get(key) is not None
                ]
                context = {
                    field: contexts[0].get(field)
                    if contexts
                    and all(
                        row.get(field) == contexts[0].get(field) for row in contexts
                    )
                    else None
                    for field in METRIC_CONTEXT_FIELDS
                }
                context["denominator"] = item.get("available_cases")
                append(key, item["mean"], path.name, context).update(
                    aggregation="mean_over_available_cases",
                    available_cases=item.get("available_cases"),
                    missing_cases=item.get("missing_cases"),
                )
            continue
        detail_path = path.with_name(path.name.replace("_SUMMARY.json", "_EVAL.json"))
        detailed = _read_json(detail_path) if contained(detail_path, [run_dir]) else {}
        for key, item in summary.items():
            if (
                key in METRIC_CONTEXT_FIELDS
                or key in {"phase", "evaluator"}
                or key.endswith("_unavailable_reason")
            ):
                continue
            if isinstance(item, dict):
                if "value" not in item and "agg_value" not in item:
                    continue
                value = item.get("value", item.get("agg_value"))
            else:
                value = item
            if type(value) in (int, float) or value is None:
                append(
                    key,
                    value,
                    path.relative_to(run_dir).as_posix(),
                    _metric_context(key, summary, detailed),
                )
    unlearning = _read_json(run_dir / "unlearning_metrics.json")
    for key in (
        "forget_nll_change",
        "retain_nll_change",
        "base_forget_nll",
        "edited_forget_nll",
        "base_retain_nll",
        "edited_retain_nll",
    ):
        if key in unlearning:
            append(
                key,
                unlearning[key],
                "unlearning_metrics.json",
                _unlearning_metric_context(unlearning, key),
            )
    target_nll = _read_json(run_dir / "target_nll.json")
    if target_nll:
        for key, value in (
            (
                "base_target_nll",
                target_nll.get("base", {}).get("weighted_target_token_nll"),
            ),
            (
                "post_target_nll",
                target_nll.get("post", {}).get("weighted_target_token_nll"),
            ),
            ("target_nll_delta", target_nll.get("delta_post_minus_base")),
        ):
            append(
                key,
                value,
                "target_nll.json",
                {**target_nll, "measurement_kind": "target_token_nll"},
            )
    trace = _read_json(run_dir / "run_trace.json")
    if trace.get("runtime_seconds") is not None:
        append("runtime_seconds", trace["runtime_seconds"], "run_trace.json")
    published = _read_json(run_dir / "public_summary.json")
    generation_scores = [
        case.get("rewrite_generation_exact_match")
        for case in published.get("cases", [])
        if isinstance(case, dict)
    ]
    generation_count = published.get("generated_rewrite_exact_match_probes")
    generation_mean = published.get("generated_rewrite_exact_match")
    if (
        type(generation_count) is int
        and generation_count > 0
        and len(generation_scores) == generation_count
        and all(
            type(score) in (bool, int, float) and score in (0, 1)
            for score in generation_scores
        )
        and type(generation_mean) in (int, float)
        and math.isclose(generation_mean, sum(generation_scores) / generation_count)
    ):
        append(
            "generated_rewrite_exact_match",
            generation_mean,
            "public_summary.json",
            {
                "measurement_kind": "generation_exact_match",
                "scoring": published.get("generation_protocol"),
                "numerator": int(sum(generation_scores)),
                "denominator": generation_count,
            },
        )
    peak = trace.get("peak_cuda_memory")
    if isinstance(peak, dict):
        allocated = [
            value.get("max_memory_allocated_bytes")
            for value in peak.values()
            if isinstance(value, dict)
            and type(value.get("max_memory_allocated_bytes")) in (int, float)
            and math.isfinite(value["max_memory_allocated_bytes"])
        ]
        if allocated:
            append("peak_memory_gib", max(allocated) / (1024**3), "run_trace.json")
    order = {"efficacy": 0, "side_effect": 1, "efficiency": 2, "diagnostic": 3}
    return sorted(rows, key=lambda row: (order.get(row["category"], 9), row["id"]))


def _has_evaluation(metrics: list[dict[str, Any]]) -> bool:
    """Runtime, counters, unavailable values and pre-update diagnostics are not evaluation."""
    counters = {
        "count",
        "skipped",
        "protocol_version",
        "num_samples",
        "num_cases",
        "request_count",
        "requested_count",
        "successful_cases",
        "num_examples",
        "runtime_seconds",
        "peak_memory_gib",
        "total",
        "correct",
        "current_total",
        "current_correct",
        "base_total",
        "base_correct",
        "total_tokens",
        "target_tokens",
        "prompt_tokens",
        "input_tokens",
        "output_tokens",
    }
    post_metrics = {
        "post_target_nll",
        "target_nll_delta",
        "forget_nll_change",
        "retain_nll_change",
        "edited_forget_nll",
        "edited_retain_nll",
    }
    return any(
        type(metric.get("value")) in (int, float)
        and math.isfinite(metric["value"])
        and metric["category"] != "efficiency"
        and metric.get("metric_name", metric["id"]).rsplit(".", 1)[-1] not in counters
        and not metric.get("metric_name", metric["id"])
        .rsplit(".", 1)[-1]
        .startswith(("num_", "base_", "baseline_", "before_", "pre_", "original_"))
        and not metric.get("metric_name", metric["id"])
        .rsplit(".", 1)[-1]
        .endswith(("_count", "_tokens", "_total", "_correct"))
        and (
            metric["source"].endswith("_SUMMARY.json")
            or metric.get("metric_name", metric["id"]) in post_metrics
        )
        for metric in metrics
    )
