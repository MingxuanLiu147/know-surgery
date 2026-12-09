"""Interpret metric identity, protocol and measurement semantics."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from .metadata import _unlearning_settings

METRIC_CONTEXT_FIELDS = (
    "protocol_version",
    "scoring",
    "measurement_kind",
    "denominator",
    "numerator",
    "unavailable_reason",
)


def _metric_identity(source: str, key: str, context: dict[str, Any]) -> dict[str, str]:
    path = Path(source)
    evaluator = path.stem.removesuffix("_SUMMARY").removesuffix("_EVAL")
    location = path.parent.as_posix() if path.parent != Path(".") else "run"
    phase = context.get("phase")
    if not isinstance(phase, str) or not phase:
        phase = location
    identity_phase = phase if phase == location else f"{location}/{phase}"
    return {
        "id": f"{evaluator}:{identity_phase}:{key}",
        "metric_name": key,
        "evaluator": evaluator,
        "phase": phase,
    }


def _metric_context(
    key: str, summary: dict[str, Any], detailed: dict[str, Any]
) -> dict[str, Any]:
    """Recover metadata from the matching evaluator, never another summary file."""
    context = {**detailed, **summary}
    leaf = detailed.get(key)
    if not isinstance(leaf, dict):
        group = "comprehensive" if key == "overall_score" else "long_form"
        candidate = detailed.get(group)
        leaf = candidate if isinstance(candidate, dict) and key in candidate else {}
    context.update(leaf)
    structured = summary.get(key)
    if isinstance(structured, dict):
        context.update(structured)
    result = {field: context.get(field) for field in METRIC_CONTEXT_FIELDS}
    result["phase"] = context.get("phase")
    reason = context.get(f"{key}_unavailable_reason")
    if reason is None and key == "overall_score":
        reason = context.get("overall_unavailable_reason")
    if reason is not None:
        result["unavailable_reason"] = reason
    elif detailed.get("protocol_version") == "inject-v2" and key not in {
        "knowledge_retention",
        "task_accuracy",
        "perplexity",
    }:
        result["unavailable_reason"] = None
    examples = context.get("per_example", context.get("examples", []))
    first = (
        next((entry for entry in examples if isinstance(entry, dict)), {})
        if isinstance(examples, list)
        else {}
    )
    if result["measurement_kind"] is None:
        if "prediction_text" in first or "post_prediction_text" in first:
            result["measurement_kind"] = "teacher_forced_token_prediction"
        elif "generated" in first or "prediction" in first:
            result["measurement_kind"] = "generation"
        elif "value_by_index" in context:
            result["measurement_kind"] = "per_example_score"
    if (
        key == "locality"
        and not result["scoring"]
        and isinstance(examples, list)
        and examples
    ):

        def records_token_agreement(item: Any) -> bool:
            if not isinstance(item, dict):
                return False
            before = item.get("pre_prediction_token_ids")
            after = item.get("post_prediction_token_ids")
            if (
                not isinstance(before, list)
                or not before
                or not isinstance(after, list)
            ):
                return False
            if any(type(token) is not int for token in before + after):
                return False
            matches = sum(left == right for left, right in zip(before, after))
            score = item.get("score")
            return (
                type(item.get("matching_tokens")) is int
                and item["matching_tokens"] == matches
                and type(item.get("total_pre_edit_tokens")) is int
                and item["total_pre_edit_tokens"] == len(before)
                and type(score) in (int, float)
                and math.isclose(
                    score, matches / len(before), rel_tol=1e-6, abs_tol=1e-8
                )
            )

        if all(records_token_agreement(item) for item in examples):
            result["scoring"] = "pre_post_token_agreement"
    if result["protocol_version"] == "inject-v2":
        counts = {
            "task_accuracy": ("correct", "total"),
            "current_score": ("current_correct", "current_total"),
            "original_score": ("original_correct", "original_total"),
            "knowledge_retention": ("current_score", "original_score"),
        }
        if key in counts:
            numerator, denominator = counts[key]
            if result["numerator"] is None:
                result["numerator"] = context.get(numerator)
            if result["denominator"] is None:
                result["denominator"] = context.get(denominator)
            if result["measurement_kind"] is None:
                result["measurement_kind"] = (
                    "score_ratio"
                    if key == "knowledge_retention"
                    else "generation_accuracy"
                )
    return {
        field: None if isinstance(value, float) and not math.isfinite(value) else value
        for field, value in result.items()
    }


def _unlearning_metric_context(payload: dict[str, Any], key: str) -> dict[str, Any]:
    """Read schema-v2 NLL semantics only when its saved sums reproduce the mean."""
    context = {**payload, "measurement_kind": "target_token_nll"}
    settings = _unlearning_settings(payload)
    if payload.get("schema_version") != 2 or settings is None:
        return context
    split = "retain" if "retain" in key else "forget"
    values = {}
    for phase in ("base", "edited"):
        groups = payload.get(phase)
        entry = groups.get(split) if isinstance(groups, dict) else None
        if not isinstance(entry, dict):
            return context
        total, tokens, mean = (
            entry.get("target_nll_sum"),
            entry.get("target_tokens"),
            entry.get("mean_target_nll"),
        )
        if (
            type(total) not in (int, float)
            or not math.isfinite(total)
            or type(tokens) is not int
            or tokens <= 0
            or type(mean) not in (int, float)
            or not math.isfinite(mean)
            or not math.isclose(total / tokens, mean, rel_tol=1e-6, abs_tol=1e-8)
        ):
            return context
        values[phase] = entry
    change = key.endswith("_change")
    phase = "base" if key.startswith("base_") else "edited"
    expected = (
        values["edited"]["mean_target_nll"] - values["base"]["mean_target_nll"]
        if change
        else values[phase]["mean_target_nll"]
    )
    recorded = payload.get(key)
    if type(recorded) not in (int, float) or not math.isclose(
        recorded, expected, rel_tol=1e-6, abs_tol=1e-8
    ):
        return context
    if not context.get("protocol_version"):
        context["protocol_version"] = settings["boundary_contract"]["version"]
    if not context.get("scoring"):
        context["scoring"] = (
            "edited minus base target-token-weighted mean NLL"
            if change
            else "target_nll_sum / target_tokens"
        )
    if not change:
        context.setdefault("numerator", values[phase]["target_nll_sum"])
        context.setdefault("denominator", values[phase]["target_tokens"])
    return context
