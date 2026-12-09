"""Assess whether recorded runs support a fair comparison."""

from __future__ import annotations

import json
import math
from typing import Any

from .definitions import COMPARISON_BASIS
from .metrics import _has_evaluation


def _known(value: Any) -> bool:
    if value is None or value == "" or value == [] or value == {}:
        return False
    if isinstance(value, dict):
        return all(_known(item) for item in value.values())
    if isinstance(value, list):
        return all(_known(item) for item in value)
    if isinstance(value, str) and ("${" in value or "???" in value):
        return False
    return not isinstance(value, float) or math.isfinite(value)


def compare_results(
    result_ids: list[str], results: list[dict[str, Any]]
) -> dict[str, Any]:
    fairness_fields = (
        "operation",
        "model",
        "model_revision",
        "dataset",
        "scope",
        "request_count",
        "protocol",
        "evaluation",
        "budget",
        "seed",
        "environment",
        "complete_benchmark",
        "evidence_level",
    )
    fairness = {}
    for field in fairness_fields:
        if field in {"operation", "evidence_level"}:
            values = [result.get(field) for result in results]
        else:
            values = [result["metadata"]["comparison"].get(field) for result in results]
        fairness[field] = {
            "values": values,
            "known": all(_known(value) for value in values),
            "equal": len({json.dumps(value, sort_keys=True) for value in values}) == 1,
        }
    metric_sets = [{metric["id"] for metric in result["metrics"]} for result in results]
    common = sorted(set.intersection(*metric_sets)) if metric_sets else []
    quality_sets = [
        {metric["id"] for metric in result["metrics"] if _has_evaluation([metric])}
        for result in results
    ]
    common_quality = set.intersection(*quality_sets) if quality_sets else set()
    metric_alignment = {}
    for metric_id in sorted(common_quality):
        contexts = [
            {
                field: metric.get(field)
                for field in (
                    "protocol_version",
                    "scoring",
                    "measurement_kind",
                    "unit",
                )
            }
            for result in results
            for metric in result["metrics"]
            if metric["id"] == metric_id
        ]
        metric_alignment[metric_id] = {
            "values": contexts,
            "known": all(_known(context) for context in contexts),
            "equal": len({json.dumps(context, sort_keys=True) for context in contexts})
            == 1,
        }
    comparable = (
        len(set(result_ids)) >= 2
        and bool(common_quality)
        and all(
            result["status"] in {"success", "completed"}
            and _has_evaluation(result["metrics"])
            for result in results
        )
        and all(item["known"] and item["equal"] for item in fairness.values())
        and all(item["known"] and item["equal"] for item in metric_alignment.values())
    )
    warnings = {}
    if not comparable:
        warnings["comparison_settings_incomplete_or_different"] = (
            "Check that both runs have completed evaluation, share quality metrics, and use matching comparison settings."
        )
        if any(
            not item["known"] or not item["equal"] for item in metric_alignment.values()
        ):
            warnings["metric_protocol_or_scoring_mismatch"] = (
                "Metric protocols or scoring semantics are missing or different."
            )
    return {
        "comparable": comparable,
        "fairness": fairness,
        "metric_alignment": metric_alignment,
        "warnings": list(warnings.values()),
        "warning_codes": list(warnings),
        "comparison_basis": COMPARISON_BASIS,
        "metric_ids": sorted(set.union(*metric_sets)) if metric_sets else [],
        "common_metric_ids": common,
        "results": results,
    }
