"""Compare aggregate results under their recorded fairness conditions."""

from __future__ import annotations

import argparse
import json
import math
import re
from typing import Any

from .analysis import _run_inputs, _summary_payload
from .io import _path, _utc, _write_json


def cmd_compare(args: argparse.Namespace) -> int:
    runs = [_summary_payload(path) for path in _run_inputs(args.run_dirs)]
    keys = sorted(set().union(*(run["metrics"].keys() for run in runs)))
    rows = [
        {
            "run_dir": run["run_dir"],
            "method": run["trace"].get("method"),
            "evidence_level": run["evidence_level"],
            "metric_details": run["metric_details"],
            **{key: run["metrics"].get(key) for key in keys},
        }
        for run in runs
    ]
    fairness_fields = (
        "operation",
        "model_id",
        "model_revision",
        "dataset_id",
        "dataset_revision",
        "data_hashes",
        "scope",
        "protocol",
        "evidence_level",
        "complete_benchmark",
        "request_count",
        "seed",
        "gpu_name",
    )
    fairness: dict[str, dict[str, Any]] = {}
    for field in fairness_fields:
        values = [run["fairness"].get(field) for run in runs]
        fairness[field] = {
            "values": values,
            "known": all(value not in (None, "", [], {}) for value in values),
            "equal": len({json.dumps(value, sort_keys=True) for value in values}) == 1,
        }
    common = set.intersection(*(set(run["metrics"]) for run in runs)) if runs else set()
    common.discard("runtime_seconds")
    fairness_ok = all(item["known"] and item["equal"] for item in fairness.values())
    runs_ok = len(runs) >= 2 and all(
        run["trace"].get("status") in {"success", "completed"}
        and run["update_evidence"]
        for run in runs
    )
    alignment = {}
    comparable_metrics = []
    for key in sorted(common):
        contexts = [
            {
                field: run["metric_details"].get(key, {}).get(field)
                for field in (
                    "protocol_version",
                    "scoring",
                    "measurement_kind",
                    "unit",
                    "denominator",
                    "phase",
                    "per_example_count",
                    "evaluated_cases",
                )
            }
            for run in runs
        ]
        protocol_known = all(
            row["protocol_version"] not in (None, "")
            and row["scoring"] not in (None, "")
            for row in contexts
        )
        denominators_known = all(
            type(row["denominator"]) in (int, float)
            and math.isfinite(row["denominator"])
            and row["denominator"] > 0
            for row in contexts
        )
        finite = all(
            type(run["metrics"].get(key)) in (int, float)
            and math.isfinite(run["metrics"][key])
            for run in runs
        )
        post = all(
            str(row["phase"]).lower()
            in {
                "post",
                "post_edit",
                "post_update",
                "post_train",
                "after_update",
                "after_edit",
            }
            for row in contexts
        )
        equal = len({json.dumps(row, sort_keys=True) for row in contexts}) == 1
        metric_name = runs[0]["metric_details"].get(key, {}).get("metric_name", "")
        is_count = bool(
            re.search(
                r"(?:^|_)(?:count|counts|samples|examples|cases|edits|tokens|records|steps|numerator|denominator)$|^(?:num|n|total)_",
                metric_name,
            )
        )
        eligible = (
            protocol_known
            and denominators_known
            and finite
            and post
            and equal
            and not is_count
        )
        alignment[key] = {
            "values": contexts,
            "known": protocol_known,
            "equal": equal,
            "denominators_known": denominators_known,
            "finite": finite,
            "post_update": post,
            "is_count": is_count,
            "comparable": bool(eligible and fairness_ok and runs_ok),
        }
        if alignment[key]["comparable"]:
            comparable_metrics.append(key)
    result_metrics = [key for key, item in alignment.items() if not item["is_count"]]
    comparable = bool(result_metrics) and all(
        alignment[key]["comparable"] for key in result_metrics
    )
    partially_comparable = bool(comparable_metrics) and not comparable
    output = _write_json(
        _path(args.output),
        {
            "generated_at": _utc(),
            "comparable": comparable,
            "partially_comparable": partially_comparable,
            "fairness": fairness,
            "metric_alignment": alignment,
            "comparable_metrics": comparable_metrics,
            "metric_keys": keys,
            "rows": rows,
            "limitations": (
                []
                if comparable
                else [
                    (
                        "Only metrics listed in comparable_metrics passed; the full table is not comparable."
                        if partially_comparable
                        else "Runs are not ranked: verified updates, finite post-update metrics, known matching identities, denominators and scoring protocols are required."
                    )
                ]
            ),
        },
    )
    print(output)
    return 0
