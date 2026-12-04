"""Read native run evidence and preserve metric source, scope and missing values."""

from __future__ import annotations

import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from .io import _read_json

EVIDENCE_LEVELS = {
    "planned",
    "configured",
    "local_validation",
    "verified_smoke",
    "verified_result",
}


def _summary_paths(run_dir: Path) -> list[Path]:
    """Read root summaries and only the checkpoint matching final Trainer state."""
    paths = sorted(run_dir.glob("*_SUMMARY.json"))
    state = run_dir / "trainer_state.json"
    if state.is_file():
        step = _read_json(state).get("global_step")
        if type(step) is int and step >= 0:
            paths.extend(
                sorted(
                    (run_dir / f"checkpoint-{step}" / "evals").glob("*_SUMMARY.json")
                )
            )
    return list(
        dict.fromkeys(
            path for path in paths if path.resolve().is_relative_to(run_dir.resolve())
        )
    )


def unique_run_inputs(paths) -> list[Path]:
    """Avoid counting a run twice when its final checkpoint is also supplied."""
    runs = []
    for supplied in paths:
        path = supplied.resolve()
        checkpoint = path.parent
        if path.name == "evals" and re.fullmatch(r"checkpoint-\d+", checkpoint.name):
            parent = checkpoint.parent
            state = parent / "trainer_state.json"
            if state.is_file() and _read_json(state).get("global_step") == int(
                checkpoint.name.removeprefix("checkpoint-")
            ):
                path = parent
        if path not in runs:
            runs.append(path)
    return runs


def _has_smoke_evidence(
    run_dir: Path, *, started_at: str | None = None, expected_count: int | None = None
) -> bool:
    required = [
        run_dir / name
        for name in (
            "resolved_config.yaml",
            "run_trace.json",
            "command.txt",
            "environment.json",
            "input_manifest.json",
        )
    ]
    metrics = _summary_paths(run_dir)
    metrics.extend(
        path for path in (run_dir / "unlearning_metrics.json",) if path.is_file()
    )
    edit_result_path = next(
        (
            run_dir / name
            for name in ("edit_results.json", "independent_results.json")
            if (run_dir / name).is_file()
        ),
        None,
    )
    if edit_result_path is not None:
        required.append(edit_result_path)
    if not metrics or not all(
        path.is_file() and path.stat().st_size for path in required
    ):
        return False
    if started_at:
        started = datetime.fromisoformat(started_at).timestamp()
        if any(path.stat().st_mtime < started - 1 for path in [*required, *metrics]):
            return False
    try:
        trace = _read_json(run_dir / "run_trace.json")
        manifest = _read_json(run_dir / "input_manifest.json")
        count = manifest.get(
            "request_count", manifest.get("records", manifest.get("num_examples"))
        )
        if count is None:
            count = trace.get("scope", {}).get("edited_records")
        if count is None:
            count = manifest.get("consumed_records")
        if count is None:
            used = manifest.get("used_samples", {})
            count = (
                sum(value for value in used.values() if isinstance(value, int)) or None
            )
        if edit_result_path is not None:
            edit = _read_json(edit_result_path)
            requested = edit.get("requested_count")
            if edit.get("success") is not True or type(requested) is not int:
                return False
            if "successful_cases" in edit:
                committed = edit["successful_cases"]
            else:
                steps = edit.get("step_results", [edit.get("result", {})])
                if not steps or any(
                    step.get("success") is not True
                    or type(step.get("edited_count")) is not int
                    for step in steps
                ):
                    return False
                committed = sum(step["edited_count"] for step in steps)
            if type(committed) is not int or committed != requested:
                return False
            if count is not None and count != committed:
                return False
            count = committed
        return (
            trace.get("status") in {"success", "completed"}
            and type(count) is int
            and count > 0
            and (expected_count is None or count == expected_count)
            and all(
                isinstance(payload, dict) and payload
                for payload in map(_read_json, metrics)
            )
        )
    except (ValueError, TypeError, AttributeError):
        return False


def _edit_metric_observations(evaluation, key, phase):
    """Locate the matching native observation stream; a derived score may have none."""
    if not isinstance(evaluation, dict) or (
        evaluation.get("phase") and evaluation["phase"] != phase
    ):
        return {}
    main_counts = {
        "reliability": "total_samples",
        "generalization": "total_rephrase_samples",
        "locality": "total_locality_samples",
        "portability": "total_portability_samples",
    }
    row_fields = ()
    rows_key = "per_example"
    if key in main_counts:
        group, total_key = key, main_counts[key]
    elif key in {"sequence_success", "generation_exact_match"}:
        group, total_key, row_fields = "reliability", "total_samples", (key,)
    elif key in {"bleu4", "rouge1", "rouge2", "rouge_l", "token_f1", "exact_match"}:
        group, total_key, row_fields = "long_form", "total_samples", (key,)
    elif key in {"mmlu_pre_accuracy", "mmlu_post_accuracy", "mmlu_accuracy_delta"}:
        group, total_key, rows_key = (
            "long_form",
            "mmlu_total_samples",
            "mmlu_per_example",
        )
        row_fields = {
            "mmlu_pre_accuracy": ("pre_correct",),
            "mmlu_post_accuracy": ("post_correct",),
            "mmlu_accuracy_delta": ("pre_correct", "post_correct"),
        }[key]
    else:
        # Composite and embedding-based scores do not record per-metric observations.
        return {}
    section = evaluation.get(group)
    if not isinstance(section, dict):
        return {}
    rows, total = section.get(rows_key), section.get(total_key)
    if not isinstance(rows, list) or type(total) is not int or len(rows) != total:
        return {}
    count = total
    if row_fields:
        observed = []
        for row in rows:
            if not isinstance(row, dict) or any(
                field not in row for field in row_fields
            ):
                return {}
            values = [row[field] for field in row_fields]
            if any(
                value is not None
                and not (isinstance(value, (int, float)) and math.isfinite(value))
                for value in values
            ):
                return {}
            observed.append(tuple(value is not None for value in values))
        if len(row_fields) == 2:
            # Delta subtracts two means. Differently populated nonempty means
            # do not have one shared observation count.
            if (
                any(row[0] for row in observed)
                and any(row[1] for row in observed)
                and any(row[0] != row[1] for row in observed)
            ):
                return {}
        count = sum(all(row) for row in observed)
    result = {"per_example_count": count, "per_example_field": f"{group}.{rows_key}"}
    if key in main_counts and type(section.get("evaluated_cases")) is int:
        result["evaluated_cases"] = section["evaluated_cases"]
    return result


def _native_summary_metrics(run_dir):
    metrics: dict[str, Any] = {}
    metric_details: dict[str, Any] = {}
    paper_columns: dict[str, Any] = {}
    paper_protocol_columns: dict[str, Any] = {}
    summary_files = []
    for path in _summary_paths(run_dir):
        payload = _read_json(path)
        summary_files.append(str(path))
        if isinstance(payload, dict):
            source = path.relative_to(run_dir).as_posix()
            evaluator = path.stem.removesuffix("_SUMMARY")
            location = path.parent.relative_to(run_dir).as_posix()
            location = "run" if location == "." else location
            phase = payload.get("phase") or location
            identity_phase = phase if phase == location else f"{location}/{phase}"
            # Evaluation logs can be large; parse the paired file at most once.
            eval_path = path.with_name("edit_EVAL.json")
            paired_evaluation = None
            if (
                evaluator == "edit"
                and payload.get("phase")
                in (None, "post", "post_edit", "post_update", "after_edit")
                and eval_path.is_file()
            ):
                paired_evaluation = _read_json(eval_path)

            def append(key: str, value: Any, detail: dict | None = None) -> None:
                # Preserve the full metric key and evaluator/location, matching
                # the UI's IDs; two evaluators must never overwrite each other.
                metric_id = f"{evaluator}:{identity_phase}:{key}"
                context = {**payload, **(detail or {})}
                metrics[metric_id] = (
                    value
                    if type(value) in (int, float) and math.isfinite(value)
                    else None
                )
                metric_details[metric_id] = {
                    **(detail or {}),
                    "metric_name": key,
                    "evaluator": evaluator,
                    "phase": phase,
                    "source": source,
                    **{
                        name: context.get(name)
                        for name in (
                            "protocol_version",
                            "scoring",
                            "measurement_kind",
                            "denominator",
                            "numerator",
                            "unit",
                            "unavailable_reason",
                        )
                    },
                }
                reason = context.get(f"{key}_unavailable_reason")
                if reason is not None:
                    metric_details[metric_id]["unavailable_reason"] = reason
                elif metrics[metric_id] is not None:
                    metric_details[metric_id]["unavailable_reason"] = None
                # Counts in edit_EVAL are observations, not necessarily the
                # denominator of a macro-averaged score. Keep them separate.
                counts = _edit_metric_observations(
                    paired_evaluation, key, payload.get("phase")
                )
                if counts:
                    metric_details[metric_id].update(counts)
                    metric_details[metric_id]["per_example_source"] = (
                        eval_path.relative_to(run_dir).as_posix()
                    )

            nested_metrics = payload.get("metrics")
            if isinstance(nested_metrics, dict):
                for key, detail in nested_metrics.items():
                    if isinstance(detail, dict):
                        append(key, detail.get("mean"), detail)
            if isinstance(payload.get("paper_columns"), dict):
                paper_columns = payload["paper_columns"]
            if isinstance(payload.get("paper_protocol_columns"), dict):
                paper_protocol_columns = payload["paper_protocol_columns"]
            for key, value in payload.items():
                if key in {
                    "protocol_version",
                    "scoring",
                    "measurement_kind",
                    "phase",
                    "denominator",
                    "numerator",
                    "unit",
                    "unavailable_reason",
                } or key.endswith("_unavailable_reason"):
                    continue
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    append(key, value)
                elif value is None:
                    append(key, None)
                elif isinstance(value, dict) and (
                    "value" in value or "agg_value" in value
                ):
                    append(key, value.get("value", value.get("agg_value")), value)
    return {
        "metrics": metrics,
        "metric_details": metric_details,
        "paper_columns": paper_columns,
        "paper_protocol_columns": paper_protocol_columns,
        "summary_files": summary_files,
    }


def _training_metrics(run_dir, metrics):
    local = run_dir / "unlearning_metrics.json"
    explicit_evidence = None
    if local.exists():
        payload = _read_json(local)
        explicit_evidence = payload.get("status")
        for key in (
            "forget_nll_change",
            "retain_nll_change",
            "base_forget_nll",
            "edited_forget_nll",
            "base_retain_nll",
            "edited_retain_nll",
        ):
            if key in payload:
                metrics[key] = payload[key]
    target_nll = run_dir / "target_nll.json"
    if target_nll.exists():
        payload = _read_json(target_nll)
        metrics.update(
            {
                "base_target_nll": payload.get("base", {}).get(
                    "weighted_target_token_nll"
                ),
                "post_target_nll": payload.get("post", {}).get(
                    "weighted_target_token_nll"
                ),
                "target_nll_delta": payload.get("delta_post_minus_base"),
            }
        )
    return explicit_evidence


def _evidence_level(run_dir, trace, metrics, explicit_evidence):
    evaluation_present = any(
        key != "runtime_seconds" and value is not None for key, value in metrics.items()
    )
    trace_evidence = trace.get("evidence_level")
    evidence = (
        trace_evidence
        if trace_evidence in EVIDENCE_LEVELS
        else explicit_evidence
        if explicit_evidence in EVIDENCE_LEVELS
        else "verified_smoke"
        if _has_smoke_evidence(run_dir)
        else "local_validation"
        if metrics
        else "configured"
    )
    if evidence in {"verified_smoke", "verified_result"} and not evaluation_present:
        evidence = "local_validation"
    return evidence


def _update_evidence(run_dir, trace, resolved):
    # A declared phase is not evidence an update actually happened.
    update_evidence = False
    state_file = run_dir / "trainer_state.json"
    operation = trace.get("operation") or (
        resolved.get("operation") if isinstance(resolved, dict) else None
    )
    # A trainer state attached to an edit may be inherited from pretraining;
    # editing requires a completed editor result rather than a prior step count.
    if operation in {"inject", "unlearning", "unlearn"} and state_file.is_file():
        state = _read_json(state_file)
        update_evidence = (
            type(state.get("global_step")) is int and state["global_step"] > 0
        )
    for name in ("edit_results.json", "independent_results.json"):
        file = run_dir / name
        if file.is_file():
            edit = _read_json(file)
            if isinstance(edit, dict) and edit.get("success") is True:
                count = edit.get("successful_cases")
                if type(count) is not int:
                    result = edit.get("result", {})
                    count = (
                        result.get("edited_count")
                        if isinstance(result, dict) and result.get("success") is True
                        else None
                    )
                requested = edit.get("requested_count")
                update_evidence |= (
                    type(count) is int
                    and count > 0
                    and type(requested) is int
                    and count == requested
                )
    return update_evidence


def _optional_json(path):
    return _read_json(path) if path.exists() else {}


def _summary_payload(run_dir: Path) -> dict[str, Any]:
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")
    summaries = _native_summary_metrics(run_dir)
    metrics = summaries["metrics"]
    explicit_evidence = _training_metrics(run_dir, metrics)
    trace = _optional_json(run_dir / "run_trace.json")
    if trace.get("runtime_seconds") is not None:
        metrics["runtime_seconds"] = trace["runtime_seconds"]
    evidence = _evidence_level(run_dir, trace, metrics, explicit_evidence)
    manifest = _optional_json(run_dir / "input_manifest.json")
    environment = _optional_json(run_dir / "environment.json")
    resolved = (
        yaml.safe_load((run_dir / "resolved_config.yaml").read_text(encoding="utf-8"))
        if (run_dir / "resolved_config.yaml").exists()
        else {}
    )
    trainer_args = (
        resolved.get("trainer", {}).get("args", {})
        if isinstance(resolved, dict)
        else {}
    )
    # Older and current producers use different manifest keys.
    data_hashes = sorted(
        {
            item["sha256"].lower()
            for group in (manifest.get("data_files", []), manifest.get("datasets", []))
            if isinstance(group, list)
            for item in group
            if isinstance(item, dict)
            and isinstance(item.get("sha256"), str)
            and re.fullmatch(r"[0-9a-fA-F]{64}", item["sha256"])
        }
    )
    command_file = run_dir / "command.txt"
    command = (
        command_file.read_text(encoding="utf-8").strip()
        if command_file.is_file()
        else None
    )
    fairness = {
        "operation": trace.get("operation"),
        "model_id": trace.get("model_id"),
        "model_revision": trace.get("model_revision"),
        "dataset_id": trace.get("dataset_id"),
        "dataset_revision": trace.get("dataset_revision"),
        "data_hashes": data_hashes,
        "scope": trace.get("scope"),
        "protocol": trace.get("protocol"),
        "evidence_level": evidence,
        "complete_benchmark": manifest.get("complete_benchmark"),
        "request_count": manifest.get("request_count"),
        "seed": trainer_args.get("seed") if isinstance(trainer_args, dict) else None,
        "gpu_name": environment.get("gpu_name")
        if isinstance(environment, dict)
        else None,
    }
    return {
        "run_dir": str(run_dir),
        **summaries,
        "trace": trace,
        "input_manifest": manifest,
        "environment": environment,
        "command": command or None,
        "update_evidence": _update_evidence(run_dir, trace, resolved),
        "fairness": fairness,
        "evidence_level": evidence,
    }
