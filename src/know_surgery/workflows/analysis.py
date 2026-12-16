"""Collect measured results, write reports and reconstruct runs."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

import yaml

from . import EVIDENCE_LEVELS, _path, _summary_paths, _utc, _write_json, read_json
from .smoke import _has_smoke_evidence


def _run_inputs(paths: list[str]) -> list[Path]:
    """Avoid counting a run twice when its final checkpoint is also supplied."""
    runs = []
    for raw in paths:
        path = _path(raw).resolve()
        checkpoint = path.parent
        if path.name == "evals" and re.fullmatch(r"checkpoint-\d+", checkpoint.name):
            parent = checkpoint.parent
            state = parent / "trainer_state.json"
            if state.is_file() and read_json(state).get("global_step") == int(
                checkpoint.name.removeprefix("checkpoint-")
            ):
                path = parent
        if path not in runs:
            runs.append(path)
    return runs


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


def _artifact(path: Path, *, optional=False) -> dict:
    if optional and not path.is_file():
        return {}
    value = (
        yaml.safe_load(path.read_text(encoding="utf-8"))
        if path.suffix == ".yaml"
        else read_json(path)
    )
    if not isinstance(value, dict):
        raise ValueError(f"Expected an object in {path}")
    return value


def _summary_payload(run_dir: Path) -> dict[str, Any]:
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")
    metrics: dict[str, Any] = {}
    metric_details: dict[str, Any] = {}
    paper_columns: dict[str, Any] = {}
    paper_protocol_columns: dict[str, Any] = {}
    summary_files = []
    for path in _summary_paths(run_dir):
        payload = _artifact(path)
        summary_files.append(str(path))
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
            paired_evaluation = _artifact(eval_path)

        def append(key: str, value: Any, detail: dict | None = None) -> None:
            # Preserve the full metric key and evaluator/location, matching
            # the UI's IDs; two evaluators must never overwrite each other.
            metric_id = f"{evaluator}:{identity_phase}:{key}"
            context = {**payload, **(detail or {})}
            metrics[metric_id] = (
                value if type(value) in (int, float) and math.isfinite(value) else None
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
                metric_details[metric_id]["per_example_source"] = eval_path.relative_to(
                    run_dir
                ).as_posix()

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
            if type(value) in (int, float):
                append(key, value)
            elif value is None:
                append(key, None)
            elif isinstance(value, dict) and ("value" in value or "agg_value" in value):
                append(key, value.get("value", value.get("agg_value")), value)
    local = run_dir / "unlearning_metrics.json"
    explicit_evidence = None
    if local.exists():
        payload = read_json(local)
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
        payload = read_json(target_nll)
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
    trace = _artifact(run_dir / "run_trace.json", optional=True)
    if trace.get("runtime_seconds") is not None:
        metrics["runtime_seconds"] = trace["runtime_seconds"]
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
    manifest = _artifact(run_dir / "input_manifest.json", optional=True)
    environment = _artifact(run_dir / "environment.json", optional=True)
    resolved = _artifact(run_dir / "resolved_config.yaml", optional=True)
    trainer_args = resolved.get("trainer", {}).get("args", {})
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
    # A declared phase is not evidence an update actually happened.
    update_evidence = False
    state_file = run_dir / "trainer_state.json"
    operation = trace.get("operation") or resolved.get("operation")
    # A trainer state attached to an edit may be inherited from pretraining;
    # editing requires a completed editor result rather than a prior step count.
    if operation in {"inject", "unlearning", "unlearn"} and state_file.is_file():
        state = read_json(state_file)
        update_evidence = (
            type(state.get("global_step")) is int and state["global_step"] > 0
        )
    for name in ("edit_results.json", "independent_results.json"):
        file = run_dir / name
        if file.is_file():
            edit = _artifact(file)
            if edit.get("success") is True:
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
        "seed": trainer_args.get("seed"),
        "gpu_name": environment.get("gpu_name") or environment.get("cuda_devices"),
    }
    return {
        "run_dir": str(run_dir),
        "metrics": metrics,
        "metric_details": metric_details,
        "paper_columns": paper_columns,
        "paper_protocol_columns": paper_protocol_columns,
        "summary_files": summary_files,
        "trace": trace,
        "input_manifest": manifest,
        "environment": environment,
        "command": command or None,
        "update_evidence": update_evidence,
        "fairness": fairness,
        "evidence_level": evidence,
    }


def cmd_aggregate(args: argparse.Namespace) -> int:
    runs = [_summary_payload(path) for path in _run_inputs(args.run_dirs)]
    output = _write_json(
        _path(args.output),
        {"generated_at": _utc(), "runs": runs, "missing_metrics_are_null": True},
    )
    print(output)
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    payload = read_json(_path(args.input))
    json_output = _write_json(_path(args.json_output), payload)
    lines = [
        "# Know-Surgery Auditable Report",
        "",
        f"Generated: {_utc()}",
        "",
        "## Evidence",
        "",
        "```json",
        json.dumps(payload, ensure_ascii=False, indent=2),
        "```",
        "",
        "## Limitations",
        "",
        "- This report preserves the evidence level of its inputs.",
        "- Missing metrics are not replaced with zero.",
    ]
    md = _path(args.markdown_output)
    md.parent.mkdir(parents=True, exist_ok=True)
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(md)
    print(json_output)
    return 0


def cmd_reproduce(args: argparse.Namespace) -> int:
    run_dir = _path(args.run_dir)
    command_file = run_dir / "command.txt"
    if not command_file.exists():
        raise FileNotFoundError(command_file)
    command = command_file.read_text(encoding="utf-8").strip()
    if not command:
        raise ValueError("The run's command.txt is empty")
    payload = {
        "run_dir": str(run_dir),
        "command": command,
        "resolved_config": str(run_dir / "resolved_config.yaml")
        if (run_dir / "resolved_config.yaml").exists()
        else None,
        "environment": str(run_dir / "environment.json")
        if (run_dir / "environment.json").exists()
        else None,
        "checked_at": _utc(),
    }
    output = _write_json(_path(args.output), payload)
    print(output)
    return 0
