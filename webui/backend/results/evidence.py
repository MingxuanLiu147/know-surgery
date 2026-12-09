"""Identify run status, verified evidence and timeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .discovery import _history_link, _read_json
from .metrics import _has_evaluation, _scalar_metrics


def _run_status(run_dir: Path) -> str:
    """Explicit failure artifacts override a stale or contradictory success trace."""
    trace = _read_json(run_dir / "run_trace.json")
    for name in (
        "edit_results.json",
        "independent_results.json",
        "independent_progress.json",
        "run_manifest.json",
    ):
        artifact = _read_json(run_dir / name)
        if (
            artifact.get("success") is False
            or artifact.get("edit_success") is False
            or artifact.get("status") in {"failed", "error", "interrupted", "stopped"}
        ):
            return "failed"
    return trace.get("status") or (
        "completed" if _history_link(run_dir) else "configured"
    )


def run_evidence(run_dir: Path, metrics: list[dict[str, Any]] | None = None) -> str:
    """Classify saved evidence consistently for job and result views."""
    trace = _read_json(run_dir / "run_trace.json")
    metrics = _scalar_metrics(run_dir) if metrics is None else metrics
    if _run_status(run_dir) not in {"success", "completed"} or not _has_evaluation(
        metrics
    ):
        return "configured"
    unlearning = _read_json(run_dir / "unlearning_metrics.json")
    explicit = trace.get("evidence_level") or unlearning.get("status")
    if explicit in {"verified_smoke", "verified_result"}:
        # Reuse the Skill runtime's nonempty artifacts, successful edit and
        # positive sample-count checks. This import does not load models.
        from know_surgery.workflows.smoke import _has_smoke_evidence

        if _has_smoke_evidence(run_dir):
            if explicit == "verified_smoke":
                return explicit
            if (
                _read_json(run_dir / "input_manifest.json").get("complete_benchmark")
                is True
            ):
                return explicit
    return "local_validation"


def _timeline(run_dir: Path, metrics: list[dict[str, Any]]) -> list[dict[str, Any]]:
    status = _run_status(run_dir)
    execution_success = status in {"success", "completed"}
    history_link = _history_link(run_dir)
    metadata_dir = history_link[0] if history_link else run_dir
    return [
        {
            "id": "input",
            "label": {"en": "Input manifest", "zh": "输入清单"},
            "status": "completed"
            if (metadata_dir / "input_manifest.json").is_file()
            else "missing",
        },
        {
            "id": "compose",
            "label": {"en": "Resolved config", "zh": "配置解析"},
            "status": "completed"
            if (metadata_dir / "resolved_config.yaml").is_file()
            or (metadata_dir / ".hydra" / "config.yaml").is_file()
            else "missing",
        },
        {
            "id": "execute",
            "label": {"en": "Model surgery", "zh": "模型手术"},
            "status": "completed"
            if execution_success
            else "failed"
            if status in {"failed", "error", "interrupted", "stopped"}
            else "unknown",
        },
        {
            "id": "evaluate",
            "label": {"en": "Evaluation", "zh": "评估"},
            "status": "completed"
            if execution_success and _has_evaluation(metrics)
            else "missing",
        },
    ]
