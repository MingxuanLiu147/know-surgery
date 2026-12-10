"""Read-only index of saved run artifacts."""

from __future__ import annotations

import hashlib
import threading
import time
from pathlib import Path
from typing import Any

from know_surgery.core.fs_safety import contained

from .definitions import COMPARISON_BASIS, CURATED_DEMOS
from .discovery import (
    _candidate_dirs,
    _checkpoint_eval_dir,
    _independent_cases,
    _modality,
    _model_display,
    _operation,
    _quality_tier,
    _read_json,
    _relative,
    _result_id,
    _run_eval_dirs,
)
from .evidence import _run_status, _timeline, run_evidence
from .fairness import compare_results
from .metadata import _resolved_metadata
from .metrics import _has_evaluation, _scalar_metrics


class ResultStore:
    """Read-only result index rooted at repository saves."""

    def __init__(self, root: Path | None = None):
        # The public module owns the configurable default result root.
        from . import ROOT

        self.root = Path(root) if root is not None else ROOT
        # Explicit fixture/custom roots retain their historical discovery scope.
        self._include_internal = (
            root is not None and self.root.resolve() != ROOT.resolve()
        )
        self._paths: dict[str, Path] = {}
        self._index_lock = threading.Lock()
        self._summaries = []
        self._expires = 0.0

    def list_cached(self, limit: int, refresh: bool = False) -> list[dict]:
        """Coalesce browser index scans. Opening or comparing a result still reads its files."""
        with self._index_lock:
            if refresh or time.monotonic() >= self._expires:
                self._summaries = self.list(limit=500)
                self._expires = time.monotonic() + 30
            return self._summaries[:limit]

    def _map(self) -> dict[str, Path]:
        values = {}
        for run_dir in _candidate_dirs(
            self.root, include_internal=True, include_nested=True
        ):
            relative = _relative(run_dir, self.root)
            values[_result_id(relative)] = run_dir
        return values

    def detail_for_path(self, run_dir: Path) -> dict[str, Any]:
        relative = _relative(run_dir, self.root)
        result_id = _result_id(relative)
        if run_dir.resolve().is_relative_to(self.root.resolve()):
            self._paths[result_id] = run_dir
        metrics = _scalar_metrics(run_dir)
        metadata = _resolved_metadata(run_dir)
        history = metadata.get("history")
        name = run_dir.name
        for demo in CURATED_DEMOS:
            if run_dir.resolve() == (self.root / demo["path"]).resolve():
                name = demo["title"]["en"] + " · Saved example"
        if history:
            method = metadata.get("trainer") or history["parent_run"]
            name = f"{str(method).removesuffix('Editor')} · step {history['step']}"
        trace = _read_json(run_dir / "run_trace.json")
        status = _run_status(run_dir)
        unlearning = _read_json(run_dir / "unlearning_metrics.json")
        files = sorted(
            _relative(path, run_dir)
            for path in run_dir.iterdir()
            if path.is_file() and path.suffix in {".json", ".yaml", ".txt", ".log"}
        )
        for evaluation in _run_eval_dirs(run_dir):
            files.extend(
                path.relative_to(run_dir).as_posix()
                for path in sorted(evaluation.glob("*.json"))
                if path.is_file() and contained(path, [run_dir])
            )
        for _, case_dir in _independent_cases(run_dir):
            files.extend(
                path.relative_to(run_dir).as_posix()
                for path in (
                    case_dir / "edit_SUMMARY.json",
                    case_dir / "edit_EVAL.json",
                )
                if path.is_file() and path.resolve().parent == case_dir.resolve()
            )
        warnings = []
        if not _has_evaluation(metrics):
            warnings.append("This run has no completed evaluation metrics.")
        if any(
            _has_evaluation([metric]) and not metric.get("protocol_version")
            for metric in metrics
        ):
            warnings.append("Some metrics do not record protocol or scoring metadata.")
        return {
            "id": result_id,
            "name": name,
            "path": relative,
            "operation": _operation(relative),
            "model_display": _model_display(
                metadata.get("model") or trace.get("model_id")
            ),
            "modality": _modality(relative, metadata),
            "quality_tier": _quality_tier(relative, status, metrics),
            "evidence_level": run_evidence(run_dir, metrics),
            "status": status,
            "updated_at": run_dir.stat().st_mtime,
            "metadata": {
                **metadata,
                "scope": history["evaluation_scope"]
                if history
                else unlearning.get("scope"),
                "finished_at": trace.get("finished_at_utc"),
            },
            "metrics": metrics,
            "comparison_basis": COMPARISON_BASIS,
            "warnings": warnings,
            "timeline": _timeline(run_dir, metrics),
            "files": files,
            "command": (
                (run_dir / "command.txt").read_text(encoding="utf-8").strip()
                if (run_dir / "command.txt").is_file()
                else None
            ),
        }

    def list(self, *, limit: int = 200) -> list[dict[str, Any]]:
        rows = []
        for run_dir in _candidate_dirs(
            self.root, include_internal=self._include_internal
        ):
            detail = self.detail_for_path(run_dir)
            rows.append(
                {
                    key: detail[key]
                    for key in (
                        "id",
                        "name",
                        "path",
                        "operation",
                        "model_display",
                        "modality",
                        "quality_tier",
                        "evidence_level",
                        "status",
                        "updated_at",
                        "metadata",
                        "metrics",
                        "comparison_basis",
                        "warnings",
                    )
                }
            )
        # Apply the cap after classification, so recent auxiliary artifacts cannot
        # displace older completed experiments from the default selection list.
        rows.sort(
            key=lambda row: (row["quality_tier"] == "curated", row["updated_at"]),
            reverse=True,
        )
        return rows[:limit]

    def get(self, result_id: str) -> dict[str, Any]:
        return self.detail_for_path(self.path(result_id))

    def path(self, result_id: str) -> Path:
        run_dir = self._paths.get(result_id)
        if run_dir is None or not run_dir.is_dir():
            self._paths.update(self._map())
            run_dir = self._paths.get(result_id)
        if (
            run_dir is None
            or not run_dir.is_dir()
            or not run_dir.resolve().is_relative_to(self.root.resolve())
        ):
            raise KeyError(result_id)
        return run_dir

    def metadata(self, result_id: str) -> dict[str, Any]:
        """Return recorded result and metric context without loading example text."""
        result = self.get(result_id)
        return {
            "result_id": result_id,
            **{
                key: result[key]
                for key in (
                    "operation",
                    "status",
                    "evidence_level",
                    "metadata",
                    "metrics",
                    "comparison_basis",
                    "warnings",
                )
            },
        }

    def cases(
        self,
        result_id: str,
        *,
        offset: int = 0,
        limit: int = 50,
        metric_id: str | None = None,
    ) -> dict[str, Any]:
        """Page through saved evaluator examples; never use targets as responses."""
        if (
            type(offset) is not int
            or offset < 0
            or type(limit) is not int
            or not 1 <= limit <= 100
        ):
            raise ValueError(
                "offset must be nonnegative and limit must be between 1 and 100"
            )
        from ..cases import read_cases

        run_dir = self.path(result_id)
        metrics = _scalar_metrics(run_dir)
        rows, warnings = read_cases(
            run_dir,
            metrics,
            checkpoint_eval=_checkpoint_eval_dir(run_dir),
        )
        for evaluation in _run_eval_dirs(run_dir):
            if evaluation == _checkpoint_eval_dir(run_dir):
                continue
            # Reuse the case adapter with the root-relative source identity.
            # Only append this directory's rows (root records were read above).
            child_rows, child_warnings = read_cases(
                run_dir, metrics, checkpoint_eval=evaluation
            )
            prefix = evaluation.relative_to(run_dir).as_posix() + "/"
            rows.extend(row for row in child_rows if row["source"].startswith(prefix))
            warnings.extend(
                warning for warning in child_warnings if warning not in warnings
            )
        aggregate_metrics = {
            metric["metric_name"]: metric
            for metric in metrics
            if metric["source"] == "independent_SUMMARY.json"
        }
        for case_index, case_dir in _independent_cases(run_dir):
            child_metrics = _scalar_metrics(case_dir)
            child_by_id = {metric["id"]: metric for metric in child_metrics}
            child_rows, child_warnings = read_cases(case_dir, child_metrics)
            prefix = case_dir.relative_to(run_dir).as_posix()
            warnings.extend(f"{prefix}: {warning}" for warning in child_warnings)
            for row in child_rows:
                child_metric = child_by_id[row["metric_id"]]
                metric = aggregate_metrics.get(child_metric["metric_name"])
                if metric is None:
                    continue
                source = f"{prefix}/{row['source']}"
                rows.append(
                    {
                        **row,
                        "id": hashlib.sha256(
                            f"{source}#{row['source_pointer']}".encode()
                        ).hexdigest()[:20],
                        "metric_id": metric["id"],
                        "evaluator": metric["evaluator"],
                        "phase": metric["phase"],
                        "case_index": case_index,
                        "source": source,
                    }
                )
        if rows:
            warnings = [
                warning
                for warning in warnings
                if warning
                != "No supported per-example records were saved for this result."
            ]
        if metric_id is not None:
            rows = [row for row in rows if row["metric_id"] == metric_id]
        return {
            "result_id": result_id,
            "offset": offset,
            "limit": limit,
            "total": len(rows),
            "has_more": offset + limit < len(rows),
            "cases": rows[offset : offset + limit],
            "warnings": warnings,
        }

    def demos(self) -> list[dict[str, Any]]:
        rows = []
        for demo in CURATED_DEMOS:
            path = self.root / demo["path"]
            if not path.is_dir():
                continue
            detail = self.detail_for_path(path)
            if detail["status"] not in {"success", "completed"} or not _has_evaluation(
                detail["metrics"]
            ):
                continue
            metadata = detail["metadata"]
            if (
                Path(str(metadata.get("model", ""))).name != demo["model"]
                or metadata.get("trainer") != demo["trainer"]
                or metadata.get("dataset") != demo["datasets"]
            ):
                continue
            related = demo.get("related")
            if related and (self.root / related).is_dir():
                related_detail = self.detail_for_path(self.root / related)
                existing = {item["id"] for item in detail["metrics"]}
                detail["metrics"].extend(
                    item
                    for item in related_detail["metrics"]
                    if item["id"] not in existing
                )
            rows.append({**demo, "result": detail})
        return rows

    def compare(self, result_ids: list[str]) -> dict[str, Any]:
        return compare_results(
            result_ids, [self.get(result_id) for result_id in result_ids]
        )
