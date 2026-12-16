"""Find run, case, history and evaluation artifact directories."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from pathlib import Path
from typing import Any

import yaml

from know_surgery.core.fs_safety import contained

from .definitions import CURATED_DEMOS


logger = logging.getLogger(__name__)


def _read_mapping(path: Path, load) -> dict[str, Any]:
    """Skip absent artifacts, surface corrupt files without losing other runs."""
    try:
        if path.stat().st_size > 12 * 1024 * 1024:
            logger.warning("Skipping oversized result file %s", path)
            return {}
        payload = load(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, UnicodeError, json.JSONDecodeError, yaml.YAMLError) as exc:
        logger.warning("Unreadable result file %s (%s)", path, type(exc).__name__)
        return {}
    if not isinstance(payload, dict):
        logger.warning("Expected an object in %s", path)
        return {}
    return payload


def _read_json(path: Path) -> dict[str, Any]:
    return _read_mapping(path, json.loads)


def _read_yaml(path: Path) -> dict[str, Any]:
    return _read_mapping(path, yaml.safe_load)


def _relative(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path)


def _result_id(relative_path: str) -> str:
    return hashlib.sha256(relative_path.encode("utf-8")).hexdigest()[:20]


def _operation(relative_path: str) -> str:
    parts = Path(relative_path).parts
    if len(parts) < 2:
        return "unknown"
    lane = parts[1]
    if parts[:2] == ("examples", "counterfact_anyedit"):
        return "edit"
    return {
        "unlearn": "unlearning",
        "unlearning": "unlearning",
        "inject": "inject",
        "edit": "edit",
        "eval": "evaluation",
        "mm_unlearn": "unlearning",
        "mm_edit": "edit",
        "mm_inject": "inject",
    }.get(lane, "unknown")


_INTERNAL_RESULT_ROOTS = {"agent_skills", "validation", "smoke"}
_AUXILIARY_RESULT_PATH = re.compile(
    r"(?:^|[/_.-])(?:smoke|debug|tiny|test|calibration|recovery|audit|tmp|"
    r"probe|resume|tail_fix|reload|initial|quick)(?:$|[/_.-]|\d)"
    r"|(?:^|/)history/step_|(?:^|/)checkpoint-\d+",
    re.IGNORECASE,
)


def _model_display(source: Any) -> str:
    """Display a saved model identifier without using a snapshot hash as its name."""
    if not isinstance(source, str) or not source.strip() or "${" in source:
        return "Unknown model"
    parts = Path(source.strip().replace("\\", "/")).parts
    for part in parts:
        if part.startswith("models--"):
            fields = part.split("--")
            if len(fields) >= 3 and fields[-1]:
                return fields[-1]
    ignored = {
        "snapshots",
        "snapshot",
        "models",
        "model",
        "hub",
        "cache",
        "huggingface",
    }
    for part in reversed(parts):
        if part in {"/", ".", ".."} or part.casefold() in ignored:
            continue
        if re.fullmatch(r"[0-9a-f]{32,64}", part, re.IGNORECASE):
            continue
        if re.fullmatch(r"checkpoint-\d+", part, re.IGNORECASE):
            continue
        return part
    return "Unknown model"


def _modality(relative_path: str, metadata: dict[str, Any]) -> str:
    """Prefer the saved modality; use recognizable model/dataset families otherwise."""
    explicit = metadata.get("modality")
    if explicit in {"text", "multimodal"}:
        return explicit
    parts = Path(relative_path).parts
    if len(parts) >= 2 and parts[1] in {"mm_unlearn", "mm_edit", "mm_inject"}:
        return "multimodal"
    identifiers = " ".join(
        str(metadata.get(key) or "") for key in ("model", "trainer", "dataset")
    )
    if re.search(
        r"qwen[\d._-]*vl|llava|mllmu|mmedit|mmke[_-]?bench|vlkeb|"
        r"canonical_mm|clear_unlearn|(?:^|[/\s])MM(?:Unlearn|Grad|NPO|KL|RMU|FT|_)",
        identifiers,
        re.IGNORECASE,
    ):
        return "multimodal"
    return "text"


def _quality_tier(
    relative_path: str, status: str, metrics: list[dict[str, Any]]
) -> str:
    """Curated denotes a measured, completed run, not a fair-ranking guarantee."""
    has_quality = any(
        metric.get("category") in {"efficacy", "side_effect"}
        and type(metric.get("value")) in (int, float)
        and math.isfinite(metric["value"])
        and not metric.get("unavailable_reason")
        for metric in metrics
    )
    return (
        "curated"
        if status in {"success", "completed"}
        and has_quality
        and not _AUXILIARY_RESULT_PATH.search(relative_path)
        else "auxiliary"
    )


def _independent_cases(run_dir: Path) -> list[tuple[int, Path]]:
    """Follow only cases explicitly indexed by this independent edit run."""
    index_path = run_dir / "independent_results.json"
    if index_path.resolve().parent != run_dir.resolve():
        return []
    index = _read_json(index_path)
    records = index.get("cases")
    if index.get("edit_type") != "independent" or not isinstance(records, list):
        return []
    paths = []
    seen = set()
    for record in records:
        if not isinstance(record, dict):
            return []
        case_index = record.get("case_index")
        if type(case_index) is not int or case_index < 0 or case_index in seen:
            return []
        seen.add(case_index)
        relative = Path("independent_cases") / f"{case_index:05d}"
        recorded = record.get("output_dir")
        # Stored paths can contain the original checkout prefix. Rebase only
        # this fixed indexed suffix, never follow an arbitrary saved pathname.
        if not isinstance(recorded, str) or Path(recorded).parts[-2:] != relative.parts:
            continue
        case_dir = run_dir / relative
        if case_dir.resolve() != run_dir.resolve() / relative:
            continue
        summary_path = case_dir / "edit_SUMMARY.json"
        if summary_path.resolve().parent != case_dir.resolve():
            continue
        summary = _read_json(summary_path)
        if not summary or summary != record.get("summary"):
            continue
        paths.append((case_index, case_dir))
    return paths


def _candidate_dirs(
    root: Path, *, include_internal: bool = False, include_nested: bool = False
) -> list[Path]:
    """Index visible runs by default, retaining a separate complete lookup for old IDs."""
    saves = root / "saves"
    directories: set[Path] = {
        root / demo["path"]
        for demo in CURATED_DEMOS
        if (root / demo["path"] / "run_trace.json").is_file()
    }
    indexed_cases: dict[Path, set[Path]] = {}
    patterns = (
        "run_trace.json",
        "*_SUMMARY.json",
        "unlearning_metrics.json",
        "target_nll.json",
        "edit_results.json",
        "independent_progress.json",
    )
    search_roots = (
        [saves]
        if include_internal
        else [
            path
            for path in saves.iterdir()
            if path.is_dir() and path.name not in _INTERNAL_RESULT_ROOTS
        ]
        if saves.is_dir()
        else []
    )
    for pattern in patterns:
        for path in (match for base in search_roots for match in base.rglob(pattern)):
            directory = path.parent
            if not contained(directory, [root]):
                continue
            if include_nested:
                directories.add(directory)
            checkpoint = directory.parent
            if (
                directory.name == "evals"
                and checkpoint.name.startswith("checkpoint-")
                and checkpoint.name.removeprefix("checkpoint-").isdigit()
                and any(
                    (checkpoint.parent / name).is_file()
                    for name in (
                        "trainer_state.json",
                        "run_trace.json",
                        "resolved_config.yaml",
                    )
                )
            ):
                directory = checkpoint.parent
            elif directory.name in {"eval", "evals"} and any(
                (directory.parent / name).is_file()
                for name in (
                    "run_trace.json",
                    "resolved_config.yaml",
                    "trainer_state.json",
                )
            ):
                directory = directory.parent
            if directory.parent.name == "independent_cases":
                parent = directory.parent.parent
                if parent not in indexed_cases:
                    indexed_cases[parent] = {
                        path for _, path in _independent_cases(parent)
                    }
                if directory in indexed_cases[parent]:
                    directory = parent
            directories.add(directory)
    return sorted(
        directories,
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )


def _history_link(run_dir: Path) -> tuple[Path, dict[str, Any]] | None:
    """Link a saved evaluation to its parent only through a matching history index."""
    history_dir = run_dir.parent
    if (
        history_dir.name != "history"
        or run_dir.resolve().parent != history_dir.resolve()
    ):
        return None
    index_path = history_dir / "index.json"
    if index_path.resolve().parent != history_dir.resolve():
        return None
    index = _read_json(index_path)
    records = index.get("checkpoints")
    if index.get("schema_version") != 1 or not isinstance(records, list):
        return None
    matches = [
        record
        for record in records
        if isinstance(record, dict) and record.get("artifacts_dir") == run_dir.name
    ]
    if len(matches) != 1:
        return None
    record = matches[0]
    step, indices = record.get("step"), record.get("evaluated_request_indices")
    if (
        type(step) is not int
        or step <= 0
        or not isinstance(indices, list)
        or not indices
        or len(indices) > step
        or any(
            type(value) is not int or value < 0 or value >= step for value in indices
        )
        or len(set(indices)) != len(indices)
        or not isinstance(record.get("evaluation_scope"), str)
        or not record["evaluation_scope"]
    ):
        return None
    summary_path = run_dir / "edit_SUMMARY.json"
    if summary_path.resolve().parent != run_dir.resolve():
        return None
    summary = _read_json(summary_path)
    if not summary or summary != record.get("summary"):
        return None
    return history_dir.parent, {
        "step": step,
        "reference": index.get("reference"),
        "evaluation_scope": record["evaluation_scope"],
        "evaluated_request_indices": indices,
        "parent_run": history_dir.parent.name,
        "index_source": "history/index.json",
    }


def _checkpoint_eval_dir(run_dir: Path) -> Path | None:
    """Select only evaluations matching the saved final Trainer state.

    Directory names or modification times alone cannot distinguish an interim
    checkpoint from the model saved at the run root.
    """
    step = _read_json(run_dir / "trainer_state.json").get("global_step")
    if type(step) is not int or step < 0:
        return None
    path = run_dir / f"checkpoint-{step}" / "evals"
    return path if path.is_dir() and contained(path, [run_dir]) else None


def _summary_paths(run_dir: Path) -> list[Path]:
    paths = sorted(run_dir.glob("*_SUMMARY.json"))
    for evaluation in _run_eval_dirs(run_dir):
        paths.extend(sorted(evaluation.glob("*_SUMMARY.json")))
    return [
        path
        for path in paths
        if contained(path, [run_dir])
        # These two exports duplicate the views in the combined WikiDYK summary.
        and not (
            path.name in {"wikidyk_TOOLKIT_SUMMARY.json", "wikidyk_NATIVE_SUMMARY.json"}
            and (path.parent / "wikidyk_SUMMARY.json").is_file()
        )
    ]


def _run_eval_dirs(run_dir: Path) -> list[Path]:
    """The run's direct evaluation directories and its recorded final checkpoint."""
    paths = [run_dir / "eval", run_dir / "evals"]
    checkpoint_eval = _checkpoint_eval_dir(run_dir)
    if checkpoint_eval is not None:
        paths.append(checkpoint_eval)
    unique = {}
    for path in paths:
        resolved = path.resolve()
        if path.is_dir() and resolved.is_relative_to(run_dir.resolve()):
            unique.setdefault(resolved, path)
    return list(unique.values())
