"""Locate the saved metrics for a completed run."""

from __future__ import annotations

from pathlib import Path

from ..core.fs_safety import contained
from .io import read_json


def _summary_paths(run_dir: Path) -> list[Path]:
    """Read root summaries and only the checkpoint matching final Trainer state."""
    paths = sorted(run_dir.glob("*_SUMMARY.json"))
    state = run_dir / "trainer_state.json"
    if state.is_file():
        step = read_json(state).get("global_step")
        if type(step) is int and step >= 0:
            paths.extend(
                sorted(
                    (run_dir / f"checkpoint-{step}" / "evals").glob("*_SUMMARY.json")
                )
            )
    return list(dict.fromkeys(path for path in paths if contained(path, [run_dir])))
