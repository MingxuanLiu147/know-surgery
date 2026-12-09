#!/usr/bin/env python3
"""Deterministic thin runtime shared by the repository Agent Skills."""
# ruff: noqa: E402 -- Allow direct execution from an unpacked checkout.

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from know_surgery.core.hydra_args import encode_hydra_override as _encode_hydra_override  # noqa: F401
from know_surgery.core.operations import PUBLIC_OPERATIONS
from know_surgery.workflows import (
    analysis,
    cases,
    cli,
    command,
    compare,
    hooks,
    inspection,
    intent,
    io,
    plan,
    release,
    report,
    smoke,
    summaries,
    sweep,
    validation,
)

OPERATIONS = set(PUBLIC_OPERATIONS)
KNOWN_METHODS = intent.KNOWN_METHODS
LONG_TEXT_MARKERS = intent.LONG_TEXT_MARKERS
EVIDENCE_LEVELS = io.EVIDENCE_LEVELS

# Scope the legacy hooks to each independently loaded copy of this CLI.
for _workflow in (
    io._utc,
    io._path,
    io._write_json,
    io._read_json,
    io._run,
    intent._operation_from_intent,
    intent._model_from_intent,
    intent._is_long_text,
    intent._dataset_from_intent,
    intent._methods_from_intent,
    intent._num_cases,
    intent._experiments,
    intent._task_name,
    plan.build_plan,
    plan.cmd_plan,
    inspection.cmd_environment,
    inspection._yaml_count,
    inspection.cmd_inspect,
    cases._records,
    cases._first,
    cases.cmd_normalize,
    cases.cmd_build_cases,
    cases._bind_plan_cases,
    command._plan_command,
    command._reviewed_plan_command,
    command.cmd_run_operation,
    smoke._run_artifact_candidates,
    smoke._has_smoke_evidence,
    smoke._evaluate_unlearning_smoke,
    smoke.cmd_smoke,
    analysis._run_inputs,
    analysis._edit_metric_observations,
    analysis._summary_payload,
    analysis.cmd_aggregate,
    summaries._summary_paths,
    compare.cmd_compare,
    report.cmd_report,
    report.cmd_reproduce,
    validation.cmd_validate_config,
    validation.cmd_validate_mm,
    sweep._sweep_budget,
    sweep._sweep_plan,
    sweep._seeded_commands,
    sweep.cmd_sweep,
    release.cmd_debug_ui,
    release._release_materials,
    release.cmd_release,
):
    globals()[_workflow.__name__] = hooks.bind_facade(_workflow, globals())


def build_parser():
    return cli.build_parser(lambda func: globals()[func.__name__])


def main(argv: list[str] | None = None) -> int:
    return cli.main(argv, parser=build_parser())


if __name__ == "__main__":
    raise SystemExit(main())
