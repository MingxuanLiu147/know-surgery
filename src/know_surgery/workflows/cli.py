"""Argument parser for the repository Agent Skills."""

import argparse
import os
import sys

from ..core.operations import MODALITIES, PUBLIC_OPERATIONS
from .analysis import cmd_aggregate
from .cases import cmd_build_cases, cmd_normalize
from .command import cmd_run_operation
from .compare import cmd_compare
from .inspection import cmd_environment, cmd_inspect
from .plan import cmd_plan
from .release import cmd_debug_ui, cmd_release
from .report import cmd_report, cmd_reproduce
from .smoke import cmd_smoke
from .sweep import cmd_sweep
from .validation import cmd_validate_config, cmd_validate_mm


def build_parser(bind=lambda func: func) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Deterministic thin runtime shared by the repository Agent Skills."
    )
    subs = parser.add_subparsers(dest="command", required=True)

    env = subs.add_parser("environment")
    env.add_argument("--output", default="artifacts/setup-env/environment_report.json")
    env.add_argument(
        "--model-cache",
        action="append",
        default=[],
        help="Local model/cache path to inspect; repeat as needed.",
    )
    env.set_defaults(func=bind(cmd_environment))

    inspect = subs.add_parser("inspect")
    inspect.add_argument(
        "--output", default="artifacts/inspect-repo/repo_inventory.json"
    )
    inspect.set_defaults(func=bind(cmd_inspect))

    plan = subs.add_parser("plan")
    plan.add_argument("--intent", required=True)
    plan.add_argument("--operation", choices=sorted(PUBLIC_OPERATIONS))
    plan.add_argument("--modality", choices=MODALITIES)
    plan.add_argument("--model-id")
    plan.add_argument("--dataset-id")
    plan.add_argument("--methods")
    plan.add_argument("--num-cases", type=int)
    plan.add_argument(
        "--cases",
        help="Validated custom cases; bind explicit adapters and source hashes.",
    )
    plan.add_argument("--output", default="artifacts/plan-surgery/surgery_plan.json")
    plan.set_defaults(func=bind(cmd_plan))

    normalize = subs.add_parser("normalize")
    normalize.add_argument("--input", required=True)
    normalize.add_argument(
        "--operation", required=True, choices=sorted(PUBLIC_OPERATIONS)
    )
    normalize.add_argument("--knowledge-type", default=None)
    normalize.add_argument("--role", choices=("forget", "retain", "train", "edit"))
    normalize.add_argument(
        "--output", default="artifacts/normalize-knowledge/normalized.jsonl"
    )
    normalize.set_defaults(func=bind(cmd_normalize))

    cases = subs.add_parser("build-cases")
    cases.add_argument("--input", required=True)
    cases.add_argument("--operation", required=True, choices=sorted(PUBLIC_OPERATIONS))
    cases.add_argument("--output", default="artifacts/build-cases/cases.jsonl")
    cases.set_defaults(func=bind(cmd_build_cases))

    validate = subs.add_parser("validate-config")
    validate.add_argument("--path", required=True)
    validate.add_argument("--kind", required=True, choices=["model", "dataset"])
    validate.add_argument("--output", default="artifacts/config_validation.json")
    validate.set_defaults(func=bind(cmd_validate_config))

    mm = subs.add_parser("validate-mm")
    mm.add_argument("--input", required=True)
    mm.add_argument("--output", default="artifacts/add-multimodal-case/validation.json")
    mm.set_defaults(func=bind(cmd_validate_mm))

    run = subs.add_parser("run-operation")
    run.add_argument("--plan", required=True)
    run.add_argument("--operation", required=True, choices=sorted(PUBLIC_OPERATIONS))
    run.add_argument("--method")
    run.add_argument("--execute", action="store_true")
    run.add_argument("--preflight", action="store_true")
    run.add_argument("--reviewed-config", action="append", metavar="METHOD=HASH")
    run.add_argument("--cuda")
    run.add_argument("--timeout", type=int, default=120)
    run.add_argument("--output", default="artifacts/run/trace.json")
    run.set_defaults(func=bind(cmd_run_operation))

    smoke = subs.add_parser("smoke")
    smoke.add_argument("--plan", required=True)
    smoke.add_argument("--method")
    smoke.add_argument("--execute", action="store_true")
    smoke.add_argument("--preflight", action="store_true")
    smoke.add_argument("--reviewed-config", action="append", metavar="METHOD=HASH")
    smoke.add_argument("--cuda")
    smoke.add_argument("--timeout", type=int, default=300)
    smoke.add_argument("--output", default="artifacts/smoke-test/trace.json")
    smoke.set_defaults(func=bind(cmd_smoke))

    sweep = subs.add_parser("sweep")
    sweep.add_argument("--plan")
    sweep.add_argument("--operation", choices=sorted(PUBLIC_OPERATIONS))
    sweep.add_argument("--methods", help="Comma-separated registered methods")
    sweep.add_argument("--model-id")
    sweep.add_argument("--model-path", help="Local model and tokenizer snapshot")
    sweep.add_argument("--dataset-id")
    sweep.add_argument("--num-cases", type=int)
    sweep.add_argument("--cases", help="Local JSON or JSONL custom cases")
    sweep.add_argument(
        "--update-steps",
        type=int,
        help="Iteration cap per edited case or optimizer steps per training run",
    )
    sweep.add_argument("--seeds", default="42")
    sweep.add_argument("--output", default="artifacts/batch-sweep/sweep_manifest.json")
    sweep.set_defaults(func=bind(cmd_sweep))

    aggregate = subs.add_parser("aggregate")
    aggregate.add_argument("run_dirs", nargs="+")
    aggregate.add_argument(
        "--output", default="artifacts/aggregate-results/aggregate.json"
    )
    aggregate.set_defaults(func=bind(cmd_aggregate))

    compare = subs.add_parser("compare")
    compare.add_argument("run_dirs", nargs="+")
    compare.add_argument(
        "--output", default="artifacts/compare-methods/comparison.json"
    )
    compare.set_defaults(func=bind(cmd_compare))

    report = subs.add_parser("report")
    report.add_argument("--input", required=True)
    report.add_argument(
        "--markdown-output", default="artifacts/generate-report/report.md"
    )
    report.add_argument(
        "--json-output", default="artifacts/generate-report/report.json"
    )
    report.set_defaults(func=bind(cmd_report))

    reproduce = subs.add_parser("reproduce")
    reproduce.add_argument("--run-dir", required=True)
    reproduce.add_argument(
        "--output", default="artifacts/reproduce-run/reproduction.json"
    )
    reproduce.set_defaults(func=bind(cmd_reproduce))

    debug = subs.add_parser("debug-ui")
    api_url = os.getenv("KNOW_SURGERY_API_URL")
    debug.add_argument(
        "--url",
        default=api_url,
        required=not api_url,
        help="Workbench backend URL (default: KNOW_SURGERY_API_URL).",
    )
    debug.add_argument("--timeout", type=int, default=10)
    debug.add_argument("--output", default="artifacts/debug-ui/health.json")
    debug.set_defaults(func=bind(cmd_debug_ui))

    release = subs.add_parser("release")
    release.add_argument(
        "--output", default="artifacts/release-checklist/checklist.json"
    )
    release.add_argument("--paper", help="Local manuscript PDF or TeX file")
    release.add_argument("--video", help="Local demonstration video file")
    release.add_argument(
        "--run-dir", help="Local run directory containing reproduction records"
    )
    release.set_defaults(func=bind(cmd_release))
    return parser


def main(argv: list[str] | None = None, *, parser=None) -> int:
    args = (parser or build_parser()).parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
