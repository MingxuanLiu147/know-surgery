"""Exercise the exported skill script and native summary semantics on CPU."""

import importlib.util
import inspect
import json
from pathlib import Path
import subprocess
import sys

from know_surgery.skill_export import WORKFLOW_SCRIPTS


ROOT = Path(__file__).resolve().parents[1]


def load_runtime():
    spec = importlib.util.spec_from_file_location(
        "public_skill_runtime", ROOT / "scripts" / "skill_runtime.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_export_script_and_cli_contracts():
    assert WORKFLOW_SCRIPTS == (
        "skill_runtime.py",
        "bounded_training.py",
        "injection_extension.py",
        "local_edit.py",
        "register_edit_dataset.py",
        "evaluate_unlearning_local.py",
    )
    assert (
        len(
            [
                d
                for d in (ROOT / ".claude/skills").iterdir()
                if (d / "SKILL.md").is_file()
            ]
        )
        == 19
    )
    runtime = load_runtime()
    exercises = {
        "run-operation": (["--plan", "p", "--operation", "edit"], 120),
        "smoke": (["--plan", "p"], 300),
    }
    for command, (options, timeout) in exercises.items():
        args = runtime.build_parser().parse_args(
            [command, *options, "--preflight", "--reviewed-config", "FT=abc"]
        )
        assert (args.preflight, args.execute, args.timeout, args.reviewed_config) == (
            True,
            False,
            timeout,
            ["FT=abc"],
        )
    assert list(inspect.signature(runtime.build_plan).parameters) == ["args"]


def test_skill_plan_and_native_summary_from_external_cwd(tmp_path):
    plan = tmp_path / "plan.json"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/skill_runtime.py"),
            "plan",
            "--intent",
            "Edit one GPT-2 fact",
            "--model-id",
            "gpt2",
            "--dataset-id",
            "CounterFact_edit",
            "--methods",
            "FT",
            "--output",
            str(plan),
        ],
        cwd=tmp_path,
        check=True,
    )
    result = json.loads(plan.read_text())
    assert result["operation"] == "edit" and result["requires_confirmation"]
    assert result["methods"] == ["FT"] and result["experiments"]["FT"]

    run = tmp_path / "run"
    run.mkdir()
    (run / "edit_SUMMARY.json").write_text(
        json.dumps({"phase": "post", "reliability": 0.75, "locality": None})
    )
    (run / "run_trace.json").write_text(
        json.dumps({"operation": "edit", "status": "success", "runtime_seconds": 2})
    )
    output = tmp_path / "aggregate.json"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/skill_runtime.py"),
            "aggregate",
            str(run),
            str(run),
            "--output",
            str(output),
        ],
        cwd=tmp_path,
        check=True,
    )
    (row,) = json.loads(output.read_text())["runs"]
    assert row["metrics"] == {
        "edit:run/post:reliability": 0.75,
        "edit:run/post:locality": None,
        "runtime_seconds": 2,
    }
    assert (
        row["metric_details"]["edit:run/post:reliability"]["source"]
        == "edit_SUMMARY.json"
    )
    assert row["update_evidence"] is False
    assert row["fairness"]["complete_benchmark"] is None
