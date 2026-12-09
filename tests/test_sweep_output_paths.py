"""Explicit destinations must remain distinct for every proposed sweep job."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace


def test_sweep_disambiguates_explicit_destinations(tmp_path, monkeypatch):
    source = Path(__file__).resolve().parents[1] / "scripts/skill_runtime.py"
    spec = importlib.util.spec_from_file_location("skill_runtime", source)
    runtime = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runtime)
    plan = tmp_path / "plan.json"
    plan.write_text(
        json.dumps(
            {
                "methods": ["First", "Second"],
                "overrides": {"trainer.args.output_dir": "results/custom run"},
            }
        )
    )

    def make_command(plan, method, *, preview):
        return [
            "run",
            f"task_name=job_{method}",
            'trainer.args.output_dir="results/custom run"',
        ]

    monkeypatch.setattr(runtime, "_plan_command", make_command)
    output = tmp_path / "sweep.json"
    runtime.cmd_sweep(
        SimpleNamespace(plan=str(plan), seeds="3,5,3", output=str(output))
    )
    entries = json.loads(output.read_text())["runs"]
    assert len(entries) == 4
    for entry in entries:
        method, seed = entry["method"], entry["seed"]
        assert entry["status"] == "pending"
        assert f'task_name="job_{method}_seed{seed}"' in entry["argv"]
        assert (
            f'trainer.args.output_dir="results/custom run_{method}_seed{seed}"'
            in entry["argv"]
        )
