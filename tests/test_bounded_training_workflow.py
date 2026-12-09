"""Regression checks for one-step receipts, role conflicts and pending sweep budgets."""

import importlib.util
import json
from types import SimpleNamespace
from pathlib import Path

import pytest

from know_surgery.unlearning_roles import inspect_local_roles, role_conflicts

ROOT = Path(__file__).resolve().parents[1]


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_update_requires_actual_rate_gradient_and_changed_weights():
    bounded = script("bounded_training")
    for lr, norm in [(0, 1), (1, 0), (1, float("nan"))]:
        with pytest.raises(ValueError, match="learning rate and gradient norm"):
            bounded.observed_update(
                {"log_history": [{"step": 1, "grad_norm": norm, "learning_rate": lr}]}
            )
    with pytest.raises(ValueError, match="No trainable parameter"):
        bounded.parameter_change({"param": "base"}, {"param": "base"})
    assert (
        bounded.parameter_change({"param": "base"}, {"param": "changed"})["changed"]
        == 1
    )


def test_duplicate_questions_have_linear_number_of_witnesses():
    rows = [{"question": "Which hall?", "answer": " blue"}] * 100
    clashes = role_conflicts(
        {
            "forget": rows,
            "retain": [*rows, {"question": " WHICH  HALL? ", "answer": "red"}],
        }
    )
    assert len(clashes) == 101
    assert clashes[-1]["kind"] == "contradictory_answers"


def test_actual_split_and_unreviewed_scope(tmp_path):
    qa = {"question": "How many?", "answer": "five"}

    def adapter(role, shards):
        return {
            f"Canonical_{role}": {
                "args": {
                    "question_key": "question",
                    "answer_key": "answer",
                    "hf_args": {
                        "path": "json",
                        "split": "test",
                        "data_files": {"test": shards},
                    },
                }
            }
        }

    for n in ("one", "two"):
        (tmp_path / f"{n}.jsonl").write_text(json.dumps(qa) + "\n")
    roles = {
        "forget": adapter("forget", ["one.jsonl", "two.jsonl"]),
        "retain": adapter("retain", "one.jsonl"),
    }
    report = inspect_local_roles(roles, tmp_path)
    assert len(report["sources"]["forget"]["files"]) == 2
    assert report["disjoint"] is False
    roles["retain"] = adapter("retain", "remote.parquet")
    assert inspect_local_roles(roles, tmp_path)["disjoint"] is None


def test_direct_sweep_composes_native_budgets_and_paths(tmp_path):
    runtime = script("skill_runtime")
    cases = tmp_path / "cases.jsonl"
    cases.write_text(
        json.dumps({"prompt": "Which room?", "target_new": "amber"}) + "\n"
    )
    output = tmp_path / "sweep.json"
    fake_model = tmp_path / "model"
    fake_model.mkdir()
    (fake_model / "config.json").write_text(
        json.dumps({"model_type": "gpt2", "n_layer": 12})
    )
    rc = runtime.main(
        [
            "sweep",
            "--operation",
            "edit",
            "--model-id",
            "gpt2",
            "--model-path",
            str(fake_model),
            "--dataset-id",
            "Canonical_edit",
            "--cases",
            str(cases),
            "--methods",
            "FT,GRACE",
            "--seeds",
            "1,5",
            "--num-cases",
            "1",
            "--update-steps",
            "3",
            "--output",
            str(output),
        ]
    )
    result = json.loads(output.read_text())
    assert rc == 0
    assert result["checks"]["models_executed"] == 0
    assert result["checks"]["verified"]
    assert len({p for r in result["runs"] for p in r["output_paths"]}) == 4
    assert all(
        r["update_budget"]["limit"] == 3 and Path(r["composed_config"]).is_file()
        for r in result["runs"]
    )


def test_bounded_plan_replaces_warmup_only_for_one_step_smoke(monkeypatch):
    runtime = script("skill_runtime")
    plan = {"operation": "inject", "methods": ["FT"]}
    original = [
        "run",
        "++trainer.args.max_steps=50",
        "trainer.args.warmup_steps=2",
        "trainer.args.warmup_ratio=0.03",
    ]
    monkeypatch.setattr(
        runtime, "_plan_command", lambda *args, **kwargs: list(original)
    )
    args = SimpleNamespace(execute=False, preflight=False)
    cmd = runtime._reviewed_plan_command(plan, "FT", args, smoke=True)
    assert (
        "++trainer.args.max_steps=1" in cmd and "++trainer.args.warmup_ratio=0.0" in cmd
    )
    assert (
        "++trainer.args.warmup_steps=0" in cmd
        and "trainer.args.warmup_steps=2" not in cmd
    )
    assert runtime._reviewed_plan_command(plan, "FT", args) == original
