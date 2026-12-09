import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def fixture(
    path, *, value=0.7, phase="post", denominator=2, protocol="v1", updated=True
):
    write(
        path / "run_trace.json",
        {
            "status": "success",
            "operation": "edit",
            "model_id": "m",
            "model_revision": "v1",
            "dataset_id": "d",
            "dataset_revision": "v1",
            "scope": {"cases": 2},
            "protocol": "v1",
            "evidence_level": "local_validation",
        },
    )
    write(
        path / "input_manifest.json",
        {
            "datasets": [{"sha256": "a" * 64, "normalized_samples": 2}],
            "complete_benchmark": False,
            "request_count": 2,
        },
    )
    write(path / "environment.json", {"gpu_name": "same"})
    write(path / "resolved_config.yaml", {"trainer": {"args": {"seed": 7}}})
    write(
        path / "edit_SUMMARY.json",
        {
            "phase": phase,
            "protocol_version": protocol,
            "scoring": "exact",
            "reliability": {"value": value, "denominator": denominator},
        },
    )
    if updated:
        write(
            path / "edit_results.json",
            {"success": True, "successful_cases": 2, "requested_count": 2},
        )
    (path / "command.txt").write_text("know-surgery operation=edit\n")


def invoke(tmp_path, command, *runs):
    out = tmp_path / (command + ".json")
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/skill_runtime.py"),
            command,
            *map(str, runs),
            "--output",
            str(out),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(out.read_text())


def test_compare_requires_finite_post_update_same_protocol_and_denominator(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    fixture(a)
    fixture(b, value=0.8)
    positive = invoke(tmp_path, "compare", a, b)
    assert positive["comparable"] is True
    assert len(positive["comparable_metrics"]) == 1
    for run in (a, b):
        summary = json.loads((run / "edit_SUMMARY.json").read_text())
        summary["total_edits"] = 2
        write(run / "edit_SUMMARY.json", summary)
    with_counts = invoke(tmp_path, "compare", a, b)
    assert with_counts["comparable"] is True
    assert (
        with_counts["metric_alignment"]["edit:run/post:total_edits"]["is_count"] is True
    )
    fixture(a)
    fixture(b)
    for kwargs in (
        {"value": None},
        {"phase": "pre"},
        {"phase": "run"},
        {"denominator": 1},
        {"denominator": None},
        {"protocol": None},
        {"updated": False},
    ):
        # Reset both state and evidence before each negative case.
        for file in b.iterdir():
            file.unlink()
        fixture(b, **kwargs)
        assert invoke(tmp_path, "compare", a, b)["comparable"] is False, kwargs
    fixture(a)
    fixture(b, updated=False)
    write(b / "trainer_state.json", {"global_step": 10})
    assert invoke(tmp_path, "compare", a, b)["comparable"] is False
    (b / "trainer_state.json").unlink()
    fixture(a, protocol=None)
    fixture(b, protocol=None)
    assert invoke(tmp_path, "compare", a, b)["comparable"] is False
    fixture(a)
    fixture(b)
    for run in (a, b):
        summary = json.loads((run / "edit_SUMMARY.json").read_text())
        summary["locality"] = {"value": None, "denominator": 2}
        write(run / "edit_SUMMARY.json", summary)
    mixed = invoke(tmp_path, "compare", a, b)
    assert mixed["comparable"] is False and mixed["partially_comparable"] is True
    assert mixed["comparable_metrics"] == ["edit:run/post:reliability"]
    fixture(a)
    fixture(b)
    write(
        a / "edit_EVAL.json",
        {"reliability": {"total_samples": 2, "per_example": [{}, {}]}},
    )
    write(
        b / "edit_EVAL.json", {"reliability": {"total_samples": 1, "per_example": [{}]}}
    )
    assert invoke(tmp_path, "compare", a, b)["comparable"] is False


def test_realistic_manifest_counts_and_command_are_preserved(tmp_path):
    a = tmp_path / "a"
    fixture(a)
    write(a / "edit_SUMMARY.json", {"reliability": 0.5})
    write(
        a / "edit_EVAL.json",
        {
            "reliability": {
                "total_samples": 2,
                "per_example": [{"score": 0}, {"score": 1}],
            }
        },
    )
    run = invoke(tmp_path, "aggregate", a)["runs"][0]
    assert run["fairness"]["data_hashes"] == ["a" * 64]
    assert run["command"] == "know-surgery operation=edit"
    detail = run["metric_details"]["edit:run:reliability"]
    assert detail["per_example_count"] == 2
    assert detail["denominator"] is None
    write(
        a / "edit_EVAL.json",
        {
            "reliability": {
                "total_samples": 3,
                "per_example": [{"score": 0}, {"score": 1}],
            }
        },
    )
    detail = invoke(tmp_path, "aggregate", a)["runs"][0]["metric_details"][
        "edit:run:reliability"
    ]
    assert "per_example_count" not in detail


def test_paired_evaluation_is_loaded_once(tmp_path, monkeypatch):
    import importlib.util

    run = tmp_path / "a"
    fixture(run)
    write(
        run / "edit_SUMMARY.json",
        {
            "reliability": 0.5,
            "generalization": 0.5,
            "locality": 0.5,
            "portability": None,
        },
    )
    write(
        run / "edit_EVAL.json",
        {
            "reliability": {"total_samples": 1, "per_example": [{}]},
            "generalization": {"total_rephrase_samples": 1, "per_example": [{}]},
            "locality": {"total_locality_samples": 1, "per_example": [{}]},
            "portability": {"total_portability_samples": 0, "per_example": []},
        },
    )
    spec = importlib.util.spec_from_file_location(
        "runtime_under_test", ROOT / "scripts/skill_runtime.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    original = module._read_json
    calls = []

    def read(path):
        if Path(path).name == "edit_EVAL.json":
            calls.append(path)
        return original(path)

    monkeypatch.setattr(module, "_read_json", read)
    result = module._summary_payload(run)
    assert len(calls) == 1
    assert result["metric_details"]["edit:run:locality"]["per_example_count"] == 1


def test_generation_and_mmlu_counts_follow_their_own_rows(tmp_path):
    run_dir = tmp_path / "run"
    fixture(run_dir)
    summary = {
        "bleu4": 0.5,
        "mmlu_pre_accuracy": 0.0,
        "mmlu_post_accuracy": 1.0,
        "mmlu_accuracy_delta": 1.0,
    }
    write(run_dir / "edit_SUMMARY.json", summary)
    section = {
        "per_example": [{"bleu4": 0.1}, {"bleu4": 0.9}],
        "total_samples": 2,
        "mmlu_per_example": [{"pre_correct": 0, "post_correct": 1}],
        "mmlu_total_samples": 1,
    }

    def counts():
        write(run_dir / "edit_EVAL.json", {"long_form": section})
        details = invoke(tmp_path, "aggregate", run_dir)["runs"][0]["metric_details"]
        assert all(detail["denominator"] is None for detail in details.values())
        return [details[f"edit:run:{key}"].get("per_example_count") for key in summary]

    assert counts() == [2, 1, 1, 1]
    section["mmlu_per_example"][0]["pre_correct"] = None
    write(
        run_dir / "edit_SUMMARY.json",
        {**summary, "mmlu_pre_accuracy": None, "mmlu_accuracy_delta": None},
    )
    assert counts() == [2, 0, 1, 0]
    section.update(mmlu_total_samples=0, mmlu_per_example=[])
    write(
        run_dir / "edit_SUMMARY.json",
        {key: value if key == "bleu4" else None for key, value in summary.items()},
    )
    assert counts() == [2, 0, 0, 0]
    del section["mmlu_per_example"]
    assert counts() == [2, None, None, None]
    section["total_samples"] = 1
    assert counts() == [None, None, None, None]
