"""Published measured artifacts stay readable without inventing workbench jobs."""

import json

import pytest
import yaml

from scripts.export_workbench_demo import export
from webui.backend.results import CURATED_DEMOS, ResultStore


def test_published_result_is_indexed_and_requires_successful_evaluation(tmp_path):
    directory = tmp_path / CURATED_DEMOS[0]["path"]
    directory.mkdir(parents=True)
    (directory / "run_trace.json").write_text(json.dumps({"status": "running"}))
    store = ResultStore(tmp_path)
    assert store.demos() == []
    (directory / "run_trace.json").write_text(json.dumps({"status": "success"}))
    assert store.demos() == []
    (directory / "edit_SUMMARY.json").write_text(json.dumps({"reliability": 0.5}))
    config = {
        "model": {
            "model_args": {"pretrained_model_name_or_path": "Qwen/Qwen2.5-7B-Instruct"}
        },
        "trainer": {"handler": "AnyEditEditor"},
        "data": {"edit": {"CounterFact_edit": {}}},
    }
    (directory / "resolved_config.yaml").write_text(yaml.safe_dump(config))
    demo = store.demos()[0]
    assert demo["recipe_id"] == "builtin-counterfact-anyedit-qwen25-7b-workbench"
    assert demo["result"]["operation"] == "edit"
    result = store.get(demo["result"]["id"])
    assert result["id"] in {row["id"] for row in store.list()}
    assert result["metrics"][0]["value"] == 0.5
    assert not (tmp_path / "artifacts" / "webui" / "runs").exists()
    config["model"]["model_args"]["pretrained_model_name_or_path"] = (
        "openai-community/gpt2"
    )
    (directory / "resolved_config.yaml").write_text(yaml.safe_dump(config))
    assert store.demos() == []


def measured_source(tmp_path):
    source = tmp_path / "measured"
    source.mkdir()
    files = {
        "run_trace.json": {"status": "success"},
        "environment.json": {"python_executable": "/private/bin/python"},
        "input_manifest.json": {"datasets": []},
        "independent_results.json": {
            "edit_type": "independent",
            "requested_count": 4,
            "successful_cases": 4,
            "cases": [{"case_index": index} for index in range(4)],
        },
        "independent_SUMMARY.json": {
            "case_count": 4,
            "metrics": {"locality": {"mean": 0.75}},
        },
        "public_summary.json": {"reliability": 1.0, "portability": None},
        "model_configuration.json": {
            "config_json_sha256": "a" * 64,
            "original_config_json": {"rope_scaling": {"factor": 4.0, "type": "yarn"}},
        },
    }
    for index in range(4):
        files[f"independent_cases/{index:05d}/edit_SUMMARY.json"] = {
            "reliability": 1.0,
            "portability": None,
        }
        files[f"independent_cases/{index:05d}/edit_EVAL.json"] = {
            "prediction_text": " English",
            "score": 1.0,
        }
    for name, payload in files.items():
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload))
    model = {"pretrained_model_name_or_path": "/private/Qwen2.5-7B-Instruct"}
    config = {
        "model": {"model_args": model, "tokenizer_args": model},
        "trainer": {"handler": "AnyEditEditor"},
        "max_edits": 4,
    }
    (source / "resolved_config.yaml").write_text(yaml.safe_dump(config))
    (source / "command.txt").write_text("python src/surgery.py")
    return source


def test_public_snapshot_preserves_measurements_and_model_identity(tmp_path):
    source = measured_source(tmp_path)
    output = tmp_path / "published"
    manifest = export(source, output)
    assert json.loads((output / "public_summary.json").read_text()) == {
        "reliability": 1.0,
        "portability": None,
    }
    identity = json.loads((output / "model_configuration.json").read_text())
    assert identity["config_json_sha256"] == "a" * 64
    assert identity["original_config_json"]["rope_scaling"]["factor"] == 4.0
    assert (
        yaml.safe_load((output / "resolved_config.yaml").read_text())["model"][
            "model_args"
        ]["pretrained_model_name_or_path"]
        == "Qwen/Qwen2.5-7B-Instruct"
    )
    assert (
        manifest["command_kind"]
        == "recipe_example_requires_matching_model_configuration"
    )
    assert all(
        row["source_sha256"] and row["published_sha256"]
        for row in manifest["source_files"]
    )
    assert (
        json.loads((source / "environment.json").read_text())["python_executable"]
        == "/private/bin/python"
    )


def test_public_snapshot_rejects_secrets_before_writing(tmp_path):
    source = measured_source(tmp_path)
    (source / "environment.json").write_text(
        json.dumps({"note": "OPENAI_API_KEY=not-a-real-key"})
    )
    output = tmp_path / "published"
    with pytest.raises(ValueError, match="credential"):
        export(source, output)
    assert not output.exists()


def test_generation_exact_match_keeps_its_own_verified_denominator(tmp_path):
    source = measured_source(tmp_path)
    path = source / "public_summary.json"
    payload = {
        "generated_rewrite_exact_match": 0.25,
        "generated_rewrite_exact_match_probes": 4,
        "cases": [{"rewrite_generation_exact_match": score} for score in (1, 0, 0, 0)],
    }
    path.write_text(json.dumps(payload))
    store = ResultStore(tmp_path)
    metric = next(
        row
        for row in store.detail_for_path(source)["metrics"]
        if row["metric_name"] == "generated_rewrite_exact_match"
    )
    assert (
        metric["value"] == 0.25
        and metric["numerator"] == 1
        and metric["denominator"] == 4
    )
    assert metric["measurement_kind"] == "generation_exact_match"
    payload["generated_rewrite_exact_match"] = 1.0
    path.write_text(json.dumps(payload))
    assert not [
        row
        for row in store.detail_for_path(source)["metrics"]
        if row["metric_name"] == "generated_rewrite_exact_match"
    ]
