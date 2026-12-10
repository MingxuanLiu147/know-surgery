"""Discovery, display identity and measured-result selection stay independent of ranking."""

import json
import os

import pytest
import yaml

from webui.backend import results


def write_run(
    root,
    relative,
    *,
    status="success",
    metrics=None,
    model="Qwen/Qwen2.5-3B-Instruct",
    modality=None,
):
    path = root / relative
    path.mkdir(parents=True)
    (path / "run_trace.json").write_text(json.dumps({"status": status}))
    if metrics is not None:
        (path / "edit_SUMMARY.json").write_text(json.dumps(metrics))
    config = {
        "model": {"model_args": {"pretrained_model_name_or_path": model}},
        "trainer": {"handler": "ROMEEditor"},
        "data": {"edit": {"CounterFact_edit": {}}},
    }
    if modality:
        config["modality"] = modality
    (path / "resolved_config.yaml").write_text(yaml.safe_dump(config))
    return path


def test_default_scan_excludes_internal_but_explicit_id_and_custom_root_work(
    tmp_path, monkeypatch
):
    public = write_run(tmp_path, "saves/edit/formal", metrics={"reliability": 0.75})
    hidden = [
        write_run(tmp_path, f"saves/{name}/record", metrics={"reliability": 0.9})
        for name in ("agent_skills", "validation", "smoke")
    ]
    assert results._candidate_dirs(tmp_path) == [public]
    # A deliberately supplied isolated root keeps historical harness compatibility.
    assert len(results.ResultStore(tmp_path).list()) == 4
    monkeypatch.setattr(results, "ROOT", tmp_path)
    store = results.ResultStore()
    assert [row["path"] for row in store.list()] == ["saves/edit/formal"]
    for path in hidden:
        result_id = results._result_id(path.relative_to(tmp_path).as_posix())
        assert store.get(result_id)["id"] == result_id
        assert store.path(result_id) == path


@pytest.mark.parametrize(
    "source,expected",
    [
        (
            "/example-cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/"
            + "a" * 40,
            "Qwen2.5-7B-Instruct",
        ),
        ("/old/Qwen2.5-1.5B/snapshots/" + "b" * 40, "Qwen2.5-1.5B"),
        ("/old/tofu_Llama-3.2-1B-Instruct_full", "tofu_Llama-3.2-1B-Instruct_full"),
        ("openai-community/gpt2", "gpt2"),
        ("a" * 40, "Unknown model"),
    ],
)
def test_display_never_uses_snapshot_hash(source, expected):
    assert results._model_display(source) == expected


def test_curated_before_limit_and_excludes_empty_failure_nonfinite_and_noise(tmp_path):
    good = write_run(tmp_path, "saves/edit/formal", metrics={"reliability": 0.75})
    os.utime(good, (1, 1))
    cases = [
        ("debug_final", "success", {"reliability": 0.99}),
        ("history/step_000050", "success", {"reliability": 1.0}),
        ("failed", "failed", {"reliability": 1.0}),
        ("configured", "configured", {"reliability": 1.0}),
        ("empty", "success", {"runtime_seconds": 12}),
        ("nonfinite", "success", {"reliability": float("nan")}),
        ("bool", "success", {"reliability": True}),
    ]
    for name, status, metrics in cases:
        write_run(tmp_path, f"saves/edit/{name}", status=status, metrics=metrics)
    store = results.ResultStore(tmp_path)
    assert store.list(limit=1)[0]["path"] == "saves/edit/formal"
    assert [r["path"] for r in store.list() if r["quality_tier"] == "curated"] == [
        "saves/edit/formal"
    ]
    first = store.list()[0]
    assert first["model_display"] == "Qwen2.5-3B-Instruct"
    assert first["modality"] == "text"


def test_explicit_modality_and_recognizable_multimodal_families(tmp_path):
    text = write_run(tmp_path, "saves/edit/text", model="Qwen/Qwen2.5-7B-Instruct")
    image = write_run(tmp_path, "saves/edit/image", model="Qwen/Qwen2.5-VL-3B-Instruct")
    configured = write_run(
        tmp_path, "saves/inject/image", model="custom", modality="multimodal"
    )
    store = results.ResultStore(tmp_path)
    assert store.detail_for_path(text)["modality"] == "text"
    assert store.detail_for_path(image)["modality"] == "multimodal"
    assert store.detail_for_path(configured)["modality"] == "multimodal"


def test_direct_evaluation_belongs_to_run_and_old_child_id_still_resolves(tmp_path):
    path = write_run(tmp_path, "saves/unlearn/formal")
    evaluation = path / "evals"
    evaluation.mkdir()
    (evaluation / "TOFU_SUMMARY.json").write_text(
        json.dumps({"forget_Q_A_ROUGE": 0.2, "model_utility": 0.7})
    )
    (evaluation / "TOFU_EVAL.json").write_text(
        json.dumps(
            {
                "forget_Q_A_ROUGE": {
                    "value_by_index": {
                        "0": {
                            "prompt": "question",
                            "generation": "answer",
                            "score": 0.2,
                        }
                    }
                }
            }
        )
    )
    store = results.ResultStore(tmp_path)
    rows = store.list()
    assert len(rows) == 1
    assert rows[0]["quality_tier"] == "curated"
    assert rows[0]["metadata"]["model"] == "Qwen/Qwen2.5-3B-Instruct"
    metric = next(
        m for m in rows[0]["metrics"] if m["metric_name"] == "forget_Q_A_ROUGE"
    )
    assert (
        metric["direction"] == "lower" and metric["source"] == "evals/TOFU_SUMMARY.json"
    )
    assert store.cases(rows[0]["id"])["cases"][0]["after"] == "answer"
    legacy_id = results._result_id("saves/unlearn/formal/evals")
    assert store.get(legacy_id)["path"].endswith("/evals")


def test_wikidyk_real_nested_scores_keep_views_units_and_missing_values(tmp_path):
    paths = [
        write_run(tmp_path, f"saves/inject/{name}") for name in ("lora", "full_ft")
    ]
    for path in paths:
        evaluation = path / "eval"
        evaluation.mkdir()
        payload = {
            "protocol_version": "wikidyk-dual-v1",
            "toolkit": {
                "acquisition": 0.5,
                "generalization": 0.4,
                "retention": 1.25,
                "locality_after": 0.5,
                "locality_before": 0.4,
                "counts": {"acquisition": 10, "generalization": 10, "retention": 20},
            },
            "native": {
                "reliability": {"match": 0.3, "f1": 0.25, "count": 10},
                "locality": {"match": None, "f1": None, "count": 0},
            },
        }
        (evaluation / "wikidyk_SUMMARY.json").write_text(json.dumps(payload))
        (evaluation / "wikidyk_TOOLKIT_SUMMARY.json").write_text(json.dumps(payload))
    store = results.ResultStore(tmp_path)
    rows = store.list()
    assert len(rows) == 2 and all(r["quality_tier"] == "curated" for r in rows)
    metrics = {m["metric_name"]: m for m in rows[0]["metrics"]}
    assert len(metrics) == len(rows[0]["metrics"])
    assert metrics["toolkit.retention"]["unit"] == "multiplier"
    assert metrics["toolkit.retention"]["value"] == 1.25
    assert metrics["toolkit.retention"]["denominator"] == 0.4
    assert metrics["native.locality.match"]["value"] is None
    assert metrics["native.reliability.match"]["value"] == 0.3
    assert metrics["toolkit.acquisition"]["value"] == 0.5
    comparison = store.compare([r["id"] for r in rows])
    assert not comparison[
        "comparable"
    ]  # Curated is not a substitute for missing fairness evidence.
    assert not comparison["fairness"]["model_revision"]["known"]


def test_warning_codes_align_with_retained_english_explanations(tmp_path):
    paths = [
        write_run(tmp_path, f"saves/edit/{name}", metrics={"reliability": 0.5})
        for name in ("a", "b")
    ]
    store = results.ResultStore(tmp_path)
    compared = store.compare([store.detail_for_path(path)["id"] for path in paths])
    assert compared["warning_codes"] == [
        "comparison_settings_incomplete_or_different",
        "metric_protocol_or_scoring_mismatch",
    ]
    assert len(compared["warnings"]) == len(compared["warning_codes"])


def test_browser_list_shares_scans_and_explicit_refresh_reads_again(
    tmp_path, monkeypatch
):
    from webui.backend.results import ResultStore

    store = ResultStore(tmp_path)
    calls = []

    def scan(*, limit):
        calls.append(limit)
        return [{"id": "first"}, {"id": "second"}]

    monkeypatch.setattr(store, "list", scan)
    assert len(store.list_cached(1)) == 1
    assert len(store.list_cached(2)) == 2
    assert calls == [500]
    assert len(store.list_cached(1, refresh=True)) == 1
    assert calls == [500, 500]
