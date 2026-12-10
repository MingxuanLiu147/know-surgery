"""Curated discovery must retain real provenance and reject ambiguous bases."""

from webui.backend.playground import CheckpointCatalog, artifact_identity
from webui.backend.tests.test_playground import LocalCatalog, full_model, write


def discovery(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    base = full_model(tmp_path / "cache" / "Qwen2.5-3B-Instruct")
    catalog = LocalCatalog(base)
    catalog.models = lambda: [
        {"id": "Qwen2.5-3B-Instruct", "modality": "text", "source": str(base)}
    ]
    return CheckpointCatalog(root, catalog)


def test_relocated_exact_basename_and_case_insensitive_directory(tmp_path):
    d = discovery(tmp_path)
    assert d._resolve_base("/old/location/qwen2.5-3b-instruct") == str(d.catalog.base)
    assert d._resolve_base("/old/location/Qwen2.5-3B") is None


def test_unique_hf_snapshot_alias_and_pinned_missing_revision(tmp_path):
    d = discovery(tmp_path)
    cache = d.catalog.base.parent
    snapshot = full_model(
        cache / "models--org--another-model" / "snapshots" / ("a" * 40)
    )
    assert d._resolve_base("/old/Another-Model") == str(snapshot)
    assert (
        d._resolve_base("/old/models--org--another-model/snapshots/" + "b" * 40) is None
    )


def test_ambiguous_organization_or_snapshot_is_not_guessed(tmp_path):
    d = discovery(tmp_path)
    cache = d.catalog.base.parent
    repo = cache / "models--org--ambiguous"
    full_model(repo / "snapshots" / ("a" * 40))
    full_model(repo / "snapshots" / ("b" * 40))
    assert d._resolve_base("/old/ambiguous") is None
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text("a" * 40)
    assert d._resolve_base("/old/ambiguous") == str(repo / "snapshots" / ("a" * 40))
    full_model(cache / "models--other-org--ambiguous" / "snapshots" / ("a" * 40))
    assert d._resolve_base("/old/ambiguous") is None


def test_incomplete_cache_and_escaping_symlink_are_not_bases(tmp_path):
    d = discovery(tmp_path)
    cache = d.catalog.base.parent
    outside = full_model(tmp_path / "outside")
    (cache / "unsafe").symlink_to(outside)
    incomplete = cache / "models--org--incomplete" / "snapshots" / ("a" * 40)
    write(incomplete / "tokenizer_config.json", {})
    assert d._resolve_base("/old/unsafe") is None
    assert d._resolve_base("/old/incomplete") is None


def add_run(d, operation, name, method="LoRATrainer"):
    run = full_model(d.root / "saves" / operation / name)
    write(
        run / "training_artifact.json",
        {"base_model_name_or_path": str(d.catalog.base), "method": method},
    )
    write(run / "input_manifest.json", {"datasets": [{"dataset": "WikiDYK_train"}]})
    write(
        run / "edit_requests_preview.json",
        [{"prompt": "Actual saved question?", "target_new": "saved target"}],
    )
    return run


def test_curated_layering_duplicate_and_bounded_featured_groups(tmp_path):
    d = discovery(tmp_path)
    add_run(d, "inject", "main_single")
    add_run(d, "inject", "main_sharded")
    add_run(d, "inject", "debug_intervention")
    add_run(d, "inject", "gpt2_run")
    add_run(d, "inject", "checkpoint-20")
    for n in range(8):
        add_run(d, "edit", f"method_{n}", f"Editor{n}")
    rows = {r["name"]: r for r in d.snapshot()["checkpoints"]}
    assert rows["main_single"]["tier"] == "featured"
    assert rows["main_sharded"]["tier"] == "auxiliary"
    for name in ("debug_intervention", "gpt2_run", "checkpoint-20"):
        assert rows[name]["tier"] == "auxiliary"
    assert (
        sum(r["tier"] == "featured" and r["operation"] == "edit" for r in rows.values())
        == 4
    )
    assert rows["main_single"]["dataset_label"] == "WikiDYK"
    assert all(not r["verified_diff"] for r in rows.values())


def test_verification_badge_is_invalidated_when_weights_change(tmp_path):
    d = discovery(tmp_path)
    run = add_run(d, "edit", "main", "IKEEditor")
    row = d.snapshot()["checkpoints"][0]
    write(
        d.root / ".local/playground/verified-comparisons.json",
        {
            "observations": {
                row["id"]: {
                    "clear_difference": True,
                    "identity": artifact_identity(row),
                    "before": "old answer",
                    "after": "new answer",
                    "summary": {
                        "en": "Observed answer changed.",
                        "zh": "观察到回答变化。",
                    },
                }
            }
        },
    )
    assert d.snapshot(refresh=True)["checkpoints"][0]["verified_diff"] is True
    (run / "model.safetensors").write_bytes(b"changed model")
    assert d.snapshot(refresh=True)["checkpoints"][0]["verified_diff"] is False


def test_eval_directory_probes_balance_categories_and_strip_decoded_chat(tmp_path):
    d = discovery(tmp_path)
    path = add_run(d, "unlearn", "NPO", "NPO")
    (path / "edit_requests_preview.json").unlink()
    write(
        path / "eval/TOFU_EVAL.json",
        {
            "forget_rouge": {
                "value_by_index": {
                    str(i): {
                        "input": f"system\n\nSystem textuser\n\nForget {i}?assistant\n\n",
                        "answer": "fact",
                    }
                    for i in range(20)
                }
            },
            "retain_rouge": {
                "value_by_index": {"0": {"input": "Retain?", "answer": "retained"}}
            },
        },
    )
    rows = d.snapshot()["checkpoints"][0]["sample_prompts"]
    assert any(r["category"] == "retain" for r in rows)
    assert rows[0]["prompt"] == "Forget 0?"
    assert len(rows) <= 6


def test_wikidyk_probes_follow_local_data_manifest_and_completion_recipe(tmp_path):
    d = discovery(tmp_path)
    path = add_run(d, "inject", "full_ft", "InjectTrainer")
    data = d.root / "data" / "facts.json"
    write(
        data,
        [
            {
                "eval": {
                    "reliability": {"prompt": "What changed?", "answer": ["new fact"]},
                    "locality": {"prompt": "What stayed?", "answer": "old fact"},
                }
            }
        ],
    )
    write(
        path / "input_manifest.json",
        {"datasets": [{"dataset": "WikiDYK_train", "files": [{"path": str(data)}]}]},
    )
    write(
        path / "resolved_config.yaml",
        {"model": {"template_args": {"apply_chat_template": False}}},
    )
    row = d.snapshot()["checkpoints"][0]
    assert row["default_prompt_mode"] == "completion"
    assert {
        "category": "locality",
        "prompt": "What stayed?\nAnswer:",
        "expected": "old fact",
    } in row["sample_prompts"]
    assert {
        "category": "target",
        "prompt": "What changed?\nAnswer:",
        "expected": "new fact",
    } in row["sample_prompts"]


def test_anonymous_snapshot_label_does_not_expose_commit_hash(tmp_path):
    d = discovery(tmp_path)
    assert d._base_label("/old/snapshots/" + "a" * 40, None, []) == "Saved base model"


def test_large_evaluation_stream_retains_saved_question_type(tmp_path):
    from webui.backend.playground import _large_prediction_samples

    d = discovery(tmp_path)
    path = d.root / "saves/inject/run/eval/large_EVAL.json"
    write(
        path,
        {
            "predictions": [
                {
                    "question_type": "locality",
                    "prompt": "Real question?",
                    "expected": ["Known answer"],
                }
            ],
            "padding": "x" * 8_100_000,
        },
    )
    rows = _large_prediction_samples(path, d.roots)
    assert rows == [
        {
            "question_type": "locality",
            "prompt": "Real question?",
            "expected": ["Known answer"],
        }
    ]


def test_registered_repository_never_falls_back_to_another_organization(tmp_path):
    d = discovery(tmp_path)
    full_model(
        d.catalog.base.parent / "models--other--same-name" / "snapshots" / ("a" * 40)
    )
    d.catalog.models = lambda: [
        {"id": "same-name", "source": "official/same-name", "modality": "text"}
    ]
    assert d._resolve_base("/old/same-name") is None
    assert d._resolve_base("official/same-name", registered=True) is None


def test_featured_caps_probe_priority_family_and_display_order(tmp_path):
    import os

    catalog = discovery(tmp_path)
    for operation, count in (("unlearn", 3), ("inject", 4), ("edit", 6)):
        for n in range(count):
            add_run(catalog, operation, f"method_{n}", f"Method{n}")
    old = add_run(catalog, "unlearn", "full/tofu", "GradDiff")
    (old / "edit_requests_preview.json").unlink()
    write(old / "input_manifest.json", {"datasets": [{"dataset": "TOFU"}]})
    selected = add_run(catalog, "unlearn", "tofu_forget05", "GradDiff")
    write(
        selected / "input_manifest.json", {"datasets": [{"dataset": "TOFU forget05"}]}
    )
    lora = add_run(catalog, "inject", "wikidyk_lora", "LoRA")
    write(
        lora / "edit_requests_preview.json",
        [
            {
                "prompt": f"Probe {n}",
                "target_new": "answer",
                "locality": [{"prompt": f"Control {n}", "expected": "retained"}],
            }
            for n in range(3)
        ],
    )
    # Newer, empty entries must not replace records that carry saved probes.
    empty = add_run(catalog, "inject", "full/empty", "Other")
    (empty / "edit_requests_preview.json").unlink()
    for path in [old, empty]:
        os.utime(path, (2_000_000_000, 2_000_000_000))
    rows = catalog.snapshot()["checkpoints"]
    featured = [row for row in rows if row["tier"] == "featured"]
    assert [row["operation"] for row in featured] == ["unlearning"] * 4 + [
        "inject"
    ] * 5 + ["edit"] * 4
    grad = [row for row in featured if row["method"] == "GradDiff"]
    assert [row["dataset_label"] for row in grad] == ["TOFU forget05"]
    assert any(
        row["method"] == "LoRA" and len(row["sample_prompts"]) == 6 for row in featured
    )
    assert any(
        row["method"] == "GradDiff"
        and row["tier"] == "available"
        and row["dataset_label"] == "TOFU"
        for row in rows
    )
    assert rows[: len(featured)] == featured

    # A verified change outranks even the same family's saved probes.
    record = next(row for row in rows if row["after_path"] == str(old))
    write(
        catalog.root / ".local/playground/verified-comparisons.json",
        {
            "observations": {
                record["id"]: {
                    "clear_difference": True,
                    "identity": artifact_identity(record),
                    "before": "old",
                    "after": "new",
                }
            }
        },
    )
    refreshed = catalog.snapshot(refresh=True)["checkpoints"]
    assert refreshed[0]["id"] == record["id"]
    assert refreshed[0]["verified_diff"] and refreshed[0]["tier"] == "featured"


def test_expired_listing_returns_full_snapshot_while_one_refresh_runs(
    tmp_path, monkeypatch
):
    import threading

    d = discovery(tmp_path)
    original = d.snapshot()
    d._at = -200
    entered, release = threading.Event(), threading.Event()
    calls = []

    def wait():
        calls.append(True)
        entered.set()
        release.wait(5)

    monkeypatch.setattr(d, "snapshot", wait)
    try:
        assert d.listing() is original and entered.wait(2)
        assert d.listing() is original and calls == [True]
    finally:
        release.set()
