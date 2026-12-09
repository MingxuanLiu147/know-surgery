"""Offline auxiliary resource changes must invalidate a prior user review."""

import json

from omegaconf import OmegaConf
import pytest

from know_surgery.preflight import inspect_configuration, prepare_config


@pytest.fixture
def resource_config(tmp_path):
    model = tmp_path / "base"
    model.mkdir()
    (model / "config.json").write_text('{"model_type":"qwen2","num_hidden_layers":28}')
    return OmegaConf.create(
        {
            "operation": "edit",
            "model": {"model_args": {"pretrained_model_name_or_path": str(model)}},
            "trainer": {
                "handler": "MEMITEditor",
                "method_args": {"layers": [4], "mom2_adjustment": True},
                "args": {"do_eval": True},
            },
            "edit_reference_device": "cpu",
        }
    )


def test_local_auxiliary_weights_and_nested_pooling_change_review(
    resource_config, tmp_path
):
    auxiliary = tmp_path / "encoder"
    (auxiliary / "1_Pooling").mkdir(parents=True)
    (auxiliary / "config.json").write_text("{}")
    weights = auxiliary / "model.safetensors"
    weights.write_bytes(b"old weights")
    pooling = auxiliary / "1_Pooling/config.json"
    pooling.write_text(json.dumps({"pooling_mode_mean_tokens": True}))
    resource_config.trainer.method_args.sentence_model_name = str(auxiliary)
    resource_config.trainer.method_args.retrieval_backend = "sentence_transformer"
    report = inspect_configuration(resource_config)
    assert report["valid"]
    assert str(pooling) in report["inputs"]
    weights.write_bytes(b"new weights")
    after_weights = inspect_configuration(resource_config)
    assert after_weights["review_hash"] != report["review_hash"]
    pooling.write_text(json.dumps({"pooling_mode_mean_tokens": False}))
    assert (
        inspect_configuration(resource_config)["review_hash"]
        != after_weights["review_hash"]
    )


def test_missing_explicit_auxiliary_model_fails_without_remote_fallback(
    resource_config, tmp_path
):
    resource_config.trainer.method_args.sentence_model_name = str(tmp_path / "missing")
    report = inspect_configuration(resource_config)
    assert not report["valid"]
    assert "auxiliary_model_missing" in {item["code"] for item in report["errors"]}


def test_auxiliary_model_root_is_resolved(resource_config, tmp_path, monkeypatch):
    local = tmp_path / "encoder"
    local.mkdir()
    (local / "config.json").write_text("{}")
    monkeypatch.setenv("KNOW_SURGERY_MODEL_ROOTS", str(tmp_path))
    resource_config.trainer.method_args.sentence_model_name = "organization/encoder"
    prepare_config(resource_config)
    assert resource_config.trainer.method_args.sentence_model_name == str(local)


def test_missing_explicit_model_path_never_matches_another_root(
    resource_config, tmp_path, monkeypatch
):
    local = tmp_path / "encoder"
    local.mkdir()
    (local / "config.json").write_text("{}")
    monkeypatch.setenv("KNOW_SURGERY_MODEL_ROOTS", str(tmp_path))
    missing = tmp_path / "missing" / "encoder"
    resource_config.trainer.method_args.sentence_model_name = str(missing)
    prepare_config(resource_config)
    assert resource_config.trainer.method_args.sentence_model_name == str(missing)
    assert not inspect_configuration(resource_config)["valid"]


def test_statistics_file_and_save_to_disk_shards_are_reviewed(
    resource_config, tmp_path
):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    shard = corpus / "data-00000-of-00001.arrow"
    shard.write_bytes(b"first corpus version")
    resource_config.trainer.method_args.mom2_data_path = str(corpus)
    first = inspect_configuration(resource_config)
    assert first["valid"]
    assert str(shard) in first["inputs"]
    assert "statistics_corpus_unbound" not in {
        item["code"] for item in first["warnings"]
    }
    shard.write_bytes(b"changed corpus version")
    assert inspect_configuration(resource_config)["review_hash"] != first["review_hash"]


def test_missing_statistics_path_blocks_run(resource_config, tmp_path):
    resource_config.trainer.method_args.mom2_data_path = str(tmp_path / "missing.arrow")
    report = inspect_configuration(resource_config)
    assert not report["valid"]
    assert any(
        item["key"] == "trainer.method_args.mom2_data_path" for item in report["errors"]
    )


def test_reference_device_is_visible_and_changes_review(resource_config):
    report = inspect_configuration(resource_config)
    assert any(
        p["key"] == "edit_reference_device" and p["value"] == "cpu"
        for p in report["parameters"]
    )
    resource_config.edit_reference_device = "cuda:1"
    assert (
        inspect_configuration(resource_config)["review_hash"] != report["review_hash"]
    )


def test_serac_metadata_cannot_override_reviewed_parameters(resource_config, tmp_path):
    archive = tmp_path / "serac.pt"
    archive.write_bytes(b"archive loader independently validates real weights")
    settings = {
        "scope_threshold": 0.5,
        "distance_heads": 1,
        "distance_scale": 1.0,
        "max_length": 512,
        "soft_weighting": False,
    }
    resource_config.trainer.handler = "SERACEditor"
    resource_config.trainer.method_args = {**settings, "archive": str(archive)}
    receipt = archive.with_name("serac.pt.metadata.json")
    saved = {
        "state_version": 3,
        "variant": "supervised_biencoder_causal_v1",
        "training_metadata": {"status": "trained", "optimizer_steps": 4},
        "config": settings.copy(),
    }
    receipt.write_text(json.dumps(saved))
    report = inspect_configuration(resource_config)
    assert report["valid"]
    assert str(receipt) in report["inputs"]
    saved["config"]["scope_threshold"] = 0.9
    receipt.write_text(json.dumps(saved))
    changed = inspect_configuration(resource_config)
    assert not changed["valid"]
    assert any(
        i["code"] == "serac_archive_parameter_mismatch" for i in changed["errors"]
    )
    assert changed["review_hash"] != report["review_hash"]


def test_self_contained_serac_archive_does_not_require_old_model_paths(
    resource_config, tmp_path
):
    archive = tmp_path / "portable-serac.pt"
    archive.write_bytes(b"actual archive contents are checked by the runtime loader")
    resource_config.trainer.handler = "SERACEditor"
    resource_config.trainer.method_args = {
        "archive": str(archive),
        "scope_model_name_or_path": str(tmp_path / "old-host/scope"),
        "counterfactual_model_name_or_path": str(tmp_path / "old-host/counterfactual"),
    }
    report = inspect_configuration(resource_config)
    assert report["valid"]
    assert not report["auxiliary_models"]
    parameters = {p["key"]: p for p in report["parameters"]}
    assert parameters["trainer.method_args.scope_model_name_or_path"]["active"] is False
    assert (
        parameters["trainer.method_args.counterfactual_model_name_or_path"]["active"]
        is False
    )


@pytest.mark.parametrize("training_metadata", [None, [], "trained"])
def test_malformed_serac_receipt_returns_review_error(
    resource_config, tmp_path, training_metadata
):
    archive = tmp_path / "serac.pt"
    archive.write_bytes(b"archive weights are validated at load time")
    settings = {
        "scope_threshold": 0.5,
        "distance_heads": 1,
        "distance_scale": 1.0,
        "max_length": 512,
        "soft_weighting": False,
    }
    resource_config.trainer.handler = "SERACEditor"
    resource_config.trainer.method_args = {**settings, "archive": str(archive)}
    archive.with_name("serac.pt.metadata.json").write_text(
        json.dumps({"config": settings, "training_metadata": training_metadata})
    )
    report = inspect_configuration(resource_config)
    assert not report["valid"]
    assert any(
        item["code"] == "serac_archive_metadata_invalid" for item in report["errors"]
    )
