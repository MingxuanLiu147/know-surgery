"""The v1 release review protocol is stable across configuration refactors."""

import hashlib
import json
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from know_surgery.edit_data import file_sha256
from know_surgery.preflight import (
    PreflightError,
    inspect_configuration,
    prepare_config,
    require_review,
)


@pytest.mark.parametrize(
    ("config", "review_hash", "wire_hash", "valid"),
    [
        (
            {
                "operation": "edit",
                "trainer": {
                    "handler": "ROMEEditor",
                    "method_args": {"layers": [0, 1, 1], "mom2_adjustment": False},
                    "args": {"seed": 42},
                },
                "invocation_command": "know-surgery trainer.method_args.layers=[0,1,1]",
            },
            "96f3069620a5b32520777b3cce81e662c16209c1584171eb2b42ee18196b253e",
            "7d29fcf45769db03fdbe83161a8a5da03925e543826fca5494cb30b7948d05ea",
            False,
        ),
        (
            {
                "operation": "inject",
                "trainer": {
                    "handler": "LoRATrainer",
                    "method_args": {"r": 8},
                    "args": {"learning_rate": 0.0001, "seed": 42},
                },
            },
            "6f10232855fb6e96ce656b03abdb1997508bd711a7abdd409309111502540d0e",
            "786ae97c3913f08a076c794676d931cd602b150db4b5de692441b9edb06da0ef",
            True,
        ),
        (
            {
                "operation": "unlearning",
                "trainer": {"handler": "NPO", "method_args": {"beta": 0.2}},
            },
            "c5f343848cf8b0947fb4cad2249c84745d9f2e8fb9e37e3b4168e379304f0674",
            "cfd605ab6605eb390f78cf5f8abf044ccd1d5532a0c34d9f77b25e957b8b2e41",
            True,
        ),
    ],
)
def test_review_wire_matches_v02(config, review_hash, wire_hash, valid, tmp_path):
    # Baseline 7846df3, using inputs without volatile local file metadata.
    # The second digest covers every report field, issue translation and list order.
    report = inspect_configuration(config, root=tmp_path)
    assert report["valid"] is valid
    assert report["review_hash"] == review_hash
    wire = json.dumps(report, ensure_ascii=False, separators=(",", ":")).encode()
    assert hashlib.sha256(wire).hexdigest() == wire_hash
    if valid:
        require_review(report, review_hash)
    else:
        with pytest.raises(PreflightError, match="Preflight failed"):
            require_review(report, review_hash)


@pytest.fixture
def config(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text('{"model_type":"qwen2","num_hidden_layers":36}')
    data = tmp_path / "cases.json"
    data.write_text(
        json.dumps([{"prompt": "Where is A?", "subject": "A", "target_new": "B"}])
    )
    return OmegaConf.create(
        {
            "operation": "edit",
            "mode": "edit",
            "task_name": "review",
            "paths": {
                "work_dir": str(tmp_path),
                "output_dir": str(tmp_path / "output"),
            },
            "model": {
                "model_args": {
                    "pretrained_model_name_or_path": str(model),
                    "torch_dtype": "bfloat16",
                }
            },
            "trainer": {
                "handler": "MEMITEditor",
                "method_args": {
                    "layers": [4, 5, 6, 7, 8],
                    "v_loss_layer": 35,
                    "v_loss_mode": "final_logits",
                    "rewrite_module_tmp": "model.layers.{}.mlp.down_proj",
                    "mom2_adjustment": True,
                },
                "args": {"seed": 42},
            },
            "data": {
                "edit": {
                    "ZSRE_edit": {
                        "handler": "ZSREDataset",
                        "args": {
                            "data_path": str(data),
                            "split": "test",
                            "expected_num_samples": 1,
                            "expected_sha256": file_sha256(data),
                        },
                    }
                }
            },
        }
    )


def test_review_is_required_and_explicit(config):
    report = inspect_configuration(config)
    assert report["valid"]
    assert report["model"]["num_hidden_layers"] == 36
    with pytest.raises(PreflightError, match="--preflight"):
        require_review(report, None)
    require_review(report, report["review_hash"])
    assert (
        next(p for p in report["parameters"] if p["key"].endswith("v_loss_layer"))[
            "active"
        ]
        is False
    )


def test_checkpoint_metadata_and_data_changes_invalidate_review(config):
    old = inspect_configuration(config)["review_hash"]
    metadata = (
        Path(config.model.model_args.pretrained_model_name_or_path) / "config.json"
    )
    metadata.write_text('{"model_type":"qwen2","num_hidden_layers":28}')
    report = inspect_configuration(config)
    assert report["review_hash"] != old  # still valid indices, but a different model
    data = Path(config.data.edit.ZSRE_edit.args.data_path)
    data.write_text(data.read_text().replace('"B"', '"C"'))
    report = inspect_configuration(config)
    assert not report["valid"]
    assert any(i["code"] == "dataset_contract" for i in report["errors"])


def test_task_output_names_do_not_change_review(config):
    old = inspect_configuration(config)["review_hash"]
    config.task_name = "another_name"
    config.paths.output_dir = "saves/new"
    config.invocation_command = "python src/surgery.py --preflight"
    assert inspect_configuration(config)["review_hash"] == old


def test_separate_tokenizer_file_changes_invalidate_review(config, tmp_path):
    tokenizer = tmp_path / "tokenizer"
    tokenizer.mkdir()
    vocabulary = tokenizer / "vocab.json"
    vocabulary.write_text('{"A":0}')
    config.model.tokenizer_args = {"pretrained_model_name_or_path": str(tokenizer)}
    old = inspect_configuration(config)["review_hash"]
    vocabulary.write_text('{"B":0}')
    with pytest.raises(PreflightError):
        require_review(inspect_configuration(config), old)


@pytest.mark.parametrize(
    "handler,args,relative",
    [
        (
            "CounterFactDataset",
            {"split": "test"},
            "edit/counterfact/counterfact_test.json",
        ),
        ("UnKEDataset", {"version": "v2"}, "edit/unke/final_data_v2.json"),
        ("AKEWDataset", {"subset": "wikiupdate"}, "edit/akew/WikiUpdate.json"),
        (
            "LEMEDataset",
            {"subset": "zsre"},
            "edit/leme/zsre_mend_eval_with_coupled_entities.json",
        ),
    ],
)
def test_other_datasets_bind_the_actual_external_file(
    config, tmp_path, handler, args, relative
):
    path = tmp_path / "external" / relative
    path.parent.mkdir(parents=True)
    path.write_text('[{"prompt":"Q", "target_new":"A"}]')
    config.paths.data_roots = [str(tmp_path / "external")]
    config.data.edit = {"custom": {"handler": handler, "args": args}}
    prepare_config(config)
    assert config.data.edit.custom.args.data_path == str(path)
    report = inspect_configuration(config)
    assert report["valid"]
    assert report["datasets"][0]["count"] == 1
    path.write_text('[{"prompt":"Q", "target_new":"B"}]')
    with pytest.raises(PreflightError):
        require_review(inspect_configuration(config), report["review_hash"])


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


def test_missing_statistics_path_blocks_run(resource_config, tmp_path):
    resource_config.trainer.method_args.mom2_data_path = str(tmp_path / "missing.arrow")
    report = inspect_configuration(resource_config)
    assert not report["valid"]
    assert any(
        item["key"] == "trainer.method_args.mom2_data_path" for item in report["errors"]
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
