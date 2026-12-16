"""Configuration changes require a fresh user review before any model loading."""

import json
from pathlib import Path
from types import SimpleNamespace

from omegaconf import OmegaConf
import pytest

from know_surgery.edit_data import file_sha256
from know_surgery.preflight import (
    PreflightError,
    inspect_configuration,
    prepare_config,
    require_review,
    validate_model_modules,
)
from surgery import _compose_config, main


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


@pytest.mark.parametrize(
    "key,value",
    [
        ("trainer.method_args.layers", [9]),
        ("trainer.handler", "ROMEEditor"),
        ("trainer.args.seed", 43),
        ("model.model_args.torch_dtype", "float32"),
        ("data.edit.ZSRE_edit.args.split", "train"),
    ],
)
def test_parameter_change_invalidates_confirmation(config, key, value):
    old = inspect_configuration(config)["review_hash"]
    OmegaConf.update(config, key, value)
    with pytest.raises(PreflightError):
        require_review(inspect_configuration(config), old)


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


@pytest.mark.parametrize("layers", [[36], [-1], [3, 3], [True], []])
def test_out_of_range_or_ambiguous_layers_are_blocked(config, layers):
    config.trainer.method_args.layers = layers
    report = inspect_configuration(config)
    assert not report["valid"]
    with pytest.raises(PreflightError):
        require_review(report, report["review_hash"])


def test_intermediate_loss_layer_and_actual_modules_are_checked(config):
    config.trainer.method_args.v_loss_mode = "intermediate_logits"
    config.trainer.method_args.v_loss_layer = 3
    assert any(
        e["code"] == "invalid_loss_layer"
        for e in inspect_configuration(config)["errors"]
    )
    with pytest.raises(PreflightError, match="does not exist"):
        validate_model_modules(
            config,
            SimpleNamespace(
                get_submodule=lambda path: (_ for _ in ()).throw(AttributeError(path))
            ),
        )


def test_wrong_model_family_mapping_is_blocked(config):
    path = Path(config.model.model_args.pretrained_model_name_or_path) / "config.json"
    path.write_text('{"model_type":"gpt2","n_layer":12}')
    assert any(
        e["code"] == "module_family_mismatch"
        for e in inspect_configuration(config)["errors"]
    )


def test_changing_wise_layer_requires_matching_fixed_module(config):
    config.trainer.method_args.inner_params = "model.layers.23.mlp.down_proj"
    assert any(
        e["code"] == "module_layer_mismatch"
        for e in inspect_configuration(config)["errors"]
    )


@pytest.mark.parametrize(
    "method,error",
    [
        ("SERACEditor", "serac_archive_required"),
        ("WISEMergeEditor", "wise_negatives_missing"),
        ("IKEEditor", "ike_demonstrations_required"),
    ],
)
def test_auxiliary_resources_are_required(config, method, error):
    config.trainer.handler = method
    config.trainer.method_args.protocol = "paper_copy_update_retain"
    assert any(e["code"] == error for e in inspect_configuration(config)["errors"])


@pytest.mark.parametrize(
    "method,asset_error",
    [
        ("IKEEditor", "ike_demonstrations_required"),
        ("SERACEditor", "serac_archive_required"),
    ],
)
def test_memory_methods_do_not_validate_unused_base_layers(config, method, asset_error):
    metadata = (
        Path(config.model.model_args.pretrained_model_name_or_path) / "config.json"
    )
    metadata.write_text('{"model_type":"qwen2","num_hidden_layers":2}')
    config.trainer.handler = method
    config.trainer.method_args = {
        "layers": [5, 6, 7, 8],
        "protocol": "paper_copy_update_retain",
    }
    report = inspect_configuration(config)
    codes = {issue["code"] for issue in report["errors"]}
    assert "invalid_layers" not in codes
    assert asset_error in codes  # Resource requirements still apply.
    assert (
        next(p for p in report["parameters"] if p["key"].endswith(".layers"))["active"]
        is False
    )


def test_cli_preflight_and_rejection_do_not_import_training(
    config, monkeypatch, capsys
):
    import surgery
    import sys

    monkeypatch.setattr(surgery, "_compose_config", lambda *a, **k: (config, None))
    before = set(sys.modules)
    main(["--preflight"])
    assert json.loads(capsys.readouterr().out)["valid"]
    with pytest.raises(PreflightError):
        main([])
    assert not ({"train", "torch"} & (set(sys.modules) - before))
    assert not Path(config.paths.output_dir).exists()


@pytest.mark.parametrize(
    "method,handler",
    [
        ("ft", "FTEditor"),
        ("rome", "ROMEEditor"),
        ("memit", "MEMITEditor"),
        ("alphaedit", "AlphaEditEditor"),
        ("anyedit", "AnyEditEditor"),
        ("ike", "IKEEditor"),
        ("serac", "SERACEditor"),
        ("wise", "WISEMergeEditor"),
    ],
)
@pytest.mark.parametrize("model_size,loss_layer", [("7b", 27)])
def test_eight_recipes_share_the_pinned_protocol(
    method, handler, model_size, loss_layer
):
    cfg, _ = _compose_config(
        ["operation=edit", f"experiment=edit/zsre/qwen25_{model_size}/{method}"]
    )
    assert cfg.trainer.handler == handler
    assert cfg.max_edits == cfg.data.edit.ZSRE_edit.args.expected_num_samples == 1301
    assert cfg.trainer.args.seed == 42
    assert cfg.model.model_args.torch_dtype == "bfloat16"
    assert cfg.edit_type == "independent"
    assert cfg.data.edit.ZSRE_edit.args.apply_chat_template is False
    assert model_size.upper() in cfg.model.model_args.pretrained_model_name_or_path
    if method in {"rome", "memit", "anyedit"}:
        assert cfg.trainer.method_args.mom2_adjustment
    if method in {"rome", "memit", "alphaedit", "anyedit"}:
        assert cfg.trainer.method_args.v_loss_layer == loss_layer


def test_switching_to_7b_rejects_a_3b_intermediate_loss_layer(config):
    config.trainer.method_args.v_loss_mode = "intermediate_logits"
    previous = inspect_configuration(config)["review_hash"]
    metadata = (
        Path(config.model.model_args.pretrained_model_name_or_path) / "config.json"
    )
    metadata.write_text('{"model_type":"qwen2","num_hidden_layers":28}')
    report = inspect_configuration(config)
    assert "invalid_loss_layer" in {issue["code"] for issue in report["errors"]}
    config.trainer.method_args.v_loss_layer = 27
    report = inspect_configuration(config)
    assert report["valid"]
    with pytest.raises(PreflightError):
        require_review(report, previous)


def test_external_data_root_is_pinned_in_composed_config(config, tmp_path):
    path = tmp_path / "external/edit/zsre/ZsRE-test-all.json"
    path.parent.mkdir(parents=True)
    path.write_text("[]")
    config.paths.data_roots = [str(tmp_path / "external")]
    config.data.edit.ZSRE_edit.args.data_path = None
    prepare_config(config)
    assert config.data.edit.ZSRE_edit.args.data_path == str(path)


def test_prepared_cli_configuration_can_be_saved_without_hydra_runtime():
    cfg, _ = _compose_config(["operation=edit", "experiment=edit/zsre/qwen25_7b/ft"])
    prepare_config(cfg)
    assert "HydraConfig" not in OmegaConf.to_yaml(cfg, resolve=True)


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


def test_multimodal_assets_and_weight_index_are_reviewed(config, tmp_path):
    folder = Path(config.model.model_args.pretrained_model_name_or_path)
    processor = tmp_path / "processor"
    processor.mkdir()
    asset = processor / "preprocessor_config.json"
    asset.write_text("{}")
    config.model = {"model_path": str(folder), "processor_path": str(processor)}
    report = inspect_configuration(config)
    assert report["model"]["num_hidden_layers"] == 36
    asset.write_text('{"size": 224}')
    assert inspect_configuration(config)["review_hash"] != report["review_hash"]
    index = folder / "model.safetensors.index.json"
    for shard, code in [
        ("missing.safetensors", "missing_model_shards"),
        ("../cases.json", "model_index_invalid"),
    ]:
        index.write_text(json.dumps({"weight_map": {"x": shard}}))
        report = inspect_configuration(config)
        assert not report["valid"]
        assert code in {issue["code"] for issue in report["errors"]}
