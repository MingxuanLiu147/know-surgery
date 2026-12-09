"""Typed Agent Skill plans must compose without changing nested value types."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from hydra.core.override_parser.overrides_parser import OverridesParser


def runtime():
    path = Path(__file__).resolve().parents[1] / "scripts" / "skill_runtime.py"
    spec = importlib.util.spec_from_file_location("skill_runtime_override_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("intent", "requested_method", "variant"),
    [
        ("纯 NPO", "MMNPO", "NPO"),
        ("NPO+RT", "NPO+RT", "NPO+RT"),
        ("MMNPO", "MMNPO", "NPO+RT"),
        ("NPO", "NPO", "NPO+RT"),
    ],
)
def test_mllmu_npo_variant_resolves_through_skill(
    intent, requested_method, variant, monkeypatch
):
    from omegaconf.errors import InterpolationResolutionError
    from surgery import _compose_config

    module = runtime()
    plan = module.build_plan(
        SimpleNamespace(
            intent=intent,
            methods=requested_method,
            operation="unlearning",
            modality="multimodal",
            model_id="Qwen2.5-VL-3B",
            dataset_id="MLLMU_Bench_unlearn",
            num_cases=381,
        )
    )
    command = module._plan_command(plan, "MMNPO", preview=True)
    cfg, _ = _compose_config(command[2:])
    assert cfg.benchmark_protocol.method == variant
    assert (float(cfg.trainer.args.lr), cfg.trainer.args.num_epochs) == (2e-5, 4)
    assert cfg.trainer.method_args.beta == 0.4
    if variant == "NPO":
        monkeypatch.delenv("MIP_RETAIN_ORACLE", raising=False)
        with pytest.raises(InterpolationResolutionError, match="MIP_RETAIN_ORACLE"):
            _ = cfg.trainer.method_args.oracle_model_path
        monkeypatch.setenv("MIP_RETAIN_ORACLE", "retain-only")
        assert cfg.trainer.method_args.oracle_model_path == "retain-only"
        assert cfg.trainer.method_args.retain_loss_type == "none"
    else:
        cfg.model.model_path = "vanilla"
        assert cfg.trainer.method_args.oracle_model_path == cfg.model.model_path
        assert cfg.trainer.method_args.retain_loss_type == "NLL"
        assert cfg.trainer.method_args.retain_loss_weight == 1.0
        assert cfg.trainer.method_args.objective_mode == "sequence_log_ratio"
        assert cfg.trainer.args.optimizer == "adam"
        assert cfg.trainer.args.weight_decay == cfg.trainer.args.warmup_steps == 0
        assert cfg.data.batch_size * cfg.trainer.args.gradient_accumulation_steps == 4


@pytest.mark.parametrize(
    "value",
    [
        {"use_reentrant": False},
        {"layers": [1, 3], "options": {"enabled": True, "name": "with, comma"}},
        [{"ratio": 0.5, "optional": None}],
        {"path": r"C:\test\file", "pattern": r"\d+\w*", "trailing": "ends\\"},
        {"quote": 'before\\"after', "message": '中文, 引号"'},
    ],
)
def test_nested_plan_values_round_trip_through_hydra(value):
    encoded = runtime()._encode_hydra_override(value)
    override = OverridesParser.create().parse_override("++test=" + encoded)
    assert override.value() == value


def test_checkpointing_dict_in_real_plan_composes():
    from surgery import _compose_config

    plan = {
        "operation": "inject",
        "model_id": "Qwen2.5-1.5B",
        "dataset_id": "WikiDYK_train_inject",
        "methods": ["base_inject"],
        "num_cases": 2,
        "experiments": {"base_inject": "inject/wikidyk/default"},
        "overrides": {
            "++trainer.args.gradient_checkpointing_kwargs": {"use_reentrant": False}
        },
    }
    command = runtime()._plan_command(plan, "base_inject", preview=True)
    cfg, _ = _compose_config(command[2:])
    assert cfg.trainer.args.gradient_checkpointing_kwargs.use_reentrant is False
    assert cfg.max_train_samples == 2


def test_nested_interpolation_is_rejected_like_top_level_value():
    with pytest.raises(ValueError, match="Unsafe override"):
        runtime()._encode_hydra_override({"value": "${oc.env:UNRELATED_SECRET}"})


def test_skill_never_turns_a_preview_into_automatic_confirmation(monkeypatch):
    module = runtime()
    monkeypatch.setattr(
        module, "_plan_command", lambda *a, **k: ["python", "src/surgery.py"]
    )
    plan = {"operation": "inject", "methods": ["LoRA"]}
    args = SimpleNamespace(execute=False, preflight=True, reviewed_config=None)
    preview = module._reviewed_plan_command(plan, "LoRA", args, smoke=True)
    assert preview[-1] == "--preflight"
    assert preview.count("++trainer.args.max_steps=1") == 1
    assert "++trainer.args.warmup_steps=0" in preview
    assert "++trainer.args.warmup_ratio=0.0" in preview
    assert "--reviewed-config" not in preview and "--execute" not in preview
    args.preflight, args.execute = False, True
    with pytest.raises(ValueError, match="--reviewed-config"):
        module._reviewed_plan_command(plan, "LoRA", args, smoke=True)
    args.reviewed_config = ["LoRA=" + "a" * 64]
    command = module._reviewed_plan_command(plan, "LoRA", args, smoke=True)
    assert command[-2:] == ["--reviewed-config", "a" * 64]


@pytest.mark.parametrize("model_id", ["Qwen2.5-3B-Instruct", "Qwen2.5-7B-Instruct"])
def test_all_eight_zsre_methods_resolve_and_keep_their_reference_profiles(model_id):
    from surgery import _compose_config

    module = runtime()
    methods = ["FT", "ROME", "MEMIT", "AlphaEdit", "AnyEdit", "IKE", "SERAC", "WISE"]
    experiments = module._experiments(model_id, "ZSRE_edit", methods, "edit")
    assert all(experiments.values())
    plan = {
        "operation": "edit",
        "model_id": model_id,
        "dataset_id": "ZSRE_edit",
        "methods": methods,
        "num_cases": 1301,
        "experiments": experiments,
    }
    for method in methods:
        cfg, _ = _compose_config(module._plan_command(plan, method, preview=True)[2:])
        assert cfg.data.edit.ZSRE_edit.args.expected_num_samples == 1301
        assert cfg.edit_type == "independent"
        if method in {"ROME", "MEMIT", "AlphaEdit", "AnyEdit"}:
            assert (
                cfg.trainer.method_args.implementation_variant == "official_reference"
            )
        if method == "IKE":
            assert cfg.trainer.method_args.protocol == "paper_copy_update_retain"


@pytest.mark.parametrize("explicit_trainer_dir", [False, True])
def test_smoke_finds_explicit_paths_output_dir(
    tmp_path, monkeypatch, explicit_trainer_dir
):
    module = runtime()
    run_dir = tmp_path / "custom-run-directory"
    run_dir.mkdir()
    plan = {
        "operation": "inject",
        "num_cases": 2,
        "methods": ["base_inject"],
        "overrides": {"paths.output_dir": str(run_dir)},
    }
    if explicit_trainer_dir:
        run_dir = tmp_path / "trainer-overrides-paths"
        run_dir.mkdir()
        plan["overrides"]["trainer.args.output_dir"] = str(run_dir)
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(json.dumps(plan))
    output = tmp_path / "trace.json"
    monkeypatch.setattr(module, "_plan_command", lambda *args, **kwargs: ["unused"])
    monkeypatch.setattr(
        module, "_run", lambda *args, **kwargs: {"returncode": 0, "started_at": None}
    )
    assert (
        module.cmd_smoke(
            SimpleNamespace(
                plan=str(plan_file),
                method=None,
                execute=False,
                timeout=1,
                cuda=None,
                output=str(output),
            )
        )
        == 0
    )
    result = json.loads(output.read_text())["results"][0]
    assert result["run_dirs"] == [str(run_dir)]
    assert result["evidence_level"] == "configured"


def test_catalog_and_skill_compose_identical_nested_parameters():
    from omegaconf import OmegaConf

    from surgery import _compose_config
    from webui.backend.catalog import RepositoryCatalog
    from webui.backend.schemas import ComposeRequest

    overrides = {
        "++trainer.method_args.options": {"rank": 4, "enabled": True},
        "++trainer.method_args.probes": [{"name": "with, comma"}, 3, None],
    }
    experiment = "inject/wikidyk/default"
    plan = {
        "operation": "inject",
        "model_id": "Qwen2.5-1.5B",
        "dataset_id": "WikiDYK_train_inject",
        "methods": ["base_inject"],
        "num_cases": 2,
        "experiments": {"base_inject": experiment},
        "overrides": overrides,
    }
    web = RepositoryCatalog().build_argv(
        ComposeRequest(operation="inject", experiment=experiment, overrides=overrides),
        preview=True,
    )
    skill = runtime()._plan_command(plan, "base_inject", preview=True)
    for argv in (web, skill):
        cfg, _ = _compose_config(argv[2:])
        for key, value in overrides.items():
            prefix = f"{key}="
            assert next(arg for arg in argv if arg.startswith(prefix)) in web
            assert (
                OmegaConf.to_container(OmegaConf.select(cfg, key.lstrip("+"))) == value
            )


def test_public_routes_match_hydra_and_dataset_role_contract():
    import yaml

    from know_surgery.core.operations import (
        DATASET_ROLES,
        MODALITIES,
        OPERATION_DIR,
        PUBLIC_OPERATIONS,
    )
    from know_surgery.resources import config_dir

    cfg = yaml.safe_load((config_dir() / "surgery.yaml").read_text())
    assert tuple(cfg["operations"]) == PUBLIC_OPERATIONS
    assert set(cfg["multimodal_operations"]) == set(PUBLIC_OPERATIONS)
    assert {op: spec["mode"] for op, spec in cfg["operations"].items()} == OPERATION_DIR
    assert set(DATASET_ROLES) == set(PUBLIC_OPERATIONS)
    assert MODALITIES == ("text", "multimodal")
    assert cfg["modality"] in MODALITIES
