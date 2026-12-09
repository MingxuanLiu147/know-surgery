"""Public MLLMU NPO defaults must reproduce the four-epoch NPO+RT protocol."""

from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import DataLoader

from surgery import _compose_config


ROOT = Path(__file__).resolve().parents[1]
ROUTE = ["operation=unlearning", "modality=multimodal"]
BARE = ["model=Qwen2.5-VL-3B", "data=mllmu", "trainer=MMNPO"]
EXPERIMENT = "experiment=unlearn/multimodal/"


@pytest.mark.parametrize(
    "selection",
    [
        BARE,
        [EXPERIMENT + "mllmu_npo_rt_qwen25vl3b"],
        [EXPERIMENT + "mllmu_npo_rt_paper_qwen25vl3b"],
    ],
)
def test_qwen_npo_training_protocol(selection, monkeypatch):
    monkeypatch.setenv("MLLMU_VANILLA_PATH", "test-vanilla")
    cfg, _ = _compose_config(ROUTE + selection)
    args, loss = cfg.trainer.args, cfg.trainer.method_args
    assert (args.lr, args.num_epochs, args.optimizer, args.weight_decay) == (
        2e-5,
        4,
        "adam",
        0,
    )
    assert (
        cfg.data.batch_size,
        args.gradient_accumulation_steps,
        args.warmup_steps,
        args.seed,
    ) == (4, 1, 0, 42)
    assert (
        loss.objective_mode,
        loss.beta,
        loss.retain_loss_type,
        loss.retain_loss_weight,
    ) == ("sequence_log_ratio", 0.4, "NLL", 1.0)
    assert (
        loss.oracle_model_path
        == cfg.model.model_path
        == cfg.model.processor_path
        == "test-vanilla"
    )
    assert (
        cfg.data.training_source == "ft_data" and cfg.data.shuffle and cfg.data.ans_only
    )
    assert cfg.data.max_samples is cfg.data.retain_max_samples is None
    assert cfg.data.forget_split_ratio == 5 and cfg.data.question_mode == "original"
    assert (
        cfg.benchmark_protocol.optimizer_updates
        == args.num_epochs * ((381 + 3) // 4)
        == 384
    )
    for recipe in ("mllmu_ga_qwen25vl3b", "mllmu_mip_qwen25vl3b"):
        baseline, _ = _compose_config(ROUTE + [EXPERIMENT + recipe])
        assert baseline.model.lora == cfg.model.lora


def test_explicit_overrides_and_pure_controls(monkeypatch):
    monkeypatch.setenv("MIP_RETAIN_ORACLE", "retain-only")
    cfg, _ = _compose_config(
        ROUTE + BARE + ["model.model_path=my-vanilla", "trainer.args.lr=3e-5", "seed=7"]
    )
    assert (
        cfg.trainer.args.lr,
        cfg.trainer.args.seed,
        cfg.trainer.method_args.oracle_model_path,
    ) == (3e-5, 7, "my-vanilla")
    for selection, mode, oracle in (
        ([EXPERIMENT + "mllmu_npo_mip_qwen25vl3b"], "scalar_loss_ratio", "retain-only"),
        ([EXPERIMENT + "mllmu_baseline", "trainer=MMNPO"], "scalar_loss_ratio", None),
        (["data=clear", "trainer=MMNPO"], "clear_probability_ratio", None),
    ):
        cfg, _ = _compose_config(ROUTE + selection)
        loss = cfg.trainer.method_args
        assert (loss.objective_mode, loss.retain_loss_type, loss.oracle_model_path) == (
            mode,
            "none",
            oracle,
        )
        assert loss.logical_microbatch_size is None


def test_direct_python_trainer_defaults(tmp_path, monkeypatch):
    from accelerate import Accelerator
    from trainer.unlearn import mm_base
    from trainer.unlearn.mm_npo import MMNPO

    monkeypatch.setattr(
        mm_base, "Accelerator", lambda **kw: Accelerator(cpu=True, **kw)
    )
    student = torch.nn.Linear(1, 1)
    loader = DataLoader(range(4), batch_size=4)
    oracle = deepcopy(student)
    trainer = MMNPO(
        student, None, loader, loader, oracle_model=oracle, save_dir=str(tmp_path)
    )
    assert (
        trainer.objective_mode == "sequence_log_ratio"
        and trainer.retain_loss_type == "nll"
    )
    assert (
        trainer.lr,
        trainer.num_epochs,
        trainer.beta,
        trainer.logical_microbatch_size,
    ) == (2e-5, 4, 0.4, 4)
    assert isinstance(trainer.optimizer.optimizer, torch.optim.Adam)
    assert trainer.optimizer.param_groups[0]["weight_decay"] == 0
    assert not oracle.training and not any(p.requires_grad for p in oracle.parameters())


@pytest.mark.parametrize(
    ("intent", "method", "count", "variant"),
    [
        ("MMNPO", None, 381, "NPO+RT"),
        ("MMNPO (NPO+RT)", None, 381, "NPO+RT"),
        ("NPO", "NPO", 381, "NPO+RT"),
        ("NPO+RT with 2 QA", "NPO+RT", 2, "NPO+RT"),
        ("smoke MMNPO", "MMNPO", 1, "NPO+RT"),
        ("pure NPO", "MMNPO", 381, "NPO"),
    ],
)
def test_plan_uses_the_requested_variant_and_scope(
    intent, method, count, variant, monkeypatch
):
    spec = spec_from_file_location("planner", ROOT / "scripts/skill_runtime.py")
    planner = module_from_spec(spec)
    spec.loader.exec_module(planner)
    plan = planner.build_plan(
        SimpleNamespace(
            intent=intent,
            methods=method,
            operation="unlearning",
            modality="multimodal",
            model_id="Qwen2.5-VL-3B",
            dataset_id="MLLMU_Bench_unlearn",
            num_cases=None,
        )
    )
    assert plan["methods"] == ["MMNPO"] and plan["num_cases"] == count
    cfg, _ = _compose_config(planner._plan_command(plan, "MMNPO", preview=True)[2:])
    assert cfg.benchmark_protocol.method == variant and cfg.data.max_samples == count

    from data import multimodal

    monkeypatch.setattr(
        multimodal,
        "_mllmu_training_frames",
        lambda _: {"forget": range(381), "retain": range(7323)},
    )
    monkeypatch.setattr(multimodal, "MLLMUDataset", lambda source, **_: source)
    forget, retain = multimodal.get_mm_data(cfg.data, processor=None)
    assert (len(forget.dataset), len(retain.dataset)) == (count, 7323)
    cfg.data.retain_max_samples = 2
    _, bounded_retain = multimodal.get_mm_data(cfg.data, processor=None)
    assert len(bounded_retain.dataset) == 2
