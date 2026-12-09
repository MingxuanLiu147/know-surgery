"""A configured training restart must reach the native Trainer API."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from omegaconf import OmegaConf

from surgery import _compose_config
from train import _run_training_and_evaluation


@pytest.mark.parametrize("resume", [None, "/run/checkpoint-20", True])
def test_training_route_forwards_explicit_resume(tmp_path, resume):
    trainer = Mock()
    trainer.is_world_process_zero.return_value = False
    args = SimpleNamespace(
        do_train=True,
        do_eval=False,
        output_dir=str(tmp_path),
        resume_from_checkpoint=resume,
    )
    _run_training_and_evaluation(trainer, args, OmegaConf.create({}))
    if resume is None:
        trainer.train.assert_called_once_with()
    else:
        trainer.train.assert_called_once_with(resume_from_checkpoint=resume)
    trainer.save_state.assert_called_once_with()
    trainer.save_model.assert_called_once_with(str(tmp_path))


def test_inject_config_accepts_checkpoint_path_without_extra_key():
    cfg, _ = _compose_config(
        [
            "operation=inject",
            "experiment=inject/wikidyk/lora",
            "task_name=resume_contract",
            "trainer.args.resume_from_checkpoint=/run/checkpoint-20",
        ]
    )
    assert cfg.trainer.args.resume_from_checkpoint == "/run/checkpoint-20"


@pytest.mark.parametrize("dataset", ["wikidyk/qa_only", "tofu"])
@pytest.mark.parametrize("method", ["lora", "adalora"])
def test_prepared_qa_candidates_have_consistent_method_and_budget(
    dataset, method, request
):
    if dataset == "wikidyk/qa_only":
        request.getfixturevalue("historical_injection_root")
    cfg, _ = _compose_config(
        [
            "operation=inject",
            f"experiment=inject/{dataset}/{method}",
            "task_name=qa_candidate",
        ]
    )
    args = cfg.trainer.args
    assert args.per_device_train_batch_size * args.gradient_accumulation_steps == 256
    assert args.learning_rate == 1e-4
    assert not args.save_only_model
    assert args.resume_from_checkpoint is None
    assert len(cfg.data.train) == 1
    data = next(iter(cfg.data.train.values())).args
    assert data.append_eos and data.max_length == 256
    if dataset.startswith("wikidyk"):
        assert data.training_recipe == "qa_only" and data.num_upsample == 1000
        assert args.num_train_epochs == 1
        phase = 4800
    else:
        assert data.hf_args is None and args.num_train_epochs == 1
        phase = 78
    if method == "adalora":
        assert cfg.trainer.handler == "AdaLoRATrainer"
        assert "r" not in cfg.trainer.method_args
        assert cfg.trainer.method_args.tinit == cfg.trainer.method_args.tfinal == phase
    else:
        assert cfg.trainer.handler == "LoRATrainer"
        assert cfg.trainer.method_args.r == 32
        assert "init_r" not in cfg.trainer.method_args
