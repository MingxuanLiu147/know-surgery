"""Epoch-based warmup follows optimizer steps on CPU and distributed runs."""

import pytest
import torch
from omegaconf import OmegaConf
from transformers import TrainingArguments

from trainer import load_trainer_args


def _args(tmp_path, **overrides):
    values = {
        "output_dir": str(tmp_path),
        "use_cpu": True,
        "per_device_train_batch_size": 2,
        "gradient_accumulation_steps": 2,
        "warmup_epochs": 1,
        "report_to": "none",
    }
    values.update(overrides)
    return OmegaConf.create(values)


def test_cpu_warmup_counts_final_partial_accumulation(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    args = load_trainer_args(_args(tmp_path), list(range(10)))
    # Five microbatches form three updates: 2 + 2 + 1.
    assert args.warmup_steps == 3


def test_warmup_uses_distributed_world_size_not_visible_devices(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(TrainingArguments, "world_size", property(lambda self: 4))
    args = load_trainer_args(_args(tmp_path), list(range(25)))
    # Four ranks each consume at most four microbatches, forming two updates.
    assert args.warmup_steps == 2


def test_fractional_warmup_epoch_rounds_up_optimizer_steps(tmp_path):
    args = load_trainer_args(_args(tmp_path, warmup_epochs=0.5), list(range(10)))
    assert args.warmup_steps == 2


@pytest.mark.parametrize("drop_last,expected", [(False, 3), (True, 2)])
def test_warmup_respects_dropped_final_batch(tmp_path, drop_last, expected):
    args = load_trainer_args(
        _args(tmp_path, per_device_train_batch_size=3, dataloader_drop_last=drop_last),
        list(range(13)),
    )
    assert args.warmup_steps == expected


def test_zero_epoch_override_preserves_explicit_warmup_steps(tmp_path):
    args = load_trainer_args(_args(tmp_path, warmup_epochs=0, warmup_steps=7), None)
    assert args.warmup_steps == 7


def test_positive_warmup_requires_dataset(tmp_path):
    with pytest.raises(ValueError, match="train_dataset is None"):
        load_trainer_args(_args(tmp_path), None)


def test_negative_warmup_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="nonnegative"):
        load_trainer_args(_args(tmp_path, warmup_epochs=-1), list(range(4)))
