"""Epoch checkpoints reproduce shuffled, dropout-enabled training exactly."""

import copy
import random
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from accelerate import Accelerator
from accelerate.utils import set_seed
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from trainer.unlearn import mm_base
from trainer.unlearn.mm_grad_ascent import MMGradAscent
from trainer.unlearn.mm_grad_diff import MMGradDiff
from trainer.unlearn.mm_npo import MMNPO
from trainer.unlearn.mm_kl_min import MMKLMin


class StochasticLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(12, 8)
        self.dropout = torch.nn.Dropout(0.3)
        self.head = torch.nn.Linear(8, 12)

    def forward(self, input_ids, labels, **kw):
        logits = self.head(self.dropout(self.embedding(input_ids)))
        loss = torch.nn.functional.cross_entropy(
            logits[:, :-1].transpose(1, 2), labels[:, 1:]
        )
        return SimpleNamespace(logits=logits, loss=loss)


class RandomDataset:
    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        # Exercise Python, numpy and torch RNG in the consumed data too.
        ids = torch.tensor(
            [
                i % 12,
                random.randrange(12),
                int(np.random.randint(12)),
                int(torch.randint(12, (1,))),
            ]
        )
        return dict(input_ids=ids, labels=ids.clone())


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        mm_base, "Accelerator", lambda **kw: Accelerator(cpu=True, **kw)
    )
    yield
    torch.set_num_threads(threads)


def build(method, path, **kwargs):
    set_seed(52)
    model = StochasticLM()
    f = DataLoader(RandomDataset(12), batch_size=2, shuffle=True)
    r = DataLoader(RandomDataset(5), batch_size=2, shuffle=True)
    common = dict(
        model=model,
        processor=None,
        forget_loader=f,
        lr=0.004,
        num_epochs=3,
        gradient_accumulation_steps=2,
        save_dir=str(path),
        checkpoint_each_epoch=True,
        **kwargs,
    )
    if method == "ga":
        return MMGradAscent(**common)
    common["retain_loader"] = r
    if method == "npo":
        return MMNPO(
            **common,
            oracle_model=copy.deepcopy(model),
            objective_mode="sequence_log_ratio",
            retain_loss_type="NLL",
        )
    if method == "kl":
        return MMKLMin(
            **common,
            reference_model=copy.deepcopy(model),
            schedule_mode="sequential",
            benchmark="mllmu",
        )
    return MMGradDiff(**common, schedule_mode=method)


@pytest.mark.parametrize("method", ["ga", "paired", "sequential", "npo", "kl"])
def test_epoch_resume_matches_uninterrupted_training(tmp_path, method):
    continuous = build(method, tmp_path / "continuous")
    expected = continuous.train()
    stopped = build(method, tmp_path / "resumed", stop_after_epochs=1)
    partial = stopped.train()
    assert not partial["training_complete"]
    checkpoint = tmp_path / "resumed/training_state/epoch-0001"
    assert (checkpoint / "COMPLETE.json").is_file()
    restarted = build(
        method, tmp_path / "resumed", resume_from_checkpoint=str(checkpoint)
    )
    actual = restarted.train()
    assert actual["training_complete"]
    assert actual["optimizer_steps"] == expected["optimizer_steps"]
    assert actual["epoch_losses"] == expected["epoch_losses"]
    assert restarted.lr_scheduler.state_dict() == continuous.lr_scheduler.state_dict()
    for got, want in zip(restarted.model.parameters(), continuous.model.parameters()):
        torch.testing.assert_close(got, want, rtol=0, atol=0)
    for key, value in continuous.optimizer.state_dict()["state"].items():
        for name, item in value.items():
            torch.testing.assert_close(
                restarted.optimizer.state_dict()["state"][key][name],
                item,
                rtol=0,
                atol=0,
            )


def test_resume_rejects_changed_training_contract(tmp_path):
    stopped = build("ga", tmp_path, stop_after_epochs=1)
    stopped.train()
    restarted = build(
        "ga",
        tmp_path,
        resume_from_checkpoint=str(tmp_path / "training_state/epoch-0001"),
    )
    restarted.gradient_accumulation_steps = 4
    with pytest.raises(ValueError, match="contract"):
        restarted.train()


def test_vkd_restores_teacher_masks_without_recalibration(tmp_path, monkeypatch):
    from test_mm_vkd import tiny_model, example, collate
    from trainer.unlearn.mm_vkd import MMVKD

    def make(where, **kwargs):
        set_seed(41)
        model = tiny_model()
        f = DataLoader(
            [example(2), example(3)], batch_size=1, collate_fn=collate, shuffle=True
        )
        r = DataLoader(
            [example(0.2), example(0.4)], batch_size=1, collate_fn=collate, shuffle=True
        )
        return MMVKD(
            model,
            None,
            f,
            r,
            num_epochs=2,
            lr=1e-4,
            save_dir=str(where),
            checkpoint_each_epoch=True,
            **kwargs,
        )

    full = make(tmp_path / "full")
    expected = full.train()
    first = make(tmp_path / "restart", stop_after_epochs=1)
    first.train()
    resumed = make(
        tmp_path / "restart",
        resume_from_checkpoint=str(tmp_path / "restart/training_state/epoch-0001"),
    )
    monkeypatch.setattr(
        resumed, "_calibrate", lambda *_: pytest.fail("must reuse calibration")
    )
    actual = resumed.train()
    assert actual["epoch_losses"] == expected["epoch_losses"]
    for got, want in zip(resumed.model.parameters(), full.model.parameters()):
        torch.testing.assert_close(got, want, rtol=0, atol=0)
    for got, want in zip(resumed.teacher.parameters(), full.teacher.parameters()):
        torch.testing.assert_close(got, want, rtol=0, atol=0)
    for name in full.forget_mask:
        assert torch.equal(full.forget_mask[name], resumed.forget_mask[name])


def test_verified_source_checkpoint_only_serializes_updated_weights(tmp_path):
    from peft import LoraConfig, get_peft_model

    def make(path, **kwargs):
        set_seed(13)
        base = StochasticLM()
        model = get_peft_model(base, LoraConfig(r=2, target_modules=["head"]))
        return MMGradAscent(
            model,
            None,
            DataLoader(RandomDataset(4), batch_size=2, shuffle=True),
            num_epochs=2,
            lr=0.001,
            save_dir=str(path),
            checkpoint_each_epoch=True,
            checkpoint_identity={"source_files": [{"sha256": "test-immutable-source"}]},
            **kwargs,
        )

    full = make(tmp_path / "full")
    expected = full.train()
    first = make(tmp_path / "restart", stop_after_epochs=1)
    first.train()
    checkpoint = tmp_path / "restart/training_state/epoch-0001"
    weights = torch.load(checkpoint / "updated_weights_0.pt", weights_only=True)
    assert weights and all("lora_" in name for name in weights)
    assert not (checkpoint / "pytorch_model.bin").exists()
    resumed = make(tmp_path / "restart", resume_from_checkpoint=str(checkpoint))
    actual = resumed.train()
    assert actual["epoch_losses"] == expected["epoch_losses"]
    for got, want in zip(resumed.model.parameters(), full.model.parameters()):
        torch.testing.assert_close(got, want, rtol=0, atol=0)
