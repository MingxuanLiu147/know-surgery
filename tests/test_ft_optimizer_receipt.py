"""Verify FT step receipts against real AdamW calls and rollback."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from trainer.edit.ft import FTEditor


@pytest.mark.parametrize("fail_second_step", [False, True])
def test_ft_receipt_only_counts_committed_steps(monkeypatch, fail_second_step):
    class SmallModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor([1.0]))

        def forward(self):
            return SimpleNamespace(loss=self.weight.square().sum())

    editor = object.__new__(FTEditor)
    editor.model = SmallModel()
    editor.layers = [0]
    editor.edit_layers_only = False
    editor.num_steps = 2
    editor.ft_lr = 0.01
    editor.weight_decay = 0
    monkeypatch.setattr(editor, "_resolve_layer_indices", lambda layers: layers)
    monkeypatch.setattr(editor, "_build_batch", lambda requests: {})
    step = torch.optim.AdamW.step
    observed = []

    def count_optimizer_step(optimizer):
        if fail_second_step and observed:
            raise RuntimeError("forced failure before second update")
        observed.append(editor.model.weight.detach().square().sum().item())
        step(optimizer)

    monkeypatch.setattr(torch.optim.AdamW, "step", count_optimizer_step)
    before = editor.model.weight.detach().clone()
    result = editor.edit([Mock()])
    if fail_second_step:
        assert len(observed) == 1
        assert result["success"] is False
        assert torch.equal(editor.model.weight, before)
        assert result["metrics"] == {
            "optimizer_steps": 0,
            "last_step_loss": None,
            "rolled_back_optimizer_steps": 1,
        }
    else:
        assert result["success"] is True
        assert len(observed) == result["metrics"]["optimizer_steps"] == 2
        assert result["metrics"]["last_step_loss"] == observed[-1]
