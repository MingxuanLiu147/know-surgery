"""NPO+RT's sequence objective, gradient direction and executable recipe."""

import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from accelerate import Accelerator
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import mm_train  # noqa: E402
from surgery import _compose_config  # noqa: E402
from trainer.unlearn import mm_base  # noqa: E402
from trainer.unlearn.mm_npo import MMNPO, answer_sequence_nll  # noqa: E402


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


class TinyLM(torch.nn.Module):
    """Independent forget/retain rows make opposite learning directions observable."""

    def __init__(self):
        super().__init__()
        self.scores = torch.nn.Parameter(torch.tensor([[0.0, 1.0, -1.0]] * 2))

    def forward(self, input_ids, labels, **kwargs):
        logits = self.scores[input_ids[:, 0]][:, None, :].expand(
            -1, input_ids.shape[1], -1
        )
        loss = F.cross_entropy(
            logits[:, :-1].transpose(1, 2), labels[:, 1:], ignore_index=-100
        )
        return SimpleNamespace(logits=logits, loss=loss)


def loader(role, count=2):
    sample = dict(
        input_ids=torch.tensor([role, 1, 1]),
        labels=torch.tensor([-100, 1, 1]),
    )
    return DataLoader([sample] * count, batch_size=1)


def test_sequence_nll_uses_only_shifted_answer_tokens_and_sums_lengths():
    logits = torch.zeros(2, 5, 3, requires_grad=True)
    labels = torch.tensor([[-100, -100, 1, -100, -100], [-100, -100, 1, 1, -100]])
    loss = answer_sequence_nll(logits, labels, chunk_size=1)
    torch.testing.assert_close(
        loss, torch.tensor([1.0, 2.0]) * torch.log(torch.tensor(3.0))
    )
    loss.sum().backward()
    assert torch.count_nonzero(logits.grad[:, 0]) == 0
    assert torch.count_nonzero(logits.grad[:, -1]) == 0
    assert logits.grad[0, 1, 1] < 0
    assert torch.count_nonzero(logits.grad[0, 2:]) == 0


def test_npo_is_per_sequence_before_batch_mean():
    model, oracle = TinyLM(), TinyLM()
    with torch.no_grad():
        model.scores[0, 1] = 4.0
        model.scores[1, 1] = -2.0
    run = MMNPO(
        model,
        None,
        loader(0),
        oracle_model=oracle,
        beta=0.4,
        objective_mode="sequence_log_ratio",
        retain_loss_type="none",
    )
    batch = dict(
        input_ids=torch.tensor([[0, 1, 1], [1, 1, 1]]),
        labels=torch.tensor([[-100, 1, -100], [-100, 1, 1]]),
    )
    current_logp = F.log_softmax(model.scores, -1)[:, 1] * torch.tensor([1, 2])
    reference_logp = F.log_softmax(oracle.scores, -1)[:, 1] * torch.tensor([1, 2])
    expected = (2 / 0.4) * F.softplus(0.4 * (current_logp - reference_logp)).mean()
    actual = run.compute_loss(model, batch)
    torch.testing.assert_close(actual, expected)
    scalar_version = -(2 / 0.4) * F.logsigmoid(
        0.4 * (model(**batch).loss - oracle(**batch).loss)
    )
    assert not torch.isclose(actual, scalar_version)
    actual.backward()
    assert all(p.grad is None for p in oracle.parameters())


def test_joint_updates_forget_and_retain_in_opposite_directions(tmp_path):
    model = TinyLM()
    oracle = copy.deepcopy(model)
    before = model.scores.detach().clone()
    run = MMNPO(
        model,
        None,
        loader(0, 5),
        loader(1, 1),
        oracle_model=oracle,
        objective_mode="sequence_log_ratio",
        retain_loss_type="NLL",
        beta=0.1,
        lr=0.05,
        num_epochs=1,
        gradient_accumulation_steps=2,
        optimizer="adamw",
        weight_decay=0.0,
        save_dir=str(tmp_path),
    )
    summary = run.train()
    assert model.scores[0, 1] < before[0, 1]
    assert model.scores[1, 1] > before[1, 1]
    torch.testing.assert_close(oracle.scores, before)
    assert all(not p.requires_grad and p.grad is None for p in oracle.parameters())
    assert summary["optimizer_steps"] == 3
    assert summary["epoch_forget_steps"] == [5]
    assert summary["epoch_retain_steps"] == [5]
    assert summary["epoch_retain_losses"][0] > 0
    assert summary["variant"] == "NPO+RT"


def test_original_warmup_follows_prepared_loader_and_accumulation():
    model = TinyLM()
    run = MMNPO(
        model,
        None,
        loader(0, 5),
        loader(1),
        oracle_model=copy.deepcopy(model),
        retain_loss_type="NLL",
        num_epochs=2,
        gradient_accumulation_steps=2,
        warmup_steps="steps_per_epoch",
    )
    assert run.warmup_steps == 3
    assert run.lr_scheduler.get_last_lr() == [0.0]


def test_rt_cannot_silently_run_without_retain_data():
    with pytest.raises(ValueError, match="non-empty retain_loader"):
        MMNPO(TinyLM(), None, loader(0), oracle_model=TinyLM(), retain_loss_type="NLL")
    with pytest.raises(ValueError, match="supervised answer token"):
        answer_sequence_nll(torch.zeros(1, 3, 3), torch.full((1, 3), -100))


@pytest.mark.parametrize("mode", ["scalar_loss_ratio", "clear_probability_ratio"])
def test_existing_pure_npo_does_not_train_on_retain(mode):
    model = TinyLM()
    before = model.scores.detach().clone()
    run = MMNPO(
        model,
        None,
        loader(0),
        loader(1),
        oracle_model=copy.deepcopy(model),
        objective_mode=mode,
        lr=0.01,
        num_epochs=1,
        weight_decay=0.0,
    )
    summary = run.train()
    torch.testing.assert_close(model.scores[1], before[1])
    assert summary["variant"] == "NPO"
    assert summary["retain_loss_weight"] == 0.0


def test_recipe_loads_frozen_vanilla_and_executes_rt(tmp_path, monkeypatch):
    cfg, _ = _compose_config(
        [
            "operation=unlearning",
            "modality=multimodal",
            "experiment=unlearn/multimodal/mllmu_npo_rt_qwen25vl3b",
            f"model.model_path={tmp_path / 'Vanilla'}",
            f"data.data_dir={tmp_path}",
            f"output_dir={tmp_path / 'run'}",
            "device=cpu",
            "require_cuda=false",
            "save_model=false",
            "+trainer.args.max_steps=2",
        ]
    )
    assert cfg.trainer.method_args.oracle_model_path == cfg.model.model_path
    assert cfg.trainer.method_args.beta == 0.4
    assert cfg.trainer.method_args.retain_loss_weight == 1.0
    assert cfg.data.training_source == "ft_data"
    assert cfg.data.batch_size * cfg.trainer.args.gradient_accumulation_steps == 4
    assert cfg.trainer.args.num_epochs == 4
    cfg.trainer.args.gradient_accumulation_steps = 1
    models = []

    def load(config, **kwargs):
        model = TinyLM()
        models.append((model, str(config.model_path)))
        return model, None

    import model.multimodal

    monkeypatch.setattr(model.multimodal, "get_mm_model", load)
    monkeypatch.setattr(
        mm_train, "_get_data_loaders", lambda *_: (loader(0), loader(1))
    )
    mm_train.main.__wrapped__(cfg)
    assert len(models) == 2
    assert models[0][1] == models[1][1] == cfg.model.model_path
    assert models[0][0].scores[0, 1] < 1.0
    assert models[0][0].scores[1, 1] > 1.0
    assert not models[1][0].scores.requires_grad
    summary = json.loads((tmp_path / "run/run_summary.json").read_text())
    assert summary["status"] == "completed"
    assert summary["train"]["variant"] == "NPO+RT"
    assert summary["train"]["optimizer_steps"] == 2


def test_packed_npo_keeps_original_microbatch_weighting_on_uneven_tail():
    model = TinyLM()
    run = MMNPO(
        model,
        None,
        loader(0, 13),
        loader(1, 13),
        oracle_model=copy.deepcopy(model),
        objective_mode="sequence_log_ratio",
        retain_loss_type="NLL",
        logical_microbatch_size=4,
    )
    with torch.no_grad():
        model.scores[0, 1] = 2.0
        model.scores[1, 1] = 0.2
    ids = torch.tensor([[i % 2, 1, 1, 1] for i in range(13)])
    labels = ids.clone()
    labels[:, 0] = -100
    labels[:7, 2:] = -100
    batch = dict(input_ids=ids, labels=labels)
    packed = run.compute_loss(model, batch) + run.compute_retain_loss(model, batch)
    run.logical_microbatch_size = None
    chunks = [
        dict(input_ids=ids[i : i + 4], labels=labels[i : i + 4])
        for i in range(0, 13, 4)
    ]
    expected = torch.stack(
        [
            run.compute_loss(model, part) + run.compute_retain_loss(model, part)
            for part in chunks
        ]
    ).mean()
    torch.testing.assert_close(packed, expected)
    actual_gradient = torch.autograd.grad(packed, model.scores, retain_graph=True)[0]
    expected_gradient = torch.autograd.grad(expected, model.scores)[0]
    torch.testing.assert_close(actual_gradient, expected_gradient)
