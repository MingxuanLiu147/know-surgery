"""Weighted causal objectives remain invariant to batching and distribution."""

import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.data import SequentialSampler

from test_injection_token_normalization import (
    _assert_equal_state,
    _state,
    _variable_examples,
    _variable_trainer,
)
from test_injection_training_contracts import METHODS
from trainer.inject.adalora import AdaLoRATrainer


@pytest.fixture(autouse=True)
def _single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _weighted_examples():
    examples = _variable_examples()
    for index, (example, weight) in enumerate(zip(examples, (0.25, 4.0, 0.5, 2.0))):
        example.update(sample_weight=weight, loss_group=index % 2)
    return examples


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("size,steps", [(2, 1), (3, 2)])
def test_weighted_updates_match_full_batch(method, size, steps, tmp_path):
    states = []
    for microbatch, accumulation in ((2, 1), (1, 2)):
        examples = _weighted_examples()[:size]
        if method == "loreft":
            # These fixtures have real question prefixes. LoReFT's QA-only
            # position contract rejects the NTP group marker (0); the varying
            # sample weights still exercise the same batching invariant.
            for example in examples:
                example["loss_group"] = 1
        trainer = _variable_trainer(
            method,
            tmp_path / str(microbatch),
            microbatch,
            accumulation,
            examples,
            steps=steps,
        )
        # Also exercise HF's default metadata column removal.
        trainer.args.remove_unused_columns = method != "loreft"
        trainer.train()
        states.append(_state(trainer))
    _assert_equal_state(*states)


@pytest.mark.parametrize("method", METHODS)
def test_unit_weights_preserve_original_objective(method, tmp_path):
    trainer = _variable_trainer(method, tmp_path, 2, 1, _variable_examples()[:2])
    batch = trainer.data_collator(trainer.train_dataset)
    expected = trainer.compute_loss(trainer.model, batch)
    batch["sample_weight"] = torch.ones(2)
    actual = trainer.compute_loss(trainer.model, batch)
    torch.testing.assert_close(actual, expected)


def test_weighted_loss_uses_weighted_token_denominator(tmp_path):
    trainer = _variable_trainer("full_ft", tmp_path, 2, 1, _weighted_examples()[:2])
    batch = trainer.data_collator(trainer.train_dataset)
    denominator = trainer._get_num_items_in_batch([batch], torch.device("cpu"))
    assert denominator.item() == pytest.approx(0.25 * 1 + 4 * 9)
    expected_sum = 0.0
    for example in trainer.train_dataset:
        single = trainer.data_collator([example])
        native = trainer.model(
            **{key: single[key] for key in ("input_ids", "attention_mask", "labels")}
        ).loss
        count = single["labels"][:, 1:].ne(-100).sum()
        expected_sum = expected_sum + native * count * example["sample_weight"]
    actual = trainer.compute_loss(trainer.model, batch, num_items_in_batch=denominator)
    torch.testing.assert_close(actual, expected_sum / denominator)


def test_collator_defaults_missing_weights_and_preserves_groups(tmp_path):
    examples = _weighted_examples()[:2]
    del examples[0]["sample_weight"]
    del examples[0]["loss_group"]
    trainer = _variable_trainer("full_ft", tmp_path, 2, 1, examples)
    batch = trainer.data_collator(examples)
    assert batch["sample_weight"].tolist() == [1.0, 4.0]
    assert batch["loss_group"].tolist() == [-1, 1]
    trainer.args.remove_unused_columns = True
    forwarded = next(iter(trainer.get_train_dataloader()))
    assert "sample_weight" in forwarded
    assert "loss_group" in forwarded


@pytest.mark.parametrize("weight", [-1.0, float("nan"), float("inf")])
def test_invalid_weights_fail_before_forward(weight, tmp_path):
    examples = _weighted_examples()[:1]
    examples[0]["sample_weight"] = weight
    trainer = _variable_trainer("full_ft", tmp_path, 1, 1, examples)
    batch = trainer.data_collator(examples)
    with pytest.raises(ValueError, match="finite and nonnegative"):
        trainer._get_num_items_in_batch([batch], torch.device("cpu"))


def test_zero_weight_microbatch_is_allowed_but_zero_window_is_not(tmp_path):
    examples = _weighted_examples()[:2]
    examples[0]["sample_weight"] = 0.0
    trainer = _variable_trainer("full_ft", tmp_path, 1, 2, examples)
    batches = [trainer.data_collator([example]) for example in examples]
    denominator = trainer._get_num_items_in_batch(batches, torch.device("cpu"))
    zero_loss = trainer.compute_loss(
        trainer.model, batches[0], num_items_in_batch=denominator
    )
    assert zero_loss.item() == 0
    zero_loss.backward()
    assert all(
        parameter.grad is None or torch.count_nonzero(parameter.grad) == 0
        for parameter in trainer.model.parameters()
    )
    with pytest.raises(ValueError, match="positive-weight target"):
        trainer.compute_loss(trainer.model, batches[0])


@pytest.mark.parametrize("method", ["full_ft", "adalora"])
def test_group_logs_sum_tokens_and_exclude_regularization_and_evaluation(
    method, tmp_path
):
    examples = _weighted_examples()[:2]
    trainer = _variable_trainer(method, tmp_path, 1, 2, examples)
    expected = []
    for example in examples:
        batch = trainer.data_collator([example])
        logits = trainer.model(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
        ).logits
        expected.append(
            torch.nn.functional.cross_entropy(
                logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                batch["labels"][:, 1:].reshape(-1),
                ignore_index=-100,
            ).item()
        )
    trainer.is_in_train = True
    trainer.model.train()
    for example in examples:
        trainer.compute_loss(trainer.model, trainer.data_collator([example]))
    assert not trainer._loss_group_totals.requires_grad
    before_eval = trainer._loss_group_totals.clone()
    trainer.model.eval()
    trainer.compute_loss(trainer.model, trainer.data_collator(examples))
    trainer.log({"eval_loss": 123.0})
    torch.testing.assert_close(trainer._loss_group_totals, before_eval)
    trainer.log({"loss": 456.0})
    record = trainer.state.log_history[-1]
    assert record["ntp_loss"] == pytest.approx(expected[0], rel=1e-6)
    assert record["qa_loss"] == pytest.approx(expected[1], rel=1e-6)
    assert record["ntp_supervised_tokens"] == 1
    assert record["qa_supervised_tokens"] == 9
    assert trainer._loss_group_totals is None
    trainer.log({"train_loss": 456.0})
    assert "qa_loss" not in trainer.state.log_history[-1]


def _weighted_ddp_worker(rank, port, method, output):
    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE="2",
        LOCAL_WORLD_SIZE="2",
        OMP_NUM_THREADS="1",
    )
    torch.set_num_threads(1)
    examples = _weighted_examples()
    examples[0]["sample_weight"] = 0.0
    examples[2]["sample_weight"] = 0.0
    trainer = _variable_trainer(method, output, 1, 2, examples)
    # Rank 0 receives examples 0 and 2: its weighted token count is zero.
    trainer._get_train_sampler = lambda train_dataset=None: SequentialSampler(examples)
    trainer.train()
    if rank == 0:
        torch.save(
            {"state": _state(trainer), "log": trainer.state.log_history[-1]},
            output / "weighted_ddp.pt",
        )
    dist.destroy_process_group()


@pytest.mark.parametrize("method", ["full_ft", "adalora"])
def test_ddp_weighted_updates_and_group_logs_match_global_batch(method, tmp_path):
    examples = _weighted_examples()
    examples[0]["sample_weight"] = 0.0
    examples[2]["sample_weight"] = 0.0
    trainer = _variable_trainer(method, tmp_path / "single", 4, 1, examples)
    trainer.train()
    expected = _state(trainer)
    expected_log = trainer.state.log_history[-1]
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    output = tmp_path / "distributed"
    output.mkdir()
    mp.spawn(_weighted_ddp_worker, args=(port, method, output), nprocs=2, join=True)
    actual = torch.load(output / "weighted_ddp.pt", weights_only=True)
    _assert_equal_state(expected, actual["state"])
    for key in ("ntp_loss", "qa_loss", "ntp_supervised_tokens", "qa_supervised_tokens"):
        assert actual["log"][key] == pytest.approx(expected_log[key], rel=1e-6)


@pytest.mark.parametrize(
    "name,value", [("tinit", -1), ("tfinal", -1), ("deltaT", 0), ("deltaT", 1.5)]
)
def test_adalora_rejects_invalid_schedule_values(name, value):
    with pytest.raises(ValueError, match=name):
        AdaLoRATrainer(**{name: value})
