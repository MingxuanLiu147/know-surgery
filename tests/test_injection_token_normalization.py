"""Variable-length causal targets must not depend on microbatch or DDP splits."""

import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from transformers import TrainerCallback

from test_injection_training_contracts import METHODS, _model, _trainer


def _variable_examples():
    examples = []
    for index, length in enumerate((1, 9, 3, 5)):
        target = list(range(9, 9 + length))
        examples.append(
            {
                "input_ids": torch.tensor([2, 3 + index, *target]),
                "labels": torch.tensor([-100, -100, *target]),
                "prompt_length": 2,
            }
        )
    return examples


def _variable_trainer(method, path, microbatch, accumulation, examples, steps=1):
    trainer = _trainer(
        method,
        _model(),
        path,
        microbatch=microbatch,
        accumulation=accumulation,
        steps=steps,
    )
    # SGD exposes gradient magnitude differences that Adam can mask.
    trainer.args.optim = "sgd"
    trainer.train_dataset = examples
    return trainer


def _state(trainer):
    return {
        name: value.detach().cpu().clone()
        for name, value in trainer.model.named_parameters()
    }


def _assert_equal_state(left, right):
    assert left.keys() == right.keys()
    for key in left:
        torch.testing.assert_close(left[key], right[key], atol=1e-7, rtol=1e-5)


@pytest.fixture(autouse=True)
def _cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("method", METHODS)
def test_unequal_target_lengths_match_full_batch(method, tmp_path):
    examples = _variable_examples()[:2]
    states = []
    for microbatch, accumulation in ((2, 1), (1, 2)):
        trainer = _variable_trainer(
            method, tmp_path / str(microbatch), microbatch, accumulation, examples
        )
        trainer.train()
        states.append(_state(trainer))
    _assert_equal_state(*states)


@pytest.mark.parametrize("method", METHODS)
def test_final_partial_accumulation_matches_full_batch(method, tmp_path):
    examples = _variable_examples()[:3]
    states = []
    for microbatch, accumulation in ((2, 1), (1, 2)):
        trainer = _variable_trainer(
            method,
            tmp_path / str(microbatch),
            microbatch,
            accumulation,
            examples,
            steps=2,
        )
        trainer.train()
        assert trainer.state.global_step == 2
        states.append(_state(trainer))
    _assert_equal_state(*states)


def test_token_count_uses_shifted_labels_without_mutating_batch(tmp_path):
    examples = _variable_examples()[:2]
    examples[0]["labels"][0] = 2
    trainer = _variable_trainer("full_ft", tmp_path, 1, 2, examples)
    batches = [trainer.data_collator([example]) for example in examples]
    assert trainer._get_num_items_in_batch(batches, torch.device("cpu")) == 10
    assert batches[0]["labels"][0, 0] == 2


def test_adalora_single_batch_matches_peft_objective(tmp_path):
    trainer = _variable_trainer("adalora", tmp_path, 2, 1, _variable_examples()[:2])
    batch = trainer.data_collator(trainer.train_dataset)
    model_inputs = {
        key: batch[key] for key in ("input_ids", "attention_mask", "labels")
    }
    expected = trainer.model(**model_inputs).loss
    actual = trainer.compute_loss(trainer.model, batch)
    torch.testing.assert_close(actual, expected)


def test_adalora_evaluation_does_not_depend_on_training_accumulation(tmp_path):
    trainer = _variable_trainer("adalora", tmp_path, 1, 4, _variable_examples()[:2])
    trainer.eval_dataset = trainer.train_dataset
    trainer.model.eval()
    batch = trainer.data_collator(trainer.train_dataset)
    model_inputs = {
        key: batch[key] for key in ("input_ids", "attention_mask", "labels")
    }
    expected = trainer.model(**model_inputs).loss.item()
    # evaluate() is valid before training has created any accumulation window.
    assert trainer.evaluate()["eval_loss"] == pytest.approx(expected, rel=1e-6)
    # Also cover evaluation called inside training after a partial/full window.
    trainer.is_in_train = True
    for previous_window in (1, 2, 4):
        trainer.current_gradient_accumulation_steps = previous_window
        assert trainer.evaluate()["eval_loss"] == pytest.approx(expected, rel=1e-6)

    class CheckEvaluation(TrainerCallback):
        calls = 0

        def on_evaluate(self, args, state, control, model=None, metrics=None, **kwargs):
            with torch.no_grad():
                expected_loss = model(**model_inputs).loss.item()
            assert metrics["eval_loss"] == pytest.approx(expected_loss, rel=1e-6)
            self.calls += 1

    callback = CheckEvaluation()
    trainer.add_callback(callback)
    trainer.args.eval_on_start = True
    trainer.args.eval_strategy = "steps"
    trainer.args.eval_steps = 1
    trainer.train()
    assert callback.calls == 2


def _ddp_worker(rank, port, method, output):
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
    trainer = _variable_trainer(method, output, 1, 2, _variable_examples())
    trainer.train()
    if rank == 0:
        torch.save(_state(trainer), output / "ddp_state.pt")
    dist.destroy_process_group()


@pytest.mark.parametrize("method", ["full_ft", "adalora"])
def test_ddp_unequal_tokens_match_one_global_batch(method, tmp_path):
    trainer = _variable_trainer(method, tmp_path / "single", 4, 1, _variable_examples())
    trainer.train()
    expected = _state(trainer)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    output = tmp_path / "distributed"
    output.mkdir()
    mp.spawn(_ddp_worker, args=(port, method, output), nprocs=2, join=True)
    actual = torch.load(output / "ddp_state.pt", weights_only=True)
    _assert_equal_state(expected, actual)
