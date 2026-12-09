"""Real CPU Transformer resume checks, including adaptive-rank training history."""

import copy
import json
import random

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import (
    Qwen2Config,
    Qwen2ForCausalLM,
    TrainerCallback,
    TrainingArguments,
    default_data_collator,
    set_seed,
)

from trainer.inject.adalora import AdaLoRATrainer
from trainer.inject.adalora_state import METADATA_FILE, TENSORS_FILE


class StopAt(TrainerCallback):
    def __init__(self, step):
        self.step = step

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == self.step:
            control.should_training_stop = True
        return control


class RecordingTrainer(AdaLoRATrainer):
    def __init__(self, *args, **kwargs):
        self.seen_batches = []
        super().__init__(*args, **kwargs)

    def compute_loss(self, model, inputs, *args, **kwargs):
        self.seen_batches.append(inputs["input_ids"][:, 1].tolist())
        return super().compute_loss(model, inputs, *args, **kwargs)


@pytest.fixture(autouse=True)
def one_cpu_thread():
    assert not torch.cuda.is_initialized()
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)
    assert not torch.cuda.is_initialized()


def make_trainer(path, *, stop_at=None, method=None, training=None, example_count=40):
    set_seed(123)
    model = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            attention_dropout=0.1,
            use_cache=False,
        )
    )
    examples = [
        {
            "input_ids": torch.tensor([2, index + 3, 25, 28 + index % 5, 1]),
            "attention_mask": torch.ones(5, dtype=torch.long),
            "labels": torch.tensor([-100, -100, 25, 28 + index % 5, 1]),
        }
        for index in range(example_count)
    ]
    settings = dict(
        output_dir=str(path),
        use_cpu=True,
        max_steps=8,
        num_train_epochs=3,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=2,
        learning_rate=0.01,
        warmup_steps=1,
        lr_scheduler_type="linear",
        optim="adamw_torch",
        weight_decay=0.0,
        seed=42,
        data_seed=97,
        save_strategy="steps",
        save_steps=1,
        logging_strategy="no",
        report_to="none",
        disable_tqdm=True,
        remove_unused_columns=False,
        dataloader_num_workers=0,
    )
    settings.update(training or {})
    adapter = dict(
        init_r=4,
        target_r=2,
        lora_alpha=4,
        lora_dropout=0.2,
        tinit=2,
        tfinal=2,
        deltaT=1,
        orth_reg_weight=0.5,
        target_modules=["q_proj", "v_proj"],
    )
    adapter.update(method or {})
    trainer = RecordingTrainer(
        model=model,
        args=TrainingArguments(**settings),
        train_dataset=examples,
        data_collator=default_data_collator,
        **adapter,
    )
    if stop_at is not None:
        trainer.add_callback(StopAt(stop_at))
    return trainer


def assert_same(left, right):
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_same(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            assert_same(a, b)
    else:
        assert left == right


@pytest.mark.parametrize("stop_at,example_count", [(1, 40), (4, 40), (7, 40), (7, 30)])
def test_resume_matches_uninterrupted_before_after_pruning_and_final_phase(
    tmp_path, stop_at, example_count
):
    uninterrupted = make_trainer(tmp_path / "full", example_count=example_count)
    uninterrupted.train()
    expected_rng = torch.get_rng_state().clone()
    expected_python_rng = random.getstate()
    expected_numpy_rng = np.random.get_state()
    interrupted = make_trainer(
        tmp_path / "split", stop_at=stop_at, example_count=example_count
    )
    interrupted.train()
    checkpoint = tmp_path / "split" / f"checkpoint-{stop_at}"
    metadata = json.loads((checkpoint / METADATA_FILE).read_text())
    full_rank = load_file(checkpoint / TENSORS_FILE)
    inference = load_file(checkpoint / "adapter_model.safetensors")
    assert metadata["global_step"] == stop_at
    assert any("ranknum" in name for name in full_rank)
    assert all(
        p.shape[0] == 4
        for name, p in full_rank.items()
        if name.startswith("parameter::") and "lora_A" in name
    )
    if stop_at == 1:
        assert metadata["rank_pattern"] is None
        assert metadata["exp_avg_ipt"]
    else:
        assert metadata["rank_pattern"]
        assert sum(p.numel() for p in inference.values()) < sum(
            p.numel() for name, p in full_rank.items() if name.startswith("parameter::")
        )
    if stop_at == 7:
        assert (
            metadata["exp_avg_ipt"] == []
        )  # Official allocator reset at finalization.

    resumed = make_trainer(tmp_path / "resumed", example_count=example_count)
    resumed.create_optimizer_and_scheduler(num_training_steps=8)
    parameter_ids = [
        id(p) for group in resumed.optimizer.param_groups for p in group["params"]
    ]
    # Resume must restore RNG after loading, despite intervening random use.
    torch.rand(19)
    random.random()
    np.random.rand(7)
    resumed.train(resume_from_checkpoint=str(checkpoint))
    assert resumed._adalora_resume_loaded == {
        "global_step": stop_at,
        "parameter_objects_preserved": True,
    }
    assert parameter_ids == [
        id(p) for group in resumed.optimizer.param_groups for p in group["params"]
    ]
    assert resumed.state.global_step == uninterrupted.state.global_step == 8
    assert resumed.state.epoch == uninterrupted.state.epoch
    assert resumed.seen_batches == uninterrupted.seen_batches[stop_at * 2 :]
    assert_same(uninterrupted.model.state_dict(), resumed.model.state_dict())
    assert_same(uninterrupted.optimizer.state_dict(), resumed.optimizer.state_dict())
    assert_same(
        uninterrupted.lr_scheduler.state_dict(), resumed.lr_scheduler.state_dict()
    )
    for group in ("ipt", "exp_avg_ipt", "exp_avg_unc"):
        assert_same(
            getattr(uninterrupted.model.base_model.rankallocator, group),
            getattr(resumed.model.base_model.rankallocator, group),
        )
    assert (
        uninterrupted.model.peft_config["default"].rank_pattern
        == resumed.model.peft_config["default"].rank_pattern
    )
    assert_same(expected_rng, torch.get_rng_state())
    assert expected_python_rng == random.getstate()
    actual_numpy_rng = np.random.get_state()
    assert expected_numpy_rng[0] == actual_numpy_rng[0]
    np.testing.assert_array_equal(expected_numpy_rng[1], actual_numpy_rng[1])
    assert expected_numpy_rng[2:] == actual_numpy_rng[2:]
    # History at a resumed, still-budgeting step must also match before its final reset.
    if stop_at < 5:
        expected = load_file(tmp_path / "full" / "checkpoint-5" / TENSORS_FILE)
        actual = load_file(tmp_path / "resumed" / "checkpoint-5" / TENSORS_FILE)
        assert_same(expected, actual)


@pytest.fixture
def saved_checkpoint(tmp_path):
    trainer = make_trainer(tmp_path / "source", stop_at=4)
    trainer.train()
    return tmp_path / "source" / "checkpoint-4"


@pytest.mark.parametrize(
    "filename",
    [
        METADATA_FILE,
        TENSORS_FILE,
        "optimizer.pt",
        "scheduler.pt",
        "rng_state.pth",
        "trainer_state.json",
    ],
)
def test_resume_rejects_incomplete_checkpoint_without_mutation(
    tmp_path, saved_checkpoint, filename
):
    (saved_checkpoint / filename).unlink()
    trainer = make_trainer(tmp_path / "resumed")
    before = copy.deepcopy(trainer.model.state_dict())
    with pytest.raises(ValueError, match="Incomplete AdaLoRA"):
        trainer.train(resume_from_checkpoint=str(saved_checkpoint))
    assert_same(before, trainer.model.state_dict())


def test_resume_rejects_native_later_epoch_skip_mismatch(tmp_path):
    trainer = make_trainer(tmp_path / "source", stop_at=7, example_count=20)
    trainer.train()
    checkpoint = tmp_path / "source" / "checkpoint-7"
    resumed = make_trainer(tmp_path / "resumed", example_count=20)
    with pytest.raises(ValueError, match="inside a later epoch"):
        resumed.train(resume_from_checkpoint=str(checkpoint))


@pytest.mark.parametrize(
    "method,training",
    [
        ({"lora_alpha": 8}, {}),
        ({"orth_reg_weight": 0.2}, {}),
        ({"tinit": 1}, {}),
        ({"target_r": 1}, {}),
        ({}, {"max_steps": 9}),
        ({}, {"learning_rate": 0.02}),
        ({}, {"gradient_accumulation_steps": 1, "per_device_train_batch_size": 4}),
        ({}, {"data_seed": 11}),
    ],
)
def test_resume_rejects_changed_method_or_training_protocol(
    tmp_path, saved_checkpoint, method, training
):
    trainer = make_trainer(tmp_path / "resumed", method=method, training=training)
    with pytest.raises(ValueError, match="configuration or schedule|training settings"):
        trainer.train(resume_from_checkpoint=str(saved_checkpoint))


@pytest.mark.parametrize(
    "corruption", ["history", "step", "rank_pattern", "tensor_shape", "tensor_dtype"]
)
def test_resume_validates_state_before_copying(tmp_path, saved_checkpoint, corruption):
    metadata_path = saved_checkpoint / METADATA_FILE
    metadata = json.loads(metadata_path.read_text())
    if corruption == "history":
        metadata["exp_avg_ipt"] = []
    elif corruption == "step":
        metadata["global_step"] += 1
    elif corruption == "rank_pattern":
        metadata["rank_pattern"] = None
    else:
        tensors = load_file(saved_checkpoint / TENSORS_FILE)
        name = next(
            name
            for name in tensors
            if name.startswith("parameter::") and "lora_B" in name
        )
        tensors[name] = (
            tensors[name][:-1]
            if corruption == "tensor_shape"
            else tensors[name].to(torch.bfloat16)
        )
        save_file(
            tensors,
            str(saved_checkpoint / TENSORS_FILE),
            metadata={"global_step": str(metadata["global_step"])},
        )
    metadata_path.write_text(json.dumps(metadata))
    trainer = make_trainer(tmp_path / "resumed")
    before = copy.deepcopy(trainer.model.state_dict())
    with pytest.raises(ValueError, match="AdaLoRA"):
        trainer.train(resume_from_checkpoint=str(saved_checkpoint))
    assert_same(before, trainer.model.state_dict())
