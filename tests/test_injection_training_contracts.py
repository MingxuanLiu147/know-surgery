"""Real, offline tiny-model checks for the five knowledge injection trainers."""

import copy
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM, TrainingArguments, set_seed

from data.collators import (
    DataCollatorForReFTDataset,
    DataCollatorForSupervisedDataset,
)
from trainer.inject.adalora import AdaLoRATrainer
from trainer.inject.base import InjectTrainer
from trainer.inject.dora import DoRATrainer
from trainer.inject.lora import LoRATrainer
from trainer.inject.loreft import LoReFTTrainer


METHODS = ["full_ft", "lora", "dora", "adalora", "loreft"]


@pytest.fixture(autouse=True)
def _single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _model():
    set_seed(42)
    return Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            attention_dropout=0.0,
            tie_word_embeddings=False,
        )
    )


def _examples():
    # Equal supervised lengths make full-batch and microbatch means comparable.
    return [
        {
            "input_ids": torch.tensor([2, prompt_id, 9, 5, 8]),
            "labels": torch.tensor([-100, -100, 9, 5, 8]),
            "prompt_length": 2,
        }
        for prompt_id in (3, 4)
    ]


def _trainer(method, model, tmp_path, *, microbatch=1, accumulation=2, steps=4):
    set_seed(42)  # Includes adapter/intervention initialization, not only the base.
    args = TrainingArguments(
        output_dir=str(tmp_path),
        use_cpu=True,
        per_device_train_batch_size=microbatch,
        gradient_accumulation_steps=accumulation,
        max_steps=steps,
        learning_rate=0.01,
        optim="sgd" if steps == 1 else "adamw_torch",
        lr_scheduler_type="constant",
        max_grad_norm=0.0,
        weight_decay=0.0,
        save_strategy="no",
        logging_strategy="no",
        report_to="none",
        disable_tqdm=True,
        remove_unused_columns=False,
        seed=42,
    )
    peft_args = {
        "lora_alpha": 4,
        "lora_dropout": 0.0,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
    }
    classes = {
        "full_ft": (InjectTrainer, {}),
        "lora": (LoRATrainer, {"r": 2, **peft_args}),
        "dora": (DoRATrainer, {"r": 2, **peft_args}),
        "adalora": (AdaLoRATrainer, {"init_r": 4, "target_r": 2, **peft_args}),
        "loreft": (LoReFTTrainer, {"layer": [0], "low_rank_dimension": 2}),
    }
    tokenizer = SimpleNamespace(pad_token_id=0)
    collator = (
        DataCollatorForReFTDataset(tokenizer)
        if method == "loreft"
        else DataCollatorForSupervisedDataset(tokenizer)
    )
    cls, method_args = classes[method]
    return cls(
        model=model,
        args=args,
        train_dataset=_examples(),
        data_collator=collator,
        **method_args,
    )


@pytest.mark.parametrize("method", METHODS)
def test_injection_trains_only_declared_parameters(method, tmp_path):
    trainer = _trainer(method, _model(), tmp_path)
    before = {
        name: value.detach().clone() for name, value in trainer.model.named_parameters()
    }
    trainable = {
        name for name, value in trainer.model.named_parameters() if value.requires_grad
    }
    assert trainable
    observed_gradients = set()

    def record_gradient(name, grad):
        assert torch.isfinite(grad).all(), name
        if torch.count_nonzero(grad):
            observed_gradients.add(name)

    hooks = [
        value.register_hook(lambda grad, name=name: record_gradient(name, grad))
        for name, value in trainer.model.named_parameters()
        if name in trainable
    ]
    batch = trainer.data_collator(_examples())
    trainer.model.eval()
    with torch.no_grad():
        initial_loss = trainer.compute_loss(trainer.model, batch).item()
    trainer.train()
    for hook in hooks:
        hook.remove()
    trainer.model.eval()
    with torch.no_grad():
        final_loss = trainer.compute_loss(trainer.model, batch).item()
    assert trainer.state.global_step == 4
    assert final_loss < initial_loss
    assert observed_gradients == trainable
    for name, value in trainer.model.named_parameters():
        if name in trainable:
            assert not torch.equal(value, before[name]), name
        else:
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)
    if method == "adalora":
        rank_pattern = trainer.model.base_model.peft_config["default"].rank_pattern
        assert len(rank_pattern) == 4
        assert sum(sum(mask) for mask in rank_pattern.values()) == 8


@pytest.mark.parametrize("method", METHODS)
def test_injection_accumulation_matches_equivalent_full_batch(method, tmp_path):
    base = _model()
    states = []
    for microbatch, accumulation in ((2, 1), (1, 2)):
        trainer = _trainer(
            method,
            copy.deepcopy(base),
            tmp_path / str(microbatch),
            microbatch=microbatch,
            accumulation=accumulation,
            steps=1,
        )
        trainer.train()
        states.append(
            {
                name: value.detach().clone()
                for name, value in trainer.model.named_parameters()
            }
        )
    assert states[0].keys() == states[1].keys()
    for name in states[0]:
        torch.testing.assert_close(
            states[0][name], states[1][name], atol=1e-7, rtol=1e-5
        )
