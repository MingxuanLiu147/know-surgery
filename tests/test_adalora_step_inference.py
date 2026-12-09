"""AdaLoRA's epoch schedule must use the Trainer's effective dataloader."""

from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM, TrainingArguments

from data.collators import DataCollatorForSupervisedDataset
from trainer.inject.adalora import AdaLoRATrainer


def _trainer(tmp_path, *, drop_last=False, epochs=1, max_steps=-1):
    model = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
        )
    )
    examples = [
        {
            "input_ids": torch.tensor([2, 3, 4]),
            "labels": torch.tensor([-100, 3, 4]),
        }
        for _ in range(10)
    ]
    args = TrainingArguments(
        output_dir=str(tmp_path),
        use_cpu=True,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=2,
        dataloader_drop_last=drop_last,
        num_train_epochs=epochs,
        max_steps=max_steps,
        report_to="none",
        disable_tqdm=True,
        remove_unused_columns=False,
    )
    return AdaLoRATrainer(
        model=model,
        args=args,
        train_dataset=examples,
        data_collator=DataCollatorForSupervisedDataset(SimpleNamespace(pad_token_id=0)),
        init_r=4,
        target_r=2,
        target_modules=["q_proj", "v_proj"],
    )


def _native_steps(trainer):
    return trainer.set_initial_training_values(
        trainer.args,
        trainer.get_train_dataloader(),
        trainer.get_total_train_batch_size(trainer.args),
    )[-1]


@pytest.mark.parametrize(
    "drop_last,epochs,expected", [(False, 1, 2), (True, 1, 1), (True, 1.5, 2)]
)
def test_epoch_schedule_matches_native_tail_handling(
    tmp_path, drop_last, epochs, expected
):
    trainer = _trainer(tmp_path, drop_last=drop_last, epochs=epochs)
    assert _native_steps(trainer) == expected
    assert trainer.model.peft_config["default"].total_step == expected


def test_schedule_uses_effective_batch_size_without_gpus(tmp_path):
    trainer = _trainer(tmp_path)
    # Trainer uses this larger batch in single-process DataParallel. Simulate
    # that established dataloader contract on CPU without starting GPU workers.
    trainer._train_batch_size = 8
    assert _native_steps(trainer) == 1
    assert trainer._get_total_training_steps() == 1


def test_explicit_max_steps_remains_authoritative(tmp_path):
    trainer = _trainer(tmp_path, drop_last=True, max_steps=7)
    assert _native_steps(trainer) == 7
    assert trainer.model.peft_config["default"].total_step == 7
