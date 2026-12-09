"""Offline CPU regression checks for LoReFT's trainable parameter precision."""

import copy
import json
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM, TrainingArguments

from data.collators import DataCollatorForReFTDataset
from model.checkpoint import _load_loreft_checkpoint
from model.reft_positions import get_loreft_position_config
from trainer.inject.loreft import LoReFTTrainer


pytest.importorskip("pyreft")


@pytest.fixture(autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def tiny_base(dtype):
    torch.manual_seed(42)
    return Qwen2ForCausalLM(
        Qwen2Config(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            vocab_size=32,
            pad_token_id=0,
            eos_token_id=2,
            attention_dropout=0.0,
        )
    ).to(dtype)


def make_trainer(base, output, **kwargs):
    return LoReFTTrainer(
        model=base,
        layer=[0, 1],
        low_rank_dimension=3,
        args=TrainingArguments(
            output_dir=str(output),
            use_cpu=True,
            learning_rate=0.01,
            weight_decay=0.0,
            report_to="none",
            remove_unused_columns=False,
        ),
        **kwargs,
    )


def training_batch():
    return DataCollatorForReFTDataset(
        SimpleNamespace(pad_token_id=0), padding_side="left", num_interventions=2
    )(
        [
            {
                "input_ids": torch.tensor([4, 5, 6, 7]),
                "labels": torch.tensor([-100, -100, 6, 7]),
                "prompt_length": 2,
            },
            {
                "input_ids": torch.tensor([8, 9, 10]),
                "labels": torch.tensor([-100, 9, 10]),
                "prompt_length": 1,
            },
        ]
    )


def logits(model, batch):
    with torch.no_grad():
        _, outputs = model(
            base={key: batch[key] for key in ("input_ids", "attention_mask")},
            unit_locations=batch["unit_locations"],
            use_cache=False,
        )
    return outputs.logits


def update(trainer, batch):
    trainer.optimizer.zero_grad()
    loss = trainer.compute_loss(trainer.model, batch)
    assert torch.isfinite(loss)
    loss.backward()
    trainer.optimizer.step()
    return loss


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fp32_trainable_parameters_and_adam_with_low_precision_base(tmp_path, dtype):
    trainer = make_trainer(tiny_base(dtype), tmp_path, intervene_on_prompt=True)
    batch = training_batch()
    base_before = copy.deepcopy(trainer.model.model.state_dict())
    parameters = dict(trainer.model.named_parameters())
    assert len(parameters) == 6
    assert all(value.dtype == torch.float32 for value in parameters.values())
    assert all(not value.requires_grad for value in trainer.model.model.parameters())
    assert next(trainer.model.model.parameters()).dtype == dtype
    trainer.create_optimizer()
    optimizer_parameters = [
        p for group in trainer.optimizer.param_groups for p in group["params"]
    ]
    assert {id(p) for p in optimizer_parameters} == {id(p) for p in parameters.values()}
    before = {name: value.detach().clone() for name, value in parameters.items()}
    projection_dtypes = []
    hooks = [
        intervention.learned_source.register_forward_hook(
            lambda _module, args, output: projection_dtypes.append(
                (args[0].dtype, output.dtype)
            )
        )
        for intervention in trainer.model.interventions.values()
    ]
    # A normal inference-style call must work without an outer autocast context.
    plain_loss = trainer.compute_loss(trainer.model, batch)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        mixed_loss = trainer.compute_loss(trainer.model, batch)
    for hook in hooks:
        hook.remove()
    assert projection_dtypes
    assert set(projection_dtypes) == {(torch.float32, torch.float32)}
    assert torch.isfinite(plain_loss) and torch.isfinite(mixed_loss)
    mixed_loss.backward()
    for value in parameters.values():
        assert value.grad is not None and value.grad.dtype == torch.float32
        assert torch.isfinite(value.grad).all() and value.grad.count_nonzero() > 0
    trainer.optimizer.step()
    for name, value in parameters.items():
        assert not torch.equal(value, before[name]), name
        state = trainer.optimizer.state[value]
        assert state["exp_avg"].dtype == state["exp_avg_sq"].dtype == torch.float32
    for name, value in trainer.model.model.state_dict().items():
        torch.testing.assert_close(value, base_before[name], rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_new_precision_roundtrip_preserves_logits_without_autocast(tmp_path, dtype):
    base = tiny_base(dtype)
    pristine = copy.deepcopy(base)
    trainer = make_trainer(base, tmp_path)
    trainer.create_optimizer()
    batch = training_batch()
    update(trainer, batch)
    trainer.model.eval()
    expected = logits(trainer.model, batch)
    trainer.save_model(str(tmp_path))
    metadata = json.loads((tmp_path / "loreft_config.json").read_text())
    assert metadata["precision_policy"] == "fp32_intervention"
    assert metadata["trainable_parameter_dtypes"] == ["torch.float32"]
    restored = _load_loreft_checkpoint(tmp_path, pristine)
    restored.eval()
    assert all(
        value.dtype == torch.float32
        for value in restored.parameters()
        if value.requires_grad
    )
    torch.testing.assert_close(logits(restored, batch), expected, rtol=0, atol=0)


def test_legacy_bf16_checkpoint_keeps_original_precision_and_outputs(tmp_path):
    base = tiny_base(torch.bfloat16)
    pristine = copy.deepcopy(base)
    trainer = make_trainer(base, tmp_path, trainable_dtype="model")
    batch = training_batch()
    trainer.model.eval()
    expected = logits(trainer.model, batch)
    trainer.save_model(str(tmp_path))
    metadata = json.loads((tmp_path / "loreft_config.json").read_text())
    assert metadata["precision_policy"] == "legacy_model_dtype"
    # Old artifacts have neither precision policy nor the new position fields.
    for key in (
        "precision_policy",
        "trainable_dtype",
        "trainable_parameter_dtypes",
        "position_contract_version",
        "last_k_prompt_tokens",
        "allow_legacy_ntp",
    ):
        metadata.pop(key)
    metadata["position"] = "last_prompt_token"
    (tmp_path / "loreft_config.json").write_text(json.dumps(metadata))
    restored = _load_loreft_checkpoint(tmp_path, pristine)
    restored.eval()
    assert get_loreft_position_config(restored) == {
        "last_k_prompt_tokens": 1,
        "allow_legacy_ntp": True,
    }
    assert all(
        item.learned_source.weight.dtype == torch.bfloat16
        for item in restored.interventions.values()
    )
    torch.testing.assert_close(logits(restored, batch), expected, rtol=0, atol=0)


def test_fp32_raw_state_and_adam_restore_preserve_next_update(tmp_path):
    pristine = tiny_base(torch.bfloat16)
    first = make_trainer(copy.deepcopy(pristine), tmp_path / "first")
    first.create_optimizer()
    batch = training_batch()
    update(first, batch)
    raw_state = {
        key: copy.deepcopy(torch.nn.Module.state_dict(value))
        for key, value in first.model.interventions.items()
    }
    optimizer_state = copy.deepcopy(first.optimizer.state_dict())
    resumed = make_trainer(copy.deepcopy(pristine), tmp_path / "resumed")
    resumed.create_optimizer()
    parameter_ids = {
        name: id(value) for name, value in resumed.model.named_parameters()
    }
    for key, intervention in resumed.model.interventions.items():
        torch.nn.Module.load_state_dict(intervention, raw_state[key], strict=True)
    resumed.optimizer.load_state_dict(optimizer_state)
    assert parameter_ids == {
        name: id(value) for name, value in resumed.model.named_parameters()
    }
    update(first, batch)
    update(resumed, batch)
    for (_, expected), (_, actual) in zip(
        first.model.named_parameters(), resumed.model.named_parameters(), strict=True
    ):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        logits(resumed.model, batch), logits(first.model, batch), rtol=0, atol=0
    )


def test_precision_metadata_cannot_silently_promote_old_checkpoint(tmp_path):
    trainer = make_trainer(tiny_base(torch.bfloat16), tmp_path, trainable_dtype="model")
    trainer.save_model(str(tmp_path))
    path = tmp_path / "loreft_config.json"
    metadata = json.loads(path.read_text())
    metadata["precision_policy"] = "fp32_intervention"
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="does not match checkpoint tensors"):
        _load_loreft_checkpoint(tmp_path, tiny_base(torch.bfloat16))


def test_loreft_weighted_loss_computes_causal_cross_entropy_once(tmp_path, monkeypatch):
    # Mixed NTP/QA loss remains available only through the explicit legacy path.
    trainer = make_trainer(tiny_base(torch.bfloat16), tmp_path, allow_legacy_ntp=True)
    batch = training_batch()
    batch["sample_weight"] = torch.tensor([0.2, 1.7])
    batch["loss_group"] = torch.tensor([0, 1])
    cross_entropy = torch.nn.functional.cross_entropy
    calls = []

    def count_cross_entropy(*args, **kwargs):
        calls.append(None)
        return cross_entropy(*args, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "cross_entropy", count_cross_entropy)
    loss, outputs = trainer.compute_loss(trainer.model, batch, return_outputs=True)
    assert len(calls) == 1
    targets = batch["labels"][:, 1:]
    per_token = cross_entropy(
        outputs.logits[:, :-1].float().reshape(-1, outputs.logits.shape[-1]),
        targets.reshape(-1),
        reduction="none",
    ).reshape_as(targets)
    weighted_sum = (per_token * batch["sample_weight"][:, None]).sum()
    weighted_count = (targets.ne(-100) * batch["sample_weight"][:, None]).sum()
    torch.testing.assert_close(loss, weighted_sum / weighted_count)
    assert outputs.loss is loss


def test_loreft_rejects_unsupported_gradient_checkpointing_before_wrapping(tmp_path):
    model = tiny_base(torch.float32)
    with pytest.raises(ValueError, match="PyReFT dynamic hooks do not support"):
        LoReFTTrainer(
            model=model,
            layer=[0],
            args=TrainingArguments(
                output_dir=str(tmp_path),
                use_cpu=True,
                gradient_checkpointing=True,
                gradient_checkpointing_kwargs={"use_reentrant": False},
                report_to="none",
            ),
        )
    assert all(parameter.requires_grad for parameter in model.parameters())


def test_loreft_rejects_non_prompt_intervention_before_wrapping(tmp_path):
    model = tiny_base(torch.float32)
    with pytest.raises(ValueError, match="intervene_on_prompt=true"):
        make_trainer(model, tmp_path, intervene_on_prompt=False)
    assert all(parameter.requires_grad for parameter in model.parameters())
