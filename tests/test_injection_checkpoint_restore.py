"""Inference checkpoint restoration with tiny local models, no model downloads."""

import copy
import json

import pytest
import torch
from omegaconf import OmegaConf
from safetensors.torch import load_file
from transformers import Qwen2Config, Qwen2ForCausalLM

from model.checkpoint import load_checkpoint


def tiny_base(dtype):
    torch.manual_seed(41)
    return Qwen2ForCausalLM(
        Qwen2Config(
            hidden_size=24,
            intermediate_size=48,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            vocab_size=32,
            pad_token_id=0,
            eos_token_id=2,
        )
    ).to(dtype)


def patch_base_loader(monkeypatch, base):
    def load(_):
        return copy.deepcopy(base), object()

    monkeypatch.setattr("model.get_model", load)


def model_config(path, dtype):
    return OmegaConf.create(
        {
            "model_args": {
                "pretrained_model_name_or_path": str(path),
                "torch_dtype": str(dtype).split(".")[-1],
            },
            "tokenizer_args": {"pretrained_model_name_or_path": "tiny-base"},
        }
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_loreft_restore_preserves_dtype_logits_and_cpu_load(
    tmp_path, monkeypatch, dtype
):
    pyreft = pytest.importorskip("pyreft")
    base = tiny_base(dtype)
    patch_base_loader(monkeypatch, base)
    model = pyreft.get_reft_model(
        copy.deepcopy(base),
        pyreft.ReftConfig(
            representations=[
                {
                    "layer": layer,
                    "component": "block_output",
                    "low_rank_dimension": 3,
                    "intervention": pyreft.LoreftIntervention(
                        embed_dim=24, low_rank_dimension=3, dtype=dtype
                    ),
                }
                for layer in [0, 1]
            ]
        ),
    )
    model.eval()
    inputs = {"input_ids": torch.tensor([[4, 5, 6], [7, 8, 9]])}
    locations = {"sources->base": (None, [[[1], [1]], [[1], [1]]])}
    with torch.no_grad():
        _, expected = model(base=inputs, unit_locations=locations, use_cache=False)
    model.save(str(tmp_path), include_model=False)
    (tmp_path / "inject_artifact.json").write_text(
        json.dumps({"method": "loreft", "base_model_name_or_path": "tiny-base"})
    )
    original_load = torch.load
    loads = []

    def load_weights(path, **kwargs):
        loads.append(kwargs)
        return original_load(path, **kwargs)

    monkeypatch.setattr(torch, "load", load_weights)
    restored, _ = load_checkpoint(model_config(tmp_path, dtype))
    restored.eval()
    assert len(loads) == 2
    assert all(v == {"map_location": "cpu", "weights_only": True} for v in loads)
    for intervention in restored.interventions.values():
        assert intervention.learned_source.weight.dtype == dtype
        assert intervention.learned_source.weight.device.type == "cpu"
    with torch.no_grad():
        _, actual = restored(base=inputs, unit_locations=locations, use_cache=False)
    torch.testing.assert_close(actual.logits, expected.logits, rtol=1e-5, atol=1e-6)


def test_adalora_restores_fp32_weights_and_unregularized_loss(tmp_path, monkeypatch):
    peft = pytest.importorskip("peft")
    from peft import get_peft_model_state_dict

    base = tiny_base(torch.bfloat16)
    base.config._name_or_path = "tiny-base"
    base.name_or_path = "tiny-base"
    patch_base_loader(monkeypatch, base)
    model = peft.get_peft_model(
        copy.deepcopy(base),
        peft.AdaLoraConfig(
            task_type="CAUSAL_LM",
            init_r=4,
            target_r=2,
            total_step=10,
            target_modules=["q_proj", "v_proj"],
            lora_alpha=4,
            lora_dropout=0.0,
        ),
    )
    rank_pattern = {}
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "lora_" in name:
                parameter.uniform_(-0.17, 0.17)
            if "lora_E" in name:
                parameter[1::2] = 0
                rank_pattern[name.removeprefix("base_model.model.")] = [
                    True,
                    False,
                    True,
                    False,
                ]
    model.peft_config["default"].rank_pattern = rank_pattern
    model.eval()
    inputs = {"input_ids": torch.tensor([[4, 5, 6], [7, 8, 9]])}
    with torch.no_grad():
        expected = model(**inputs).logits
    model.save_pretrained(str(tmp_path))
    saved = load_file(tmp_path / "adapter_model.safetensors")
    restored, _ = load_checkpoint(model_config(tmp_path, torch.bfloat16))
    restored.eval()
    state = get_peft_model_state_dict(restored)
    assert saved.keys() == state.keys()
    for key in saved:
        torch.testing.assert_close(state[key], saved[key], rtol=0, atol=0)
    with torch.no_grad():
        actual = restored(**inputs, labels=inputs["input_ids"])
    torch.testing.assert_close(actual.logits, expected, rtol=1e-5, atol=1e-6)
    expected_loss = torch.nn.functional.cross_entropy(
        actual.logits[:, :-1].float().reshape(-1, actual.logits.shape[-1]),
        inputs["input_ids"][:, 1:].reshape(-1),
    )
    torch.testing.assert_close(actual.loss, expected_loss)
