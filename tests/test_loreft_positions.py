"""CPU checks for LoReFT's shared prompt-prefix position contract."""

import copy
import json
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM, TrainingArguments

from data.collators import DataCollatorForReFTDataset
from evals.inject import InjectAccuracyEvaluator, InjectEvaluator
from evals.wikidyk import WikiDYKEvaluator
from model.checkpoint import _load_loreft_checkpoint
from model.reft_positions import (
    build_loreft_unit_locations,
    get_loreft_position_config,
    loreft_position_config,
    position_config_from_metadata,
)
from surgery import _compose_config
from trainer.inject.loreft import LoReFTTrainer


def examples():
    return [
        {
            # Token 0 is real here even though it is also the padding ID.
            "input_ids": torch.tensor([3, 0, 5, 6, 7, 2]),
            "labels": torch.tensor([-100, -100, -100, -100, 7, 2]),
            "prompt_length": 4,
            "loss_group": 1,
        },
        {
            "input_ids": torch.tensor([8, 9, 10, 11, 12, 13, 14, 2]),
            "labels": torch.tensor([-100] * 5 + [13, 14, 2]),
            "prompt_length": 5,
            "loss_group": 1,
        },
    ]


def collator(*, padding_side="left", k=4, legacy=False):
    return DataCollatorForReFTDataset(
        SimpleNamespace(pad_token_id=0),
        padding_side=padding_side,
        num_interventions=2,
        last_k_prompt_tokens=k,
        allow_legacy_ntp=legacy,
    )


@pytest.mark.parametrize("padding_side", ["left", "right"])
def test_last_k_selects_real_prompt_tokens_and_never_answer_or_padding(padding_side):
    batch = collator(padding_side=padding_side)(examples())
    locations = batch["unit_locations"]["sources->base"][1]
    assert len(locations) == 2
    for layer in locations:
        assert len(layer) == 2
        for row, indices in enumerate(layer):
            assert len(indices) == len(set(indices)) == 4
            assert batch["attention_mask"][row, indices].all()
            assert batch["labels"][row, indices].eq(-100).all()
            expected = [[3, 0, 5, 6], [9, 10, 11, 12]][row]
            assert batch["input_ids"][row, indices].tolist() == expected
    assert locations[0] == locations[1]


def test_short_prompt_rejects_instead_of_repeating_or_shrinking_positions():
    rows = examples()
    rows[0]["prompt_length"] = 3
    with pytest.raises(ValueError, match="fewer than last_k_prompt_tokens=4"):
        collator()(rows)


@pytest.mark.parametrize("prompt_length", [None, 9, 6])
def test_missing_out_of_bounds_or_answer_including_prompt_length_is_rejected(
    prompt_length,
):
    row = examples()[0]
    if prompt_length is None:
        row.pop("prompt_length")
        message = "requires attention_mask and unpadded prompt_length"
    else:
        row["prompt_length"] = prompt_length
        message = "exceeds" if prompt_length == 9 else "supervised answer tokens"
    with pytest.raises(ValueError, match=message):
        collator()([row])


def test_ntp_requires_explicit_legacy_but_one_token_qa_is_valid():
    row = {
        "input_ids": torch.tensor([3, 4, 5]),
        "labels": torch.tensor([-100, 4, 5]),
        "prompt_length": 1,
        "loss_group": 0,
    }
    with pytest.raises(ValueError, match="pure NTP rows"):
        collator(k=1)([row])
    expected = {"sources->base": (None, [[[0]], [[0]]])}
    assert collator(k=1, legacy=True)([row])["unit_locations"] == expected
    row["loss_group"] = 1
    assert collator(k=1)([row])["unit_locations"] == expected
    row.pop("loss_group")
    assert collator(k=1)([row])["unit_locations"] == expected


@pytest.mark.parametrize("k", [0, -1, 1.5, True])
def test_invalid_k_is_rejected(k):
    with pytest.raises(ValueError, match="positive integer"):
        loreft_position_config(k)


def test_metadata_legacy_default_and_new_contract_validation():
    assert position_config_from_metadata({}) == loreft_position_config(1, True)
    assert position_config_from_metadata({"position": "last_prompt_token"}) == (
        loreft_position_config(1, True)
    )
    metadata = {
        "position": "last_k_prompt_tokens",
        "position_contract_version": 1,
        "last_k_prompt_tokens": 4,
        "allow_legacy_ntp": False,
    }
    assert position_config_from_metadata(metadata) == loreft_position_config(4)
    with pytest.raises(ValueError, match="conflicts"):
        position_config_from_metadata({**metadata, "position": "last_prompt_token"})
    with pytest.raises(ValueError, match="only with"):
        position_config_from_metadata({**metadata, "allow_legacy_ntp": True})
    with pytest.raises(ValueError, match="version"):
        position_config_from_metadata({**metadata, "position_contract_version": 2})


def test_provided_attention_mask_maps_preexisting_padding_without_using_token_ids():
    positions = build_loreft_unit_locations(
        [[0, 1, 1, 1, 1, 1, 0]],
        [3],
        1,
        last_k_prompt_tokens=2,
        labels=[[-100, -100, -100, -100, 7, 2, -100]],
    )
    assert positions == {"sources->base": (None, [[[2, 3]]])}


@pytest.fixture
def tiny_base():
    pytest.importorskip("pyreft")
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    model = Qwen2ForCausalLM(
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
    ).to(torch.bfloat16)
    yield model
    torch.set_num_threads(previous)


def trainer_for(model, output_dir, **kwargs):
    return LoReFTTrainer(
        model=model,
        layer=[0, 1],
        low_rank_dimension=3,
        last_k_prompt_tokens=4,
        args=TrainingArguments(
            output_dir=str(output_dir),
            use_cpu=True,
            learning_rate=0.01,
            report_to="none",
            remove_unused_columns=False,
        ),
        **kwargs,
    )


def test_trainer_rejects_collator_mismatch_before_wrapping(tiny_base, tmp_path):
    with pytest.raises(ValueError, match="trainer and collator"):
        trainer_for(tiny_base, tmp_path, data_collator=collator(k=1))
    assert all(parameter.requires_grad for parameter in tiny_base.parameters())


@pytest.mark.parametrize("bad_indices", [[4, 5, 6, 7], [2, 2, 4, 5]])
def test_trainer_rejects_external_answer_or_duplicate_locations(
    tiny_base, tmp_path, bad_indices
):
    trainer = trainer_for(tiny_base, tmp_path)
    batch = collator()(examples())
    batch["unit_locations"]["sources->base"][1][0][0] = bad_indices
    with pytest.raises(ValueError, match="unit_locations disagree"):
        trainer.compute_loss(trainer.model, batch)


def test_gpu_dataloader_pin_memory_container_conversion_preserves_locations(
    tiny_base, tmp_path
):
    from torch.utils.data._utils.pin_memory import pin_memory

    trainer = trainer_for(tiny_base, tmp_path, data_collator=collator())
    batch = collator()(examples())
    # These locations contain only Python scalars, so the actual pin-memory
    # traversal can be exercised on CPU without allocating CUDA memory.
    batch["unit_locations"] = pin_memory(batch["unit_locations"])
    assert isinstance(batch["unit_locations"]["sources->base"], list)
    loss = trainer.compute_loss(trainer.model, batch)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None for p in trainer.model.parameters())


def test_real_multitoken_forward_update_save_load_and_generation(tiny_base, tmp_path):
    pristine = copy.deepcopy(tiny_base)
    trainer = trainer_for(tiny_base, tmp_path, data_collator=collator())
    trainer.create_optimizer()
    base_before = copy.deepcopy(trainer.model.model.state_dict())
    learned_before = {
        name: value.detach().clone() for name, value in trainer.model.named_parameters()
    }
    seen_shapes = []
    hooks = [
        module.register_forward_pre_hook(
            lambda _module, args: seen_shapes.append(tuple(args[0].shape))
        )
        for module in trainer.model.interventions.values()
    ]
    batch = trainer.data_collator(examples())
    loss = trainer.compute_loss(trainer.model, batch)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(
        value.grad is not None and torch.isfinite(value.grad).all()
        for value in trainer.model.parameters()
        if value.requires_grad
    )
    trainer.optimizer.step()
    for hook in hooks:
        hook.remove()
    assert seen_shapes == [(2, 4, 16), (2, 4, 16)]
    assert any(
        not torch.equal(learned_before[name], value)
        for name, value in trainer.model.named_parameters()
    )
    for name, value in trainer.model.model.state_dict().items():
        torch.testing.assert_close(value, base_before[name], rtol=0, atol=0)

    trainer.model.eval()
    trainer.save_model(str(tmp_path))
    metadata = json.loads((tmp_path / "loreft_config.json").read_text())
    assert metadata["position_contract_version"] == 1
    assert metadata["last_k_prompt_tokens"] == 4
    assert metadata["allow_legacy_ntp"] is False
    restored = _load_loreft_checkpoint(tmp_path, pristine)
    restored.eval()
    assert get_loreft_position_config(restored) == loreft_position_config(4)

    row = examples()[1]
    inputs = {
        "input_ids": row["input_ids"][:5].unsqueeze(0),
        "attention_mask": torch.ones(1, 5, dtype=torch.long),
    }
    eval_locations = build_loreft_unit_locations(
        inputs["attention_mask"], [5], 2, **get_loreft_position_config(restored)
    )
    assert eval_locations["sources->base"][1][0][0] == [1, 2, 3, 4]
    assert (
        eval_locations["sources->base"][1][0][0]
        == (batch["unit_locations"]["sources->base"][1][0][1])
    )
    evaluator = InjectEvaluator({})
    generation = {"max_new_tokens": 2, "do_sample": False, "pad_token_id": 0}
    generated_shapes = []
    hooks = [
        module.register_forward_pre_hook(
            lambda _module, args: generated_shapes.append(tuple(args[0].shape))
        )
        for module in restored.interventions.values()
    ]
    with torch.no_grad():
        expected = evaluator._generate(trainer.model, inputs, 5, **generation)
        actual = evaluator._generate(restored, inputs, 5, **generation)
    for hook in hooks:
        hook.remove()
    # Prompt-only interventions run once per layer during prefill, with k=4.
    assert generated_shapes == [(1, 4, 16), (1, 4, 16)]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


class PromptTokenizer:
    padding_side = "right"
    pad_token_id = 0
    eos_token_id = 2

    def __call__(self, texts, **kwargs):
        rows = [list(range(3, 3 + len(text))) for text in texts]
        width = max(map(len, rows))
        ids = torch.tensor([[0] * (width - len(row)) + row for row in rows])
        return {"input_ids": ids, "attention_mask": ids.ne(0)}

    def batch_decode(self, rows, **kwargs):
        return ["answer"] * len(rows)


class ReftModel(torch.nn.Module):
    """Capture evaluator locations without loading any model weights."""

    device = torch.device("cpu")
    sorted_keys = ["first", "second"]

    def __init__(self, k=4):
        super().__init__()
        self._loreft_position_config = loreft_position_config(k)
        self.calls = []

    def generate(self, base, unit_locations, intervene_on_prompt, **kwargs):
        self.calls.append(unit_locations)
        assert intervene_on_prompt is True
        answer = torch.full((len(base["input_ids"]), 1), 2)
        return None, torch.cat([base["input_ids"], answer], dim=1)

    def forward(self, base, unit_locations, **kwargs):
        self.calls.append(unit_locations)
        return None, SimpleNamespace(loss=torch.tensor(0.5))


def test_wikidyk_batched_generation_uses_saved_k_and_rejects_config_conflict():
    model = ReftModel()
    evaluator = WikiDYKEvaluator({"args": {"batch_size": 2}})
    rows = [
        {"prompt": prompt, "expected": ["answer"], "question_type": "reliability"}
        for prompt in ("abcd", "abcdef")
    ]
    evaluator._predict(model, PromptTokenizer(), rows)
    assert model.calls == [{"sources->base": (None, [[[2, 3, 4, 5]] * 2] * 2)}]
    conflicting = WikiDYKEvaluator({"loreft_position": "last_prompt_token"})
    with pytest.raises(ValueError, match="conflicts with saved LoReFT k"):
        conflicting._predict(model, PromptTokenizer(), rows)
    assert len(model.calls) == 1


def test_text_only_perplexity_is_rejected_for_new_qa_contract():
    class TextTokenizer:
        def __call__(self, text, **kwargs):
            ids = torch.tensor([[3, 4, 5, 6, 7]])
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    evaluator = InjectAccuracyEvaluator({})
    with pytest.raises(ValueError, match="pure NTP rows"):
        evaluator._eval_perplexity(ReftModel(), TextTokenizer(), [{"text": "a fact"}])


def test_qa_perplexity_uses_prompt_boundary_instead_of_full_input_length(monkeypatch):
    features = examples()[1]
    features["attention_mask"] = torch.ones_like(features["input_ids"])
    monkeypatch.setattr("evals.inject.tokenize_inject_pair", lambda *a, **k: features)
    model = ReftModel()
    result = InjectAccuracyEvaluator({})._eval_perplexity(
        model, None, [{"prompt": "question", "expected": "answer"}]
    )
    assert result["total_tokens"] == 3
    assert model.calls == [{"sources->base": (None, [[[1, 2, 3, 4]], [[1, 2, 3, 4]]])}]


@pytest.mark.usefixtures("historical_injection_root")
def test_wikidyk_diagnostic_and_historical_configs_have_explicit_position_contracts():
    for experiment, expected_k, legacy in (
        ("inject/wikidyk/diagnostic/loreft", 4, False),
        ("inject/wikidyk/loreft", 1, True),
        ("inject/wikidyk/paper_budget/loreft", 1, True),
    ):
        cfg, _ = _compose_config(["operation=inject", f"experiment={experiment}"])
        assert cfg.trainer.method_args.last_k_prompt_tokens == expected_k
        assert cfg.trainer.method_args.allow_legacy_ntp is legacy
        assert cfg.collator.args.last_k_prompt_tokens == expected_k
        assert cfg.collator.args.allow_legacy_ntp is legacy


def test_released_wikidyk_loreft_uses_last_prompt_token_without_legacy_ntp():
    cfg, _ = _compose_config(["operation=inject", "experiment=inject/wikidyk/loreft"])
    assert cfg.trainer.method_args.last_k_prompt_tokens == 1
    assert cfg.trainer.method_args.allow_legacy_ntp is False
    assert cfg.collator.args.last_k_prompt_tokens == 1
    assert cfg.collator.args.allow_legacy_ntp is False
