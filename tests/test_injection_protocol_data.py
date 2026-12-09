"""Answer-only supervision and explicit balancing of mixed fact/QA objectives."""

import json

import pytest
import torch
import torch.nn.functional as F
from transformers import Qwen2Config, Qwen2ForCausalLM

from data.wikidyk import WikiDYKDataset
from surgery import _compose_config
from test_injection_training_contracts import _trainer
from test_wikidyk import CharacterTokenizer


def _data(tmp_path, **kwargs):
    path = tmp_path / "facts.json"
    path.write_text(
        json.dumps(
            [
                {
                    "fact": "that the fictional city of Bellwater is in the country of Elaria?",
                    "generated_qas": [
                        {
                            "question": "Which country contains Bellwater?",
                            "answer": "Elaria",
                        }
                    ],
                    "eval": {
                        "reliability": {"prompt": "DO_NOT_TRAIN", "answer": "SECRET"}
                    },
                }
            ]
        )
    )
    return WikiDYKDataset(
        path, CharacterTokenizer(), num_upsample=1, append_eos=True, **kwargs
    )


def test_sequence_balancing_removes_target_length_bias_without_changing_labels(
    tmp_path,
):
    token = _data(tmp_path)
    sequence = _data(tmp_path, loss_normalization="sequence")
    token_mass, sequence_mass = [], []
    for index in range(len(token)):
        original, balanced = token[index], sequence[index]
        torch.testing.assert_close(original["input_ids"], balanced["input_ids"])
        torch.testing.assert_close(original["labels"], balanced["labels"])
        count = int(balanced["labels"][1:].ne(-100).sum())
        token_mass.append(count * original["sample_weight"])
        sequence_mass.append(count * balanced["sample_weight"])
        assert balanced["labels"][-1] == CharacterTokenizer.eos_token_id
    assert token_mass[0] > 5 * token_mass[1]
    assert sequence_mass == pytest.approx([1, 1])


def test_sequence_balancing_respects_group_weights_and_true_causal_count(tmp_path):
    data = _data(
        tmp_path,
        loss_normalization="sequence",
        fact_loss_weight=0.25,
        qa_loss_weight=2,
    )
    weights = [
        row["sample_weight"] * int(row["labels"][1:].ne(-100).sum()) for row in data
    ]
    assert weights == pytest.approx([0.25, 2])


def test_sequence_objective_matches_mean_per_example_cross_entropy(tmp_path):
    data = _data(tmp_path, loss_normalization="sequence")
    model = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=128,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            attention_dropout=0,
        )
    )
    trainer = _trainer("full_ft", model, tmp_path / "trainer")
    batch = trainer.data_collator(list(data))
    actual, outputs = trainer.compute_loss(trainer.model, batch, return_outputs=True)
    row_losses = []
    for logits, labels in zip(outputs.logits, batch["labels"]):
        row_losses.append(F.cross_entropy(logits[:-1].float(), labels[1:]))
    torch.testing.assert_close(actual, torch.stack(row_losses).mean())
    actual.backward()
    assert all(
        p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()
    )


def test_qa_only_has_complete_answer_and_eos_without_fact_or_eval_leak(tmp_path):
    data = _data(tmp_path, training_recipe="qa_only")
    assert data.fact_examples == 0
    assert data.qa_examples == 1
    row = data[0]
    target = CharacterTokenizer().batch_decode(
        row["labels"][row["labels"] != -100][None]
    )[0]
    assert target == "Elaria~"
    prompt = CharacterTokenizer().batch_decode(
        row["input_ids"][: row["prompt_length"]][None]
    )[0]
    assert prompt == "Which country contains Bellwater?\nAnswer:"
    assert row["loss_group"] == 1


def test_invalid_normalization_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="loss_normalization"):
        _data(tmp_path, loss_normalization="unknown")


@pytest.mark.parametrize("method", ["ft", "lora", "loreft"])
@pytest.mark.usefixtures("historical_injection_root")
def test_quality_recipes_use_qa_only_and_eos(method):
    cfg, _ = _compose_config(
        ["operation=inject", f"experiment=inject/wikidyk/diagnostic/{method}"]
    )
    data = cfg.data.train.WikiDYK_train.args
    assert data.training_recipe == "qa_only"
    assert data.append_eos is True


@pytest.mark.parametrize("method", ["ft", "lora"])
@pytest.mark.usefixtures("historical_injection_root")
def test_mixed_balancing_is_an_explicit_configured_alternative(method):
    cfg, _ = _compose_config(
        [
            "operation=inject",
            f"experiment=inject/wikidyk/diagnostic/{method}_mixed_balanced",
        ]
    )
    data = cfg.data.train.WikiDYK_train.args
    assert data.training_recipe == "synthetic_qa"
    assert data.loss_normalization == "sequence"
    assert data.append_eos is True


@pytest.mark.usefixtures("historical_injection_root")
def test_historical_paper_recipe_retains_its_objective():
    cfg, _ = _compose_config(
        ["operation=inject", "experiment=inject/wikidyk/paper_budget/default"]
    )
    data = cfg.data.train.WikiDYK_train.args
    assert data.training_recipe == "synthetic_qa"
    assert data.append_eos is False
    assert data.get("loss_normalization", "token") == "token"
