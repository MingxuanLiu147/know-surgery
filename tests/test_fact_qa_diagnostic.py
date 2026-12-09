"""Protect paired fact-question evaluation identities and prompt alignment."""

from types import SimpleNamespace

import pytest
import torch

from data.inject import render_alpaca_texts, tokenize_inject_pair
from evals.inject import InjectAccuracyEvaluator
from surgery import _compose_config
from test_wikidyk import CharacterTokenizer


@pytest.mark.parametrize("method", ["ft", "lora", "loreft"])
@pytest.mark.usefixtures("historical_injection_root")
def test_fact_qa_training_and_evaluation_share_prompt(monkeypatch, method):
    monkeypatch.setenv("FACTQA_TRAIN_PATH", "/fixture/train.json")
    monkeypatch.setenv("FACTQA_EVAL_PATH", "/fixture/eval.json")
    cfg, _ = _compose_config(
        [
            "operation=inject",
            f"experiment=inject/fact_qa/{method}",
            "task_name=fixture",
        ],
    )
    assert cfg.data.train.FactQA_train.args.append_eos
    assert cfg.trainer.args.max_steps == 200
    if method == "loreft":
        assert "r" not in cfg.trainer.method_args
        assert cfg.trainer.method_args.trainable_dtype == "float32"
        assert cfg.collator.args.num_interventions == 28
        assert cfg.trainer.args.gradient_checkpointing is False
    assert (
        cfg.trainer.args.per_device_train_batch_size
        * cfg.trainer.args.gradient_accumulation_steps
        == 32
    )
    tokenizer = CharacterTokenizer()
    item = {"instruction": "Where was Example born?", "expected": "Rome"}
    evaluator = InjectAccuracyEvaluator(cfg.eval.task_accuracy)
    prompt, full_text = render_alpaca_texts(
        item["instruction"], output=item["expected"], tokenizer=tokenizer
    )
    features = tokenize_inject_pair(
        prompt, full_text, tokenizer=tokenizer, max_length=256, append_eos=True
    )
    eval_prompt = evaluator._render_prompt(item, tokenizer, cfg.model.template_args)
    assert eval_prompt == prompt
    eval_features = evaluator._tokenize_prompt(tokenizer, eval_prompt, full_text)
    assert torch.equal(
        eval_features["input_ids"][0],
        features["input_ids"][: features["prompt_length"]],
    )


def test_prediction_preserves_pairing_and_source_index(monkeypatch):
    evaluator = InjectAccuracyEvaluator({"args": {"scoring": "short_answer"}})
    tokenizer = SimpleNamespace(
        pad_token_id=0, eos_token_id=9, decode=lambda *a, **k: "Rome"
    )
    model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=9))
    monkeypatch.setattr(evaluator, "_get_model_device", lambda model: "cpu")
    monkeypatch.setattr(evaluator, "_render_prompt", lambda *a: "Question:")
    monkeypatch.setattr(evaluator, "_render_training_text", lambda *a: "Question:Rome")
    monkeypatch.setattr(
        evaluator, "_tokenize_prompt", lambda *a: {"input_ids": torch.tensor([[1, 2]])}
    )
    monkeypatch.setattr(
        evaluator, "_generate", lambda *a, **k: torch.tensor([1, 2, 3, 9])
    )
    row = {
        "expected": "Rome",
        "references": ["Rome"],
        "fact_id": "fixture:12",
        "question_variant_id": "heldout",
        "group": "paraphrase",
        "source_row_index": 12,
        "row_index": 999,
    }
    result = evaluator._eval_generation(model, tokenizer, [row])
    prediction = result["examples"][0]
    for key in ("fact_id", "question_variant_id", "group", "source_row_index"):
        assert prediction[key] == row[key]
    assert prediction["correct"]
    assert prediction["eos_terminated"]
