"""Keep lexical correctness, formatting, review flags and native scores distinct."""

from types import SimpleNamespace

import pytest
import torch

from data.wikidyk import QUESTION_TYPES
from evals.fact_answers import FACT_ANSWER_SCORING_VERSION, fact_answer_scores
from evals.inject import InjectAccuracyEvaluator
from evals.wikidyk import score_answer, summarize_predictions


def _evaluator(monkeypatch, outputs):
    evaluator = InjectAccuracyEvaluator({"args": {"scoring": "fact_answer"}})
    values = iter(outputs)
    tokenizer = SimpleNamespace(
        pad_token_id=0, eos_token_id=9, decode=lambda *a, **k: next(values)
    )
    model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=9))
    monkeypatch.setattr(evaluator, "_get_model_device", lambda model: "cpu")
    monkeypatch.setattr(evaluator, "_render_prompt", lambda *a: "Question:")
    monkeypatch.setattr(evaluator, "_render_training_text", lambda *a: "Question:City")
    monkeypatch.setattr(
        evaluator, "_tokenize_prompt", lambda *a: {"input_ids": torch.tensor([[1, 2]])}
    )
    monkeypatch.setattr(
        evaluator, "_generate", lambda *a, **k: torch.tensor([1, 2, 3, 9])
    )
    return evaluator, model, tokenizer


def test_sentence_answers_are_not_scored_as_format_failures(monkeypatch):
    evaluator, model, tokenizer = _evaluator(
        monkeypatch,
        ["The city is Roma.", "Not Rome.", "Milan. Rome is another city."],
    )
    rows = [
        {
            "expected": "Rome",
            "references": ["Rome", "Roma"],
            "group": "original" if index == 0 else "retention",
            "source_row_index": index + 100,
        }
        for index in range(3)
    ]
    result = evaluator._eval_generation(model, tokenizer, rows)
    assert result["task_accuracy"] == pytest.approx(2 / 3)
    assert result["task_accuracy_metric"] == "first_answer_token_match"
    assert result["answer_exact_match"] == 0
    assert result["fact_answer_scoring_version"] == FACT_ANSWER_SCORING_VERSION
    assert result["fact_answer_count"] == 3
    assert result["review_flag_rate"] == pytest.approx(2 / 3)
    assert result["group_metrics"]["original"]["task_accuracy"] == 1
    assert result["group_metrics"]["retention"]["total"] == 2
    first, negated, later = result["examples"]
    assert first["references"] == ["Rome", "Roma"]
    assert first["matched_reference"] == "Roma"
    assert first["source_row_index"] == 100
    assert negated["correct"] and negated["needs_review"]
    assert "negation_or_correction_language" in negated["review_flags"]
    assert not later["correct"]
    summary = evaluator._summary_from_result(result)
    assert summary["answer_exact_match"] == 0
    assert summary["group_metrics"] == result["group_metrics"]
    assert summary["task_accuracy_metric"] == "first_answer_token_match"


def test_old_short_answer_profile_and_native_wikidyk_scores_are_unchanged():
    evaluator = InjectAccuracyEvaluator({"args": {"scoring": "short_answer"}})
    assert not evaluator._score_prediction("Rome", "The city is Rome.")
    assert score_answer("rome", ["Rome"]) == {
        "toolkit_correct": True,
        "native_match": False,
        "native_f1": 1.0,
    }


def test_wikidyk_adds_diagnostics_without_replacing_native_view():
    rows = [
        {
            "id": f"fixture:{kind}",
            "question_type": kind,
            "prompt": "Which city?",
            "expected": ["Rome"],
            "generated": "Not rome.",
            **score_answer("Not rome.", ["Rome"]),
        }
        for kind in QUESTION_TYPES
    ]
    old = summarize_predictions(rows)
    new = summarize_predictions(
        [
            {
                **row,
                "fact_diagnostics": fact_answer_scores(
                    row["generated"], row["expected"]
                ),
            }
            for row in rows
        ]
    )
    assert old["native"] == new["native"]
    assert old["toolkit"] == new["toolkit"]
    view = new["fact_diagnostics"]["by_question_type"]["reliability"]
    assert view == {
        "count": 1,
        "answer_exact_match": 0,
        "first_answer_token_match": 1,
        "needs_review": 1,
    }
