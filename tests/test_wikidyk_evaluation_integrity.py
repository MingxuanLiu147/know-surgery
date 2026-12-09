"""Evaluation boundaries and source-probe multiplicity diagnostics."""

import copy
import json
from types import SimpleNamespace

import pytest
import torch

from data.wikidyk import QUESTION_TYPES
from evals.inject import InjectAccuracyEvaluator, InjectRetentionEvaluator
from evals.wikidyk import score_answer, summarize_predictions


class BoundaryTokenizer:
    """A prompt/answer boundary merge would erase the only response token."""

    def __call__(self, text, **kwargs):
        ids = {
            "Pick\nAnswer:": [4, 5],
            "Pick\nAnswer: 2019": [4, 9],
            " 2019": [6],
        }[text]
        if kwargs.get("return_tensors") == "pt":
            ids = torch.tensor([ids])
        return {"input_ids": ids}


class CaptureLossModel(torch.nn.Module):
    device = torch.device("cpu")

    def forward(self, input_ids, labels, **kwargs):
        self.inputs = input_ids
        self.labels = labels
        return SimpleNamespace(loss=torch.tensor(2.0))


def test_perplexity_scores_first_response_token_across_bpe_boundary():
    model = CaptureLossModel()
    evaluator = InjectAccuracyEvaluator({"args": {"max_length": 16}})
    result = evaluator._eval_perplexity(
        model, BoundaryTokenizer(), [{"prompt": "Pick\nAnswer:", "expected": "2019"}]
    )
    assert model.inputs.tolist() == [[4, 5, 6]]
    assert model.labels.tolist() == [[-100, -100, 6]]
    assert result["total_tokens"] == 1
    assert result["avg_loss"] == 2.0


@pytest.mark.parametrize("scoring", ["causal-token-nll-v1", "causal-token-nll-v2"])
def test_perplexity_cache_without_full_identity_is_not_reused(tmp_path, scoring):
    evaluator = InjectAccuracyEvaluator({"output_dir": str(tmp_path)})
    path = tmp_path / "inject_accuracy_EVAL.json"
    result = {
        "protocol_version": "inject-v2",
        "scoring": scoring,
        "perplexity": 2.0,
    }
    path.write_text(json.dumps(result))
    assert evaluator._load_cached_result() is None
    assert json.loads(path.read_text()) == result


@pytest.mark.parametrize("change", ["scoring", "mode", "data", "model"])
def test_accuracy_recomputes_when_evaluation_changes(tmp_path, monkeypatch, change):
    """Exercise public evaluation without loading or executing a language model."""
    cached = {
        "protocol_version": "inject-v2",
        "scoring": "dataset-aware-substring-v1",
        "eval_method": "generation",
        "task_accuracy": 1.0,
    }
    (tmp_path / "inject_accuracy_EVAL.json").write_text(json.dumps(cached))
    args = {"eval_method": "perplexity" if change == "mode" else "generation"}
    if change == "scoring":
        args["scoring"] = "exact_match"
    evaluator = InjectAccuracyEvaluator(
        {"output_dir": str(tmp_path), "overwrite": False, "args": args}
    )
    model = SimpleNamespace(
        response="Paris" if change == "model" else "Rome is a city."
    )
    records = [
        {"prompt": "Where?", "expected": "Paris" if change == "data" else "Rome"}
    ]
    calls = []
    monkeypatch.setattr(evaluator, "prepare_model", lambda current: current)

    def compute(current, tokenizer, data, **kwargs):
        calls.append((current, data))
        if change == "mode":
            return {"perplexity": 3.0, "eval_method": "perplexity"}
        correct = evaluator._score_prediction(data[0]["expected"], current.response)
        return {"task_accuracy": float(correct), "eval_method": "generation"}

    monkeypatch.setattr(evaluator, "_eval_generation", compute)
    monkeypatch.setattr(evaluator, "_eval_perplexity", compute)
    result = evaluator.evaluate(model, tokenizer=object(), eval_data=records)
    assert len(calls) == 1
    assert calls[0][0] is model and calls[0][1] is records
    if change == "mode":
        assert result["perplexity"] == 3.0 and "task_accuracy" not in result
    else:
        assert result["task_accuracy"] == 0.0


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("missing", ["tokenizer", "data"])
@pytest.mark.parametrize(
    "evaluator_class,data_key,metric",
    [
        (InjectAccuracyEvaluator, "eval_data", "task_accuracy"),
        (InjectRetentionEvaluator, "benchmark_data", "knowledge_retention"),
    ],
)
def test_cached_score_cannot_hide_missing_inputs(
    tmp_path, strict, missing, evaluator_class, data_key, metric
):
    evaluator = evaluator_class(
        {"output_dir": str(tmp_path), "overwrite": False, "strict": strict}
    )
    cached = {"protocol_version": "inject-v2", metric: 1.0}
    path = tmp_path / f"{evaluator.name}_EVAL.json"
    path.write_text(json.dumps(cached))
    kwargs = {
        "tokenizer": None if missing == "tokenizer" else object(),
        data_key: []
        if missing == "data"
        else [{"prompt": "Where?", "expected": "Rome"}],
    }
    if strict:
        with pytest.raises(ValueError, match="requires"):
            evaluator.evaluate(None, **kwargs)
        assert json.loads(path.read_text()) == cached
    else:
        result = evaluator.evaluate(None, **kwargs)
        assert result[metric] is None
        assert result["unavailable_reason"].startswith("missing_")


def test_duplicate_source_probes_preserve_native_row_weights():
    predictions = [
        {
            "id": f"{index}:{typ}",
            "question_type": typ,
            "prompt": "same question",
            "expected": ["yes"],
            "generated": answer,
            **score_answer(answer, ["yes"]),
        }
        for index, answer in enumerate(["yes", "no"])
        for typ in QUESTION_TYPES
    ]
    summary = summarize_predictions(predictions)
    for typ in QUESTION_TYPES:
        assert summary["native"][typ]["count"] == 2
        assert summary["native"][typ]["match"] == 0.5
        assert summary["probe_statistics"][typ] == {
            "rows": 2,
            "unique_prompt_answer_pairs": 1,
            "duplicate_rows": 1,
        }
    duplicated = copy.deepcopy(predictions)
    duplicated.append(copy.deepcopy(predictions[0]))
    with pytest.raises(ValueError, match="IDs must be unique"):
        summarize_predictions(duplicated)
