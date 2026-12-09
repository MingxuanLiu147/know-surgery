"""Keep execution status, answer metrics, missing evidence and reset semantics distinct."""

import json
from types import SimpleNamespace

import pytest
import torch

import train
from evals.edit import EditReliabilityEvaluator, EditSuiteEvaluator
from data.editing import ZSREDataset
from know_surgery.edit_data import build_scope_sidecar, file_sha256


def test_token_fraction_and_sequence_success_are_different(monkeypatch):
    evaluator = EditReliabilityEvaluator({"args": {"success_threshold": 0.9}})
    monkeypatch.setattr(evaluator, "prepare_model", lambda model: model)
    tokenizer = SimpleNamespace(decode=lambda ids, **kwargs: str(ids))
    monkeypatch.setattr(
        evaluator, "_teacher_forcing_prediction_and_labels", lambda *a: ([1, 2], [1, 3])
    )
    result = evaluator.evaluate(
        object(), tokenizer=tokenizer, edit_data=[{"prompt": "A?", "target_new": "B C"}]
    )
    assert result["reliability"] == 0.5
    assert result["sequence_success"] == 0.0
    assert result["generation_exact_match"] is None
    assert result["successful_edits"] == 0
    assert result["per_example"][0]["total_target_tokens"] == 2
    summary = EditSuiteEvaluator({}).summarize({"reliability": result})
    assert summary == {
        "reliability": 0.5,
        "sequence_success": 0.0,
        "generation_exact_match": None,
    }
    assert train._summarize_edit_eval({"edit": summary}) == summary


def test_missing_and_empty_targets_are_not_zero_scores(monkeypatch):
    evaluator = EditReliabilityEvaluator({})
    monkeypatch.setattr(evaluator, "prepare_model", lambda model: model)
    result = evaluator.evaluate(
        object(), tokenizer=object(), edit_data=[{"prompt": "A?"}]
    )
    assert result["reliability"] is None and result["total_samples"] == 0
    monkeypatch.setattr(
        evaluator, "_teacher_forcing_prediction_and_labels", lambda *a: ([], [])
    )
    with pytest.raises(ValueError, match="no scorable tokens"):
        evaluator._token_accuracy_detail(None, None, "A?", "B")


def test_aggregate_excludes_boolean_nan_and_missing_values():
    result = train._aggregate_independent_summaries(
        [{"reliability": 0.5}, {"reliability": True}, {"reliability": float("nan")}, {}]
    )
    assert result["metrics"]["reliability"] == {
        "mean": 0.5,
        "available_cases": 1,
        "missing_cases": 3,
    }
    assert result["metrics"]["portability"] == {
        "mean": None,
        "available_cases": 0,
        "missing_cases": 4,
    }


def test_dataset_consumes_sidecar_without_losing_evaluation_probes(tmp_path):
    rows = [
        {
            "subject": "A",
            "prompt": "A?",
            "target_new": "B",
            "rephrase_prompt": "Where A?",
            "locality": {"group": [{"prompt": "C?", "ground_truth": "D"}]},
            "portability": {"group": [{"prompt": "E?", "ground_truth": "F"}]},
        }
    ]
    data = tmp_path / "data.json"
    data.write_text(json.dumps(rows))
    sidecar = tmp_path / "scope.json"
    sidecar.write_text(
        json.dumps(
            build_scope_sidecar(
                rows, [{"subject": "G", "prompt": "G?"}], negatives_per_case=1
            )
        )
    )
    dataset = ZSREDataset(
        data_path=str(data),
        scope_training_path=str(sidecar),
        expected_sha256=file_sha256(data),
        expected_num_samples=1,
    )
    sample = dataset.data[0]
    assert sample.scope_training_negatives == ["G?"]
    assert sample.rephrase_prompts == ["Where A?"]
    assert sample.locality_inputs["group"][0]["ground_truth"] == "D"
    assert sample.portability_inputs["group"][0]["ground_truth"] == "F"


@pytest.mark.parametrize("fail", [False, True])
def test_independent_cases_restore_weights_memory_and_save_partial_failure(
    tmp_path, monkeypatch, fail
):
    model = torch.nn.Linear(2, 2, bias=False)
    snapshot = train._snapshot_original_model(model)
    trainer = SimpleNamespace(memory=[], model=model)

    def edit(request):
        torch.testing.assert_close(model.weight, snapshot["weight"])
        assert not trainer.memory and not hasattr(model, "_edit_runtime")
        with torch.no_grad():
            model.weight.add_(1)
        trainer.memory.append(request)
        model._edit_runtime = object()
        if request.get("fail"):
            raise RuntimeError("injected case failure")
        return {"success": True}

    def evaluate(**kwargs):
        torch.testing.assert_close(kwargs["original_model"].weight, snapshot["weight"])
        torch.testing.assert_close(model.weight, snapshot["weight"] + 1)
        return {"reliability": 0.5, "locality": None}

    trainer.edit = edit
    monkeypatch.setattr(train, "_run_inline_edit_evaluation", evaluate)
    arguments = dict(
        trainer=trainer,
        model=model,
        tokenizer=None,
        template_args={},
        requests=[
            {"prompt": "one"},
            {"prompt": "two", "fail": fail},
            {"prompt": "three"},
        ],
        eval_cfgs={},
        output_dir=tmp_path,
        base_snapshot=snapshot,
    )
    if fail:
        with pytest.raises(RuntimeError, match="injected case failure"):
            train._run_independent_edit_benchmark(**arguments)
    else:
        train._run_independent_edit_benchmark(**arguments)
    torch.testing.assert_close(model.weight, snapshot["weight"])
    assert not trainer.memory and not hasattr(model, "_edit_runtime")
    payload = json.loads((tmp_path / "independent_results.json").read_text())
    assert payload["requested_count"] == 3
    assert payload["success"] is (not fail)
    assert payload["successful_cases"] == (1 if fail else 3)
    if fail:
        assert payload["cases"][1]["error"] == "RuntimeError: injected case failure"
        assert payload["aggregate"]["metrics"]["reliability"]["missing_cases"] == 2
