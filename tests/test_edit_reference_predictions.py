from types import SimpleNamespace

import pytest
import torch

from evals.edit import EditGeneralizationEvaluator, EditReliabilityEvaluator


@pytest.mark.parametrize(
    "handler", [EditReliabilityEvaluator, EditGeneralizationEvaluator]
)
def test_per_probe_reference_is_optional_and_measured(monkeypatch, handler):
    original, updated = torch.nn.Identity(), torch.nn.Identity()
    tokenizer = SimpleNamespace(decode=lambda ids, **_: str(ids[0]))
    inputs = [{"prompt": "A", "target_new": "B", "rephrase_prompts": ["A again"]}]
    evaluator = handler({"args": {"record_pre_edit_predictions": True}})

    def score(model, *_):
        return [11 if model is original else 22], [22]

    monkeypatch.setattr(evaluator, "_teacher_forcing_prediction_and_labels", score)
    kwargs = {"tokenizer": tokenizer, "edit_data": inputs}
    example = evaluator.evaluate(updated, original_model=original, **kwargs)[
        "per_example"
    ][0]
    assert (example["pre_prediction_text"], example["prediction_text"]) == ("11", "22")
    assert example["pre_prediction_token_ids"] == [11]
    assert example["score"] == 1.0
    with pytest.raises(ValueError, match="original model"):
        evaluator.evaluate(updated, **kwargs)
    evaluator.eval_cfg["args"]["record_pre_edit_predictions"] = False
    assert (
        "pre_prediction_text"
        not in evaluator.evaluate(updated, **kwargs)["per_example"][0]
    )
