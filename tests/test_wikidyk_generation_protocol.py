"""Decode controls must reach both model paths and describe the saved predictions."""

import json

import pytest
import torch

from data.wikidyk import QUESTION_TYPES
from evals.wikidyk import WikiDYKEvaluator


class ProtocolTokenizer:
    padding_side = "right"
    pad_token_id = 0
    eos_token_id = 1

    def __call__(self, texts, **kwargs):
        rows = [[ord(char) for char in text] for text in texts]
        width = max(map(len, rows))
        ids = torch.tensor([[0] * (width - len(row)) + row for row in rows])
        return {"input_ids": ids, "attention_mask": ids.ne(0)}

    def batch_decode(self, rows, **kwargs):
        return ["".join(chr(token) for token in row) for row in rows.tolist()]


class CaptureModel(torch.nn.Module):
    device = torch.device("cpu")

    def __init__(self):
        super().__init__()
        self.calls = []

    def generate(self, input_ids, attention_mask, **kwargs):
        self.calls.append(kwargs)
        answer = torch.tensor([[ord(char) for char in "Rome"]] * len(input_ids))
        return torch.cat((input_ids, answer), dim=1)


class ReftModel(CaptureModel):
    sorted_keys = ["layer0", "layer1"]

    def generate(self, base, unit_locations, intervene_on_prompt, **kwargs):
        assert unit_locations == {
            "sources->base": (
                None,
                [[[base["input_ids"].shape[1] - 1]] for _ in self.sorted_keys],
            )
        }
        assert intervene_on_prompt is True
        return None, super().generate(**base, **kwargs)


@pytest.mark.parametrize("model_class", [CaptureModel, ReftModel])
@pytest.mark.parametrize(
    "configured,expected",
    [
        ({}, {"max_new_tokens": 100, "do_sample": False}),
        (
            {"do_sample": False, "temperature": 0.3, "top_p": 0.4, "top_k": 5},
            {"max_new_tokens": 100, "do_sample": False},
        ),
        (
            {"do_sample": True, "max_new_tokens": 256},
            {
                "max_new_tokens": 256,
                "do_sample": True,
                "temperature": 1.0,
                "top_p": 1.0,
                "top_k": 0,
            },
        ),
        (
            {"do_sample": True, "temperature": 0.7, "top_p": 0.9, "top_k": 12},
            {
                "max_new_tokens": 100,
                "do_sample": True,
                "temperature": 0.7,
                "top_p": 0.9,
                "top_k": 12,
            },
        ),
    ],
)
def test_decode_settings_reach_generation_and_saved_metadata(
    tmp_path, model_class, configured, expected
):
    current, original = model_class(), CaptureModel()
    tokenizer = ProtocolTokenizer()
    evaluator = WikiDYKEvaluator(
        {
            "output_dir": str(tmp_path),
            "loreft_position": "last_prompt_token",
            "args": configured,
        }
    )
    result = evaluator.evaluate(
        current,
        tokenizer=tokenizer,
        original_model=original,
        eval_data=[
            {
                "eval": {
                    typ: {"prompt": f"Question {typ}?", "answer": ["Rome"]}
                    for typ in QUESTION_TYPES
                }
            }
        ],
    )
    assert len(current.calls) == 5 and len(original.calls) == 1
    actual = {**expected, "pad_token_id": 0}
    assert all(call == actual for call in current.calls + original.calls)
    assert result["generation"] == {
        "backend": "transformers",
        "batching": "question_type",
        "batch_size": 16,
        "max_length": 4096,
        **actual,
        **(
            {"generation_seed": 42, "seed_scope": "batch"}
            if expected["do_sample"]
            else {}
        ),
    }
    saved = json.loads((tmp_path / "wikidyk_EVAL.json").read_text())
    assert saved["generation"] == result["generation"]
    assert result["toolkit"]["retention"] == 1.0
    assert all(row["generated"] == "Rome" for row in saved["predictions"])
    assert tokenizer.padding_side == "right"


@pytest.mark.parametrize(
    "configured,error",
    [
        ({"do_sample": "false"}, "do_sample"),
        ({"max_new_tokens": 0}, "max_new_tokens"),
        ({"temperature": 0}, "temperature"),
        ({"temperature": float("nan")}, "temperature"),
        ({"top_p": 0}, "top_p"),
        ({"top_p": 1.1}, "top_p"),
        ({"top_k": -1}, "top_k"),
        ({"top_k": 1.5}, "top_k"),
        ({"generation_seed": -1}, "generation_seed"),
        ({"generation_seed": True}, "generation_seed"),
    ],
)
def test_invalid_sampling_protocol_is_rejected_before_generation(configured, error):
    evaluator = WikiDYKEvaluator({"args": {"do_sample": True, **configured}})
    model = CaptureModel()
    tokenizer = ProtocolTokenizer()
    with pytest.raises(ValueError, match=error):
        evaluator._predict(model, tokenizer, [{"prompt": "Question?"}])
    assert model.calls == []
    assert tokenizer.padding_side == "right"


class RandomAnswerModel(CaptureModel):
    """Use actual torch draws without loading model weights or generating a benchmark."""

    def __init__(self, first_batch_extra_draws=0):
        super().__init__()
        self.first_batch_extra_draws = first_batch_extra_draws

    def generate(self, input_ids, attention_mask, **kwargs):
        choices = torch.randint(0, 2, (len(input_ids),))
        answers = ["Rome" if value else "Lima" for value in choices]
        noise = torch.randint(ord("a"), ord("z") + 1, (len(input_ids), 4))
        if not self.calls:
            torch.rand(self.first_batch_extra_draws)
        self.calls.append(kwargs)
        answer = torch.cat(
            (torch.tensor([[ord(char) for char in text] for text in answers]), noise),
            dim=1,
        )
        return torch.cat((input_ids, answer), dim=1)


def test_sampling_pairs_original_locality_and_preserves_external_rng(tmp_path):
    evaluator = WikiDYKEvaluator(
        {
            "output_dir": str(tmp_path),
            "args": {"do_sample": True, "batch_size": 2, "generation_seed": 87},
        }
    )
    records = [
        {
            "eval": {
                typ: {"prompt": f"Question {index} {typ}?", "answer": ["Rome"]}
                for typ in QUESTION_TYPES
            }
        }
        for index in range(7)
    ]
    torch.manual_seed(999)
    before = torch.random.get_rng_state().clone()
    result = evaluator.evaluate(
        RandomAnswerModel(),
        tokenizer=ProtocolTokenizer(),
        original_model=RandomAnswerModel(),
        eval_data=records,
    )
    current = [
        row for row in result["predictions"] if row["question_type"] == "locality"
    ]
    assert current == result["reference_predictions"]
    assert result["toolkit"]["locality_before"] > 0
    assert result["toolkit"]["retention"] == 1.0
    assert torch.equal(before, torch.random.get_rng_state())
    assert result["generation"]["generation_seed"] == 87
    assert result["generation"]["seed_scope"] == "batch"


def test_sampling_seed_is_per_batch_and_controls_repeated_predictions():
    examples = [
        {
            "id": str(index),
            "prompt": f"Question {index}?",
            "expected": ["Rome"],
            "question_type": "locality",
        }
        for index in range(6)
    ]
    evaluator = WikiDYKEvaluator(
        {"args": {"do_sample": True, "batch_size": 2, "generation_seed": 17}}
    )
    regular = evaluator._predict(RandomAnswerModel(), ProtocolTokenizer(), examples)
    extra_draws = evaluator._predict(
        RandomAnswerModel(first_batch_extra_draws=100), ProtocolTokenizer(), examples
    )
    repeated = evaluator._predict(RandomAnswerModel(), ProtocolTokenizer(), examples)
    assert regular == extra_draws == repeated
    other_seed = WikiDYKEvaluator(
        {"args": {"do_sample": True, "batch_size": 2, "generation_seed": 18}}
    )._predict(RandomAnswerModel(), ProtocolTokenizer(), examples)
    assert [row["generated"] for row in regular] != [
        row["generated"] for row in other_seed
    ]
