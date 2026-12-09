"""Regression tests for termination targets, held-out splits and numeric scoring."""

import importlib.util
import json
from types import SimpleNamespace

import pytest
import torch

from data.collators import DataCollatorForSupervisedDataset
from data.inject import tokenize_inject_pair
from data.wikidyk import WikiDYKDataset
from evals.inject import (
    InjectAccuracyEvaluator,
    generation_token_details,
    short_answer_scores,
    gsm8k_final_answer,
)
from surgery import _compose_config
from test_wikidyk import CharacterTokenizer, record


def dataset_path(tmp_path):
    path = tmp_path / "data.json"
    path.write_text(json.dumps([record()]))
    return path


@pytest.mark.parametrize("recipe", ["ntp", "synthetic_qa", "qa_only"])
def test_complete_eos_supervision_for_all_objectives(tmp_path, recipe):
    tokenizer = CharacterTokenizer()
    tokenizer.pad_token_id = tokenizer.eos_token_id
    data = WikiDYKDataset(
        dataset_path(tmp_path),
        tokenizer,
        num_upsample=1,
        training_recipe=recipe,
        append_eos=True,
    )
    rows = [data[i] for i in range(len(data))]
    batch = DataCollatorForSupervisedDataset(tokenizer, padding_side="left")(rows)
    assert all(row["input_ids"][-1] == tokenizer.eos_token_id for row in rows)
    assert (batch["labels"][:, -1] == tokenizer.eos_token_id).all()
    assert (batch["attention_mask"][:, -1] == 1).all()
    assert (batch["labels"][batch["attention_mask"] == 0] == -100).all()
    if recipe == "qa_only":
        assert data.fact_examples == 0 and data.qa_examples == 1
        assert rows[0]["loss_group"] == 1
        assert (
            "FACT_ONLY_SENTINEL"
            not in tokenizer.batch_decode(rows[0]["input_ids"].unsqueeze(0))[0]
        )


@pytest.mark.parametrize("index", [0, 1])
def test_eos_cannot_be_silently_truncated(tmp_path, index):
    tokenizer = CharacterTokenizer()
    path = dataset_path(tmp_path)
    original = WikiDYKDataset(path, tokenizer, num_upsample=1)[index]
    data = WikiDYKDataset(
        path,
        tokenizer,
        num_upsample=1,
        append_eos=True,
        max_length=len(original["input_ids"]),
    )
    with pytest.raises(ValueError, match="plus EOS exceeds"):
        data[index]


def test_qa_only_never_falls_back_to_eval(tmp_path):
    path = dataset_path(tmp_path)
    row = record()
    row.pop("generated_qas")
    path.write_text(json.dumps([row]))
    with pytest.raises(ValueError, match="no generated_qas"):
        WikiDYKDataset(path, CharacterTokenizer(), training_recipe="qa_only")


def test_alpaca_opt_in_eos_preserves_prompt_and_rejects_truncated_solution():
    tokenizer = CharacterTokenizer()
    sample = tokenize_inject_pair(
        "Question:",
        "Question:Answer",
        tokenizer=tokenizer,
        max_length=16,
        append_eos=True,
    )
    assert sample["input_ids"][-1] == sample["labels"][-1] == tokenizer.eos_token_id
    assert (sample["labels"][: len("Question:")] == -100).all()
    with pytest.raises(ValueError, match="plus EOS exceeds"):
        tokenize_inject_pair(
            "Question:",
            "Question:Answer",
            tokenizer=tokenizer,
            max_length=14,
            append_eos=True,
        )


@pytest.mark.parametrize(
    "expected,generated,correct",
    [
        ("42", "We add 2.\n#### 42", True),
        ("1,000", "#### 1000.0", True),
        ("-2", "#### -2", True),
        ("42", "42 is an intermediate result.\n#### 43", False),
        ("2", "#### 20", False),
        ("42", "The answer is 42", False),
        ("1", "#### 1/2", False),
        ("4", "#### 4e2", False),
        ("42", "#### 42 or 43", False),
    ],
)
def test_gsm8k_requires_exact_final_numeric_answer(expected, generated, correct):
    evaluator = InjectAccuracyEvaluator({"args": {"scoring": "gsm8k"}})
    assert evaluator._score_prediction(expected, generated) == correct


def test_generation_distinguishes_eos_padding_from_budget_exhaustion():
    tokenizer = CharacterTokenizer()
    model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=[126, 127]))
    detail = generation_token_details(
        torch.tensor([65, 127, 126, 126]), model, tokenizer, 4
    )
    assert detail == {
        "output_token_count": 2,
        "eos_terminated": True,
        "finish_reason": "eos",
    }
    assert (
        generation_token_details([65] * 4, model, tokenizer, 4)["finish_reason"]
        == "length"
    )


def test_short_answer_metrics_do_not_reward_repetitive_continuations():
    evaluator = InjectAccuracyEvaluator({"args": {"scoring": "short_answer"}})
    assert evaluator._score_prediction(
        "Rome", "Roma.", {"references": ["Rome", "Roma"]}
    )
    repeated = "Rome\n" + "Rome " * 100
    scores = short_answer_scores(repeated, ["Rome"])
    assert scores["first_line_match"] is True
    assert scores["answer_exact_match"] is False
    assert scores["answer_token_f1"] < 0.02


def test_gsm8k_secondary_score_distinguishes_answer_format_from_reasoning():
    from decimal import Decimal

    assert gsm8k_final_answer(r"Thus $\boxed{42}$.", require_marker=False) == Decimal(
        42
    )
    assert gsm8k_final_answer("The answer is 42.", require_marker=False) == Decimal(42)
    assert (
        gsm8k_final_answer("42 was an intermediate result", require_marker=False)
        is None
    )
    assert gsm8k_final_answer("#### 4e2", require_marker=False) is None
    assert gsm8k_final_answer(r"Thus $\boxed{42}$.") is None


def test_gsm8k_flexible_conclusion_rejects_ambiguous_or_intermediate_numbers():
    from decimal import Decimal

    assert gsm8k_final_answer(
        "We first found 3.\nTherefore, the tank holds 24 gallons.",
        require_marker=False,
    ) == Decimal(24)
    assert gsm8k_final_answer("Final answer: $1,350.", require_marker=False) == Decimal(
        1350
    )
    for text in (
        "We found 24 gallons in an intermediate step.",
        "Therefore, add 12 and 24 to finish.",
        "Thus the answer is 4e2.",
    ):
        assert gsm8k_final_answer(text, require_marker=False) is None


def test_gsm8k_empty_delimiter_tolerance_does_not_override_a_later_answer():
    from decimal import Decimal

    assert gsm8k_final_answer(
        r"\boxed{42}" + "\n####\n####", require_marker=False
    ) == Decimal(42)
    assert gsm8k_final_answer("#### 43\n####", require_marker=False) == Decimal(43)
    assert gsm8k_final_answer(
        r"\boxed{42}" + "\n#### 43", require_marker=False
    ) == Decimal(43)
    assert (
        gsm8k_final_answer(r"\boxed{42}" + "\n#### 4e2", require_marker=False) is None
    )
    assert gsm8k_final_answer(r"\boxed{42}" + "\n####\n####") is None


def preparation_module(root):
    path = root / "scripts/prepare_injection_diagnostics.py"
    spec = importlib.util.spec_from_file_location("prepare_injection_diagnostics", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_wikidyk_split_strips_tests_and_holds_out_a_training_question(
    historical_injection_root,
):
    module = preparation_module(historical_injection_root)
    row = record()
    row["generated_qas"].append(
        {"question": "Different training question?", "answer": "Training answer"}
    )
    splits, info = module.prepare_wikidyk([row], 1, 42)
    assert set(splits["train"][0]) == {"case_id", "fact", "generated_qas"}
    assert splits["validation"][0]["question"] != splits["train_qa"][0]["question"]
    assert not info["official_eval_used_for_split_or_training"]
    assert "Eval reliability" not in json.dumps(splits)


def test_gsm8k_split_is_disjoint_reproducible_and_rejects_repeated_cache(
    historical_injection_root,
):
    module = preparation_module(historical_injection_root)
    train = [
        {"question": f"Question {i}?", "answer": f"Reason.\n#### {i}"} for i in range(8)
    ]
    test = [{"question": "New test problem?", "answer": "#### 10"}]
    first, _ = module.prepare_gsm8k(train, test, 3, 2, 42)
    assert first == module.prepare_gsm8k(train, test, 3, 2, 42)[0]
    assert not {r["row_index"] for r in first["train"]} & {
        r["row_index"] for r in first["validation"]
    }
    with pytest.raises(ValueError, match="Duplicate"):
        module.prepare_gsm8k(train + train, test, 3, 2, 42)
    with pytest.raises(ValueError, match="overlap"):
        module.prepare_gsm8k(train, [train[0]], 3, 2, 42)


@pytest.mark.parametrize("method", ["ft", "lora", "adalora", "loreft"])
@pytest.mark.usefixtures("historical_injection_root")
def test_quality_configs_are_bounded_and_use_end_supervision(method):
    cfg, _ = _compose_config(
        [
            "operation=inject",
            f"experiment=inject/wikidyk/diagnostic/{method}",
            "task_name=compose_only",
        ],
    )
    assert cfg.trainer.args.max_steps == 200
    assert (
        cfg.trainer.args.per_device_train_batch_size
        * cfg.trainer.args.gradient_accumulation_steps
        == 32
    )
    assert cfg.data.train.WikiDYK_train.args.append_eos
    assert cfg.data.train.WikiDYK_train.args.num_upsample == 1
    if method == "loreft":
        assert cfg.trainer.method_args.trainable_dtype == "float32"
        assert cfg.trainer.args.gradient_checkpointing is False
        assert "r" not in cfg.trainer.method_args


@pytest.mark.parametrize("method", ["lora", "loreft"])
def test_gsm8k_configs_use_numeric_validation_and_no_test_training(method):
    cfg, _ = _compose_config(
        [
            "operation=inject",
            f"experiment=inject/gsm8k/{method}",
            "task_name=compose_only",
        ]
    )
    assert cfg.eval.task_accuracy.args.scoring == "gsm8k_numeric"
    assert cfg.eval.task_accuracy.eval_data_path.endswith("validation.json")
    assert cfg.data.train.GSM8K_train.args.append_eos
    assert cfg.model.template_args.system_prompt == (
        "You are a helpful assistant. Follow the user's requested answer format."
    )
    if method == "loreft":
        assert cfg.trainer.args.gradient_checkpointing is False
        assert "r" not in cfg.trainer.method_args


@pytest.mark.parametrize(
    "text,strict_expected,flexible_expected",
    [
        ("Therefore, Allie needs \\boxed{28} avocados.```#28```", None, "28"),
        ("Therefore, add 12 and 12 to finish.", None, None),
        ("The intermediate result is \\boxed{42}.\nThe final answer is 7.", None, "7"),
        ("The intermediate result is \\boxed{42}. The final answer is 7.", None, "7"),
        ("#### 42\nThe final answer is 7.", None, "7"),
        ("#### 42\nThe final answer is 42.", "42", "42"),
        ("\\boxed{42}\nFinal answer: 42 or 43.", None, None),
        ("#### 42\nFinal answer: 42 or 43.", None, None),
        ("\\boxed{42}\nThe final answer is 4e2.", None, None),
        ("#### 42\nThe final answer is 4e2.", None, None),
        ("\\boxed{42}\n#### 4e2\n####", None, None),
        ("\\boxed{42}\n\\boxed{4e2}", None, None),
        ("#### 42\nThe final answer is 7.\nThe final answer is 42.", None, "42"),
        ("Final answer: \\boxed{42} or 43.", None, None),
        ("Thus \\boxed{42}. The final answer is 7.", None, "7"),
        ("#### \\boxed{42}", None, None),
        ("The final answer is 42. #### 7", "7", "7"),
    ],
)
def test_gsm8k_final_conclusion_order_and_invalid_answer_barrier(
    text, strict_expected, flexible_expected
):
    from decimal import Decimal

    strict = Decimal(strict_expected) if strict_expected is not None else None
    flexible = Decimal(flexible_expected) if flexible_expected is not None else None
    assert gsm8k_final_answer(text) == strict
    assert gsm8k_final_answer(text, require_marker=False) == flexible


@pytest.mark.parametrize(
    "configured,row_scoring,source,profile,correct",
    [
        ("gsm8k_numeric", "gsm8k", "gsm8k", "gsm8k_numeric", True),
        ("gsm8k", "gsm8k_numeric", "gsm8k", "gsm8k", False),
        ("gsm8k_numeric", "exact_match", "other", "exact_match", False),
        (None, "gsm8k", "gsm8k", "gsm8k", False),
    ],
)
def test_gsm_profile_precedence_preserves_non_gsm_rows(
    configured, row_scoring, source, profile, correct
):
    evaluator = InjectAccuracyEvaluator({"args": {"scoring": configured}})
    item = {"scoring": row_scoring, "source_dataset": source}
    assert evaluator._scoring_profile(item) == profile
    assert evaluator._score_prediction("42", r"\boxed{42}", item) is correct


@pytest.mark.parametrize(
    "profile,expected_accuracy", [("gsm8k", 1 / 3), ("gsm8k_numeric", 2 / 3)]
)
def test_gsm_numeric_and_strict_metrics_keep_failed_extractions_in_denominator(
    monkeypatch, profile, expected_accuracy
):
    evaluator = InjectAccuracyEvaluator({"args": {"scoring": profile}})
    outputs = iter([r"\boxed{42}", "#### 7", "No final answer available."])
    tokenizer = SimpleNamespace(
        pad_token_id=0, eos_token_id=9, decode=lambda *a, **k: next(outputs)
    )
    model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=9))
    monkeypatch.setattr(evaluator, "_get_model_device", lambda model: "cpu")
    monkeypatch.setattr(evaluator, "_render_prompt", lambda *a: "Question:")
    monkeypatch.setattr(evaluator, "_render_training_text", lambda *a: "Question:42")
    monkeypatch.setattr(
        evaluator, "_tokenize_prompt", lambda *a: {"input_ids": torch.tensor([[1, 2]])}
    )
    monkeypatch.setattr(
        evaluator, "_generate", lambda *a, **k: torch.tensor([1, 2, 3, 9])
    )
    rows = [
        {"expected": expected, "source_dataset": "gsm8k", "scoring": "gsm8k"}
        for expected in ("42", "7", "9")
    ]
    result = evaluator._eval_generation(model, tokenizer, rows)
    summary = evaluator._summary_from_result(result)
    assert result["total"] == 3
    assert result["task_accuracy"] == expected_accuracy
    assert result["answer_extraction_rate"] == expected_accuracy
    assert result["numeric_extraction_rate"] == 2 / 3
    assert result["strict_marker_accuracy"] == 1 / 3
    assert result["strict_marker_extraction_rate"] == 1 / 3
    assert result["gsm8k_scoring_version"] == "final-conclusion-v3"
    assert result["examples"][0]["strict_marker_correct"] is False
    assert result["examples"][0]["numeric_flexible_correct"] is True
    assert result["examples"][2]["extracted_final_answer"] is None
    assert summary["scoring"] == profile
    assert summary["answer_extraction_rate"] == expected_accuracy
    assert summary["strict_marker_accuracy"] == 1 / 3
    assert summary["gsm8k_scoring_version"] == "final-conclusion-v3"


@pytest.mark.parametrize(
    "generated,references,exact,token",
    [
        ("combining words", ["Bini"], False, False),
        ("The Bini people", ["Bini"], False, True),
        ("Roma.\nExtra continuation", ["Rome", "Roma"], True, True),
        ("anything", [""], False, False),
    ],
)
def test_first_line_boundary_metrics_do_not_change_legacy_substring(
    generated, references, exact, token
):
    scores = short_answer_scores(generated, references)
    assert scores["first_line_exact_match"] is exact
    assert scores["first_line_token_match"] is token
    assert scores["first_line_match"] is True
