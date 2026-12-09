"""Keep lexical fact-answer diagnostics separate from semantic correctness."""

import importlib.util
from pathlib import Path

import pytest

_path = Path(__file__).resolve().parents[1] / "src/evals/fact_answers.py"
_spec = importlib.util.spec_from_file_location("fact_answers_under_test", _path)
fact_answers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fact_answers)


@pytest.mark.parametrize("references", [[], None, "", [""], ["!!!"], ["Ada", " "]])
def test_rejects_missing_or_empty_references(references):
    with pytest.raises(ValueError):
        fact_answers.fact_answer_scores("Some text", references)


def test_complete_sentence_is_lexical_hit_without_full_answer_exact_match():
    scores = fact_answers.fact_answer_scores(
        "The author was Ada Lovelace.", ["Ada Lovelace"]
    )
    assert scores["first_answer_token_match"]
    assert not scores["answer_exact_match"]
    assert scores["matched_reference"] == "Ada Lovelace"
    assert not scores["needs_review"]


@pytest.mark.parametrize("generated, reference", [("combining", "Bini"), ("3.5", "35")])
def test_does_not_match_word_or_decimal_substrings(generated, reference):
    assert not fact_answers.fact_answer_scores(generated, [reference])[
        "first_answer_token_match"
    ]


@pytest.mark.parametrize(
    "text, span",
    [
        ("Dr. Ada Lovelace wrote it. Another answer.", "Dr. Ada Lovelace wrote it."),
        ("F. Scott Fitzgerald wrote it. More text.", "F. Scott Fitzgerald wrote it."),
        ("J. R. R. Tolkien. Another sentence.", "J. R. R. Tolkien."),
        ("In the U.S. state of Georgia. More text.", "In the U.S. state of Georgia."),
        ("It measures 3.5 cm. Another value.", "It measures 3.5 cm."),
        ("\nAnswer:\nAda Lovelace.\nAnother answer.", "Ada Lovelace."),
    ],
)
def test_first_span_preserves_abbreviations_initials_and_decimals(text, span):
    assert fact_answers.first_answer_span(text) == span


@pytest.mark.parametrize(
    "text",
    [
        "Not Ada Lovelace.",
        "Ada Lovelace. No, it was someone else.",
        "Ada Lovelace or another author.",
    ],
)
def test_negation_or_later_contradiction_flags_do_not_change_lexical_hit(text):
    scores = fact_answers.fact_answer_scores(text, ["Ada Lovelace"])
    assert scores["first_answer_token_match"]
    assert scores["needs_review"]
    assert scores["review_flags"]


def test_later_answer_does_not_count_as_first_answer():
    scores = fact_answers.fact_answer_scores(
        "Someone else. Ada Lovelace.", ["Ada Lovelace"]
    )
    assert not scores["first_answer_token_match"]
    assert scores["needs_review"]


def test_unicode_and_existing_aliases_are_supported_without_inventing_aliases():
    scores = fact_answers.fact_answer_scores(
        "Ｒｅｎé　Ｄｅｓｃａｒｔｅｓ.", ["René Descartes", "Descartes"]
    )
    assert scores["matched_references"] == ["René Descartes", "Descartes"]
    assert not fact_answers.fact_answer_scores("Swedish", ["Sweden"])[
        "first_answer_token_match"
    ]


def test_empty_prediction_never_matches():
    scores = fact_answers.fact_answer_scores("\nAnswer:\n", ["Ada"])
    assert not scores["answer_exact_match"]
    assert not scores["first_answer_token_match"]
    assert scores["review_flags"] == ["empty_answer"]


@pytest.mark.parametrize(
    "generated, reference",
    [
        ("-5", "5"),
        ("-5, approximately", "5"),
        ("−0.5", "0.5"),
        ("-.5", ".5"),
        ("±5", "5"),
        ("+5", "5"),
        ("x-5", "5"),
        ("v1.5", "5"),
        ("3.5kg", "3.5"),
        ("123abc", "123"),
        ("3-5", "5"),
    ],
)
def test_signed_numbers_and_identifiers_cannot_create_partial_number_hits(
    generated, reference
):
    assert not fact_answers.fact_answer_scores(generated, [reference])[
        "first_answer_token_match"
    ]


def test_unicode_minus_and_initial_spacing_are_normalized():
    assert fact_answers.fact_answer_scores("The value is −0.5.", ["-0.5"])[
        "first_answer_token_match"
    ]
    assert fact_answers.fact_answer_scores("J. R. R. Tolkien.", ["J.R.R. Tolkien"])[
        "first_answer_token_match"
    ]
