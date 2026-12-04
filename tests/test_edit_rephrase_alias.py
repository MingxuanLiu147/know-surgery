"""Editing imports and plans should retain singular rephrase probes."""

import pytest

from know_surgery.data_contract import build_cases, normalize_record
from webui.backend.data_import import canonicalize_records, default_field_mapping


def edit_record(**fields):
    return {
        "id": "sample",
        "subject": "artifact",
        "prompt": "Where is the artifact?",
        "target_new": "Storage",
        **fields,
    }


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        ({}, []),
        ({"rephrase_prompt": None}, []),
        ({"rephrase_prompt": ""}, []),
        ({"rephrase_prompt": "   "}, []),
        ({"rephrase_prompt": []}, []),
        ({"rephrase_prompt": " Which location? "}, ["Which location?"]),
        (
            {"rephrase_prompt": [{"question": "Where?", "source_id": 12}, "", "Site?"]},
            ["Where?", "Site?"],
        ),
        ({"rephrase_prompts": ["Earlier?"], "rephrase_prompt": "Other?"}, ["Earlier?"]),
        ({"rephrase_prompts": [], "rephrase_prompt": "Other?"}, []),
        ({"rephrase": "Existing?", "rephrase_prompt": "Other?"}, ["Existing?"]),
        ({"generalization": "Existing?"}, ["Existing?"]),
    ],
)
def test_edit_rephrase_counts_and_source_fields(fields, expected):
    record = edit_record(source={"entry": 27}, provenance={"row": 3}, **fields)
    normalized = normalize_record(record, "edit")
    [case], manifest = build_cases([record], "edit")
    assert normalized.get("rephrase_prompts", []) == expected
    assert case.get("rephrase_prompts", []) == expected
    for row in [normalized, case]:
        assert row["source"] == record["source"]
        assert row["provenance"] == record["provenance"]
        if "rephrase_prompt" in fields:
            assert row["rephrase_prompt"] == fields["rephrase_prompt"]
    assert manifest["probe_counts"] == {
        "rephrase": len(expected),
        "locality": 0,
        "portability": 0,
    }
    assert ("rephrase" in manifest["missing_probes"]) == (not expected)


def test_upload_preserves_singular_source_and_explicit_mapping():
    record = edit_record(
        rephrase_prompt=[{"question": "Where?", "source_id": 12}],
        alternate="Explicit?",
    )
    mapping = default_field_mapping("edit")
    [uploaded] = canonicalize_records("edit", [record], mapping)
    assert uploaded["rephrase_prompt"] == record["rephrase_prompt"]
    assert uploaded["rephrase_prompts"] == ["Where?"]
    [remapped] = canonicalize_records(
        "edit", [record], {**mapping, "rephrase": "alternate"}
    )
    assert remapped["rephrase_prompts"] == ["Explicit?"]
    assert remapped["rephrase_prompt"] == record["rephrase_prompt"]
