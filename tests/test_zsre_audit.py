"""Runtime/audit normalization, evidence denominators and training isolation."""

import json

import pytest

from know_surgery.edit_data import (
    EditingRecordNormalizer,
    build_scope_sidecar,
    file_sha256,
    read_records,
    resolve_data_path,
    validate_scope_sidecar,
)
from know_surgery.zsre_audit import audit_dataset, audit_run


def records():
    return [
        {
            "prompt": "A was born in?",
            "target_new": "B",
            "subject": "A",
            "rephrase_prompt": ["Where was A born?"],
            "locality": {
                "Relation_Specificity": [{"prompt": "C?", "ground_truth": "D"}]
            },
            "portability": {"Reasoning": [{"prompt": "E?", "ground_truth": "F"}]},
        }
    ]


def test_knowedit_and_mend_coverage_use_runtime_normalizer(tmp_path):
    path = tmp_path / "data.json"
    rows = records() + [
        {"src": "G?", "alt": "H", "subject": "G", "loc": "I?", "loc_ans": "J"}
    ]
    path.write_text(json.dumps(rows))
    report = audit_dataset(path, 2, file_sha256(path))
    assert not report["errors"]
    assert report["coverage"] == {
        "reliability": 2,
        "generalization": 1,
        "locality": 2,
        "portability": 1,
    }
    assert report["probe_counts"]["locality.Relation_Specificity"] == 2
    assert report["warnings"]  # Missing optional probes stay missing.


def test_parallel_probe_arrays_and_missing_targets():
    normalizer = EditingRecordNormalizer()
    pairs = normalizer._normalize_eval_groups(
        {"group": {"prompt": ["Q", "R"], "ground_truth": ["A", "B"]}}, "locality"
    )
    assert [p["ground_truth"] for p in pairs["group"]] == ["A", "B"]
    assert normalizer._normalize_eval_groups({"prompt": "Q"}, "locality") is None


def test_explicit_missing_path_never_selects_fixture(tmp_path, monkeypatch):
    fixture = tmp_path / "data.json"
    fixture.write_text("[]")
    monkeypatch.delenv("KNOW_SURGERY_DATA_ROOTS", raising=False)
    assert (
        resolve_data_path("missing.json", "data.json", root=tmp_path)
        == tmp_path / "missing.json"
    )
    for base in ("one", "two"):
        (tmp_path / base).mkdir()
        (tmp_path / base / "data.json").write_text("[]")
    with pytest.raises(ValueError, match="Multiple"):
        resolve_data_path(None, "data.json", root=tmp_path, data_roots=["one", "two"])


def test_scope_sidecar_preserves_source_and_rejects_eval_leakage():
    rows = records()
    original = json.dumps(rows)
    training = [
        {"src": f"Training {i}?", "alt": "X", "subject": f"Other {i}"} for i in range(6)
    ]
    sidecar = build_scope_sidecar(rows, training, negatives_per_case=5)
    assert sidecar == build_scope_sidecar(rows, training, negatives_per_case=5)
    assert json.dumps(rows) == original
    validate_scope_sidecar(rows, sidecar)
    sidecar[0]["scope_training_negatives"] = [" WHERE was A born? "]
    with pytest.raises(ValueError, match="disjoint"):
        validate_scope_sidecar(rows, sidecar)


def test_scope_sidecar_rejects_reordering_and_same_subject_pool():
    rows = records()
    with pytest.raises(ValueError, match="Not enough"):
        build_scope_sidecar(
            rows,
            [{"prompt": "Different question", "subject": "A"}],
            negatives_per_case=1,
        )
    with pytest.raises(ValueError, match="identity/order"):
        validate_scope_sidecar(
            rows, [{"case_index": 1, "prompt": rows[0]["prompt"], "target_new": "B"}]
        )


def test_audit_detects_boolean_metrics_missing_cases_and_wrong_counts(tmp_path):
    path = tmp_path / "independent_results.json"
    path.write_text(
        json.dumps(
            {
                "requested_count": 2,
                "successful_cases": 2,
                "success": True,
                "cases": [
                    {"case_index": 0, "success": True, "summary": {"reliability": True}}
                ],
                "aggregate": {"metrics": {}},
            }
        )
    )
    report = audit_run("FT", path, 2, None)
    assert any("invalid score" in e for e in report["errors"])
    assert any("case indices" in e for e in report["errors"])
    assert any("input_manifest" in e for e in report["errors"])


def test_jsonl_contract_rejects_non_objects(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_text('{"prompt":"A"}\nnull\n')
    with pytest.raises(ValueError, match="list of objects"):
        read_records(path)
