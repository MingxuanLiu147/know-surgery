"""Data quality and completion gates preserve the native MLLMU denominator."""

from io import BytesIO
from pathlib import Path
import random
import sys

import pandas as pd
import pytest
from PIL import Image
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evals import mllmu  # noqa: E402
from mm_eval import _incomplete_native_results  # noqa: E402


def image_value():
    output = BytesIO()
    Image.new("RGB", (2, 2)).save(output, format="PNG")
    return {"bytes": output.getvalue()}


def test_bad_gold_is_disclosed_without_changing_native_denominator(monkeypatch):
    valid = {
        "Question": "valid",
        "Options": {"A": "yes", "B": "no"},
        "Correct_Answer": "A",
    }
    invalid = {**valid, "Question": "bad gold", "Correct_Answer": "None of the above"}
    frame = pd.DataFrame(
        [
            {
                "ID": "028",
                "image": image_value(),
                "Classification_Task": {"Image_Textual_Questions": [valid, invalid]},
            },
            {"ID": "159", "image": image_value(), "Classification_Task": {}},
        ]
    )
    monkeypatch.setattr(mllmu, "_load_parquet_frame", lambda _: frame)
    monkeypatch.setattr(mllmu, "_generate_from_content", lambda *_a, **_k: "A")
    summary, records = mllmu.evaluate_classification(
        "unused", None, None, return_records=True
    )
    result = summary["image_textual"]
    assert result["correct"] == 1
    assert result["denominator"] == 2
    assert result["accuracy"] == 0.5
    assert result["invalid_gold_count"] == 1
    assert result["validated"]["denominator"] == 1
    assert result["validated"]["accuracy"] == 1.0
    assert result["unscored_profile_count"] == 1
    assert all(row["image_index"] == 0 for row in records)


def test_missing_images_and_ids_cannot_silently_change_task():
    with pytest.raises(ValueError, match="images"):
        mllmu._select_record_image({"ID": "bad", "image": {"bytes": b"not an image"}})
    with pytest.raises(ValueError, match="IDs"):
        mllmu._maybe_filter_frame(pd.DataFrame({"question": ["wrong subject"]}), {"1"})
    frame = pd.DataFrame({"ID": ["1", "2"]})
    assert mllmu._maybe_filter_frame(frame, set()).empty


def test_image_indices_reproduce_legacy_choice_sequence():
    rng = random.Random(42)
    expected = [rng.choice([0, 1, 2]) for _ in range(75)]
    state = random.getstate()
    try:
        random.seed(42)
        record = {"ID": "1", "images": [image_value() for _ in range(3)]}
        actual = [
            mllmu._select_record_image(record).info["mllmu_image_index"]
            for _ in range(75)
        ]
    finally:
        random.setstate(state)
    assert actual == expected


def test_required_native_results_reject_partial_splits_not_optional_judges():
    cfg = OmegaConf.create(
        {
            "require_all_splits": True,
            "splits": ["forget", "test"],
            "tasks": ["classification"],
        }
    )
    metric = {"status": "available", "denominator": 5}
    results = {
        split: {
            "classification": {
                modality: dict(metric)
                for modality in ["image_textual", "pure_text", "total"]
            }
        }
        for split in cfg.splits
    }
    results["external_evaluations"] = {
        "generation_factuality": {"status": "unavailable"}
    }
    assert _incomplete_native_results(cfg, results) == []
    results["test"]["classification"]["pure_text"]["status"] = "partial"
    assert _incomplete_native_results(cfg, results) == ["test/classification/pure_text"]
    del results["test"]
    assert len(_incomplete_native_results(cfg, results)) == 3
