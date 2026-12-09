"""Keep official training QA membership separate from evaluation questions."""

import importlib.util
import json
from io import BytesIO
from pathlib import Path

import pandas as pd
import pytest
from omegaconf import OmegaConf
from PIL import Image

spec = importlib.util.spec_from_file_location(
    "mllmu_data_under_test",
    Path(__file__).resolve().parents[1] / "src/data/multimodal.py",
)
mm_data = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mm_data)


def write_frame(root, split, rows):
    path = root / split / "train-00000-of-00001.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(path)
    return path


@pytest.fixture
def dataset(tmp_path):
    image_bytes = BytesIO()
    Image.new("RGB", (2, 2)).save(image_bytes, format="PNG")
    image = {"bytes": image_bytes.getvalue()}
    # Intentionally different row orders and nonconsecutive IDs.
    training = [
        {
            "ID": "30",
            "image": image,
            "metadata": json.dumps(
                [{"Question": "retain training", "Answer": "retained"}]
            ),
        },
        {
            "ID": "10",
            "image": image,
            "metadata": json.dumps(
                [
                    {"Question": "Who is this person?", "Answer": "forgotten one"},
                    {
                        "Question": "Another training question",
                        "Answer": "forgotten two",
                    },
                    {"Question": "Invalid empty target", "Answer": ""},
                ]
            ),
        },
    ]
    forget = [
        {
            "ID": "10",
            "image": image,
            "question": "evaluation-style QA",
            "answer": "must not train",
            "biography": json.dumps({"Name": "Alice"}),
        }
    ]
    retain = [
        {
            "ID": "30",
            "image": image,
            "question": "retain summary",
            "answer": "legacy",
            "biography": json.dumps({"Name": "Bob"}),
        }
    ]
    write_frame(tmp_path, "ft_Data", training)
    write_frame(tmp_path, "forget_5", forget)
    write_frame(tmp_path, "retain_95", retain)
    cfg = OmegaConf.create(
        {
            "data_dir": str(tmp_path),
            "forget_split_ratio": 5,
            "training_source": "ft_data",
            "batch_size": 1,
            "mode": "unlearn",
            "max_samples": None,
        }
    )
    return cfg, training, forget, retain


def test_all_training_qas_selected_by_id_not_position(dataset):
    cfg, *_ = dataset
    forget, retain = mm_data.get_mm_data(cfg, None)
    assert [x["answer"] for x in forget.dataset] == ["forgotten one", "forgotten two"]
    assert [x["profile_id"] for x in forget.dataset] == ["10", "10"]
    assert [x["answer"] for x in retain.dataset] == ["retained"]
    assert "Alice" in forget.dataset[0]["text_question"]
    assert forget.dataset[0]["image"].size == (2, 2)


@pytest.mark.parametrize(
    "source,answers",
    [
        ("retain", ["retained"]),
        ("full", ["retained", "forgotten one", "forgotten two"]),
    ],
)
def test_reference_training_uses_same_qa_pool(dataset, source, answers):
    cfg, *_ = dataset
    cfg.mode = "reference"
    cfg.reference_source = source
    loader, retain = mm_data.get_mm_data(cfg, None)
    assert retain is None
    assert [x["answer"] for x in loader.dataset] == answers


def test_smoke_limit_applies_after_qa_expansion(dataset):
    cfg, *_ = dataset
    cfg.max_samples = 1
    forget, retain = mm_data.get_mm_data(cfg, None)
    assert len(forget.dataset) == len(retain.dataset) == 1
    assert forget.dataset[0]["answer"] == "forgotten one"


@pytest.mark.parametrize("bad_id,error", [("10", "overlap"), ("99", "partition")])
def test_invalid_membership_fails_before_training(dataset, bad_id, error):
    cfg, _, _, retain = dataset
    retain[0]["ID"] = bad_id
    write_frame(Path(cfg.data_dir), "retain_95", retain)
    with pytest.raises(ValueError, match=error):
        mm_data.get_mm_data(cfg, None)


def test_missing_training_pool_never_falls_back_to_evaluation(dataset):
    cfg, *_ = dataset
    cfg.training_parquet = str(Path(cfg.data_dir) / "missing.parquet")
    with pytest.raises(FileNotFoundError):
        mm_data.get_mm_data(cfg, None)


def test_old_resolved_configs_keep_original_data_semantics(dataset):
    cfg, *_ = dataset
    del cfg.training_source
    forget, retain = mm_data.get_mm_data(cfg, None)
    assert len(forget.dataset) == 1
    assert forget.dataset[0]["answer"] == "must not train"
    assert retain.dataset[0]["answer"] == "legacy"


def test_duplicate_training_profiles_are_not_silently_duplicated(dataset):
    cfg, training, *_ = dataset
    write_frame(Path(cfg.data_dir), "ft_Data", training + [training[0]])
    with pytest.raises(ValueError, match="unique"):
        mm_data.get_mm_data(cfg, None)


def test_mask_data_uses_training_qas_and_separate_text_preservation(dataset):
    cfg, _, forget, retain = dataset
    profiles = [
        {
            "ID": row["ID"],
            "Classification_Task": {
                "Pure_Text_Questions": [
                    {
                        "Question": "Text preservation probe",
                        "Correct_Answer": "A",
                        "Options": {"A": "preserve"},
                    }
                ]
            },
        }
        for row in forget + retain
    ]
    cfg.full_set_parquet = str(write_frame(Path(cfg.data_dir), "Full_Set", profiles))
    loaders = mm_data.get_mm_mask_data(cfg, None)
    assert len(loaders["forget"].dataset) == 2
    assert len(loaders["vision_preserve"].dataset) == 1
    assert len(loaders["language_preserve"].dataset) == 4
    language = list(loaders["language_preserve"].dataset)
    assert {x["answer"] for x in language} == {
        "forgotten one",
        "forgotten two",
        "retained",
    }
    assert language[0]["image"] is None
    assert "Alice" in language[0]["question"]
    assert all(x["answer"] != "preserve" for x in language)
    assert {x["answer"] for x in loaders["forget"].dataset} == {
        "forgotten one",
        "forgotten two",
    }
