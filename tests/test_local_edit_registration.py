"""Regression checks for selecting a local dataset through the native edit route."""

import argparse
import importlib.util
import json
from pathlib import Path
import shutil

import pytest

ROOT = Path(__file__).resolve().parents[1]


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


register = script("register_edit_dataset")


def test_registration_loads_both_selections(tmp_path, monkeypatch):
    import surgery

    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    monkeypatch.setattr(register, "ROOT", tmp_path)
    monkeypatch.setattr(surgery, "config_dir", lambda: tmp_path / "configs")
    source = tmp_path / "local.jsonl"
    row = {
        "subject": "Widget",
        "prompt": "Widget color",
        "target_new": "green",
        "change": {"before": "blue", "origin": "ledger"},
        "id": 31,
        "alternative": ["Which color is the Widget?"],
        "controls": {"questions": ["A stop sign is"], "answers": ["red"]},
    }
    source.write_text(json.dumps(row) + "\n")
    args = argparse.Namespace(
        input=source,
        name="Inventory",
        map=[
            "target_old=change.before",
            "source=change.origin",
            "rephrase_prompts=alternative",
            "locality_prompt=controls.questions",
            "locality_answer=controls.answers",
        ],
        max_length=32,
        split="dev",
        output_dir=tmp_path / "prepared",
        regression_dataset="Canonical_edit",
        regression_fixture=ROOT / "demos/editing/replacement/requests.jsonl",
    )
    register.register(args)
    register.register(args)
    dataset = register.load_selection("Inventory")
    [request] = dataset.to_edit_requests()
    assert (request.target_new, request.target_old) == ("green", "blue")
    assert request.rephrase_prompts == row["alternative"]
    assert request.locality_inputs == {
        "locality": [{"prompt": "A stop sign is", "ground_truth": "red"}]
    }
    case = json.loads((args.output_dir / "cases.jsonl").read_text())
    assert (case["id"], case["source"]) == (31, "ledger")
    receipt = json.loads((args.output_dir / "registration.json").read_text())
    assert receipt["source_records"] == [{"line": 1, "id": 31}]
    assert receipt["regression"]["before"] == receipt["regression"]["after"]
    assert receipt["regression"]["before"]["target_new"]
    assert receipt["regression"]["matched"] is True
    assert json.loads(source.read_text()) == row

    args.map = ["prompt=change.missing"]
    args.name = "Invalid"
    with pytest.raises(ValueError, match="change.missing"):
        register.register(args)
    assert not (tmp_path / "configs/data/datasets/Invalid.yaml").exists()


@pytest.mark.parametrize(
    "entries",
    [
        ["source"],
        ["custom=source"],
        ["prompt=q", "prompt=q2"],
        ["portability_prompt=q"],
        ["locality_prompt=q", "locality_answer=a", "locality_inputs=probes"],
    ],
)
def test_rejects_invalid_field_mappings(entries):
    with pytest.raises(ValueError):
        register.mapping(entries)


def test_refuses_to_drop_incomplete_nested_probes():
    with pytest.raises(ValueError):
        register.probes(
            {"saved": [{"prompt": "First?", "answer": "a"}, {"question": "Second?"}]},
            "locality",
        )


def test_native_aliases_preserve_the_targets_and_probes():
    row = {
        "subject": "Archive",
        "prompt": "Archive location",
        "target_new": "West",
        "target_true": "East",
        "rephrase": "Where is the archive?",
        "portability": {"route": {"question": "Send records to", "expected": "West"}},
    }
    case = register.convert(row, {})
    assert case["target_old"] == "East"
    assert case["rephrase_prompts"] == ["Where is the archive?"]
    assert case["portability_inputs"]["route"] == [
        {"prompt": "Send records to", "ground_truth": "West"}
    ]
