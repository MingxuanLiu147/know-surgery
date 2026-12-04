"""CPU regressions for independent edits, trace files and restart forwarding."""

import hashlib
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from omegaconf import OmegaConf
import torch

import train
from train import _run_training_and_evaluation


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


@pytest.mark.parametrize("resume", [None, "/run/checkpoint-20", True])
def test_training_route_forwards_explicit_resume(tmp_path, resume):
    trainer = Mock()
    trainer.is_world_process_zero.return_value = False
    args = SimpleNamespace(
        do_train=True,
        do_eval=False,
        output_dir=str(tmp_path),
        resume_from_checkpoint=resume,
    )
    _run_training_and_evaluation(trainer, args, OmegaConf.create({}))
    if resume is None:
        trainer.train.assert_called_once_with()
    else:
        trainer.train.assert_called_once_with(resume_from_checkpoint=resume)
    trainer.save_state.assert_called_once_with()
    trainer.save_model.assert_called_once_with(str(tmp_path))


@pytest.mark.parametrize("mode", ["inject", "unlearn"])
def test_raw_manifest_records_local_sources_and_preserves_role_semantics(
    tmp_path, mode
):
    source = tmp_path / "pairs.jsonl"
    contents = b'{"question": "A", "answer": "B"}\n{"question": "C", "answer": "D"}\n'
    source.write_bytes(contents)
    provenance = tmp_path / "provenance.json"
    provenance.write_text("{}")
    role = "train" if mode == "inject" else "forget"
    cfg = OmegaConf.create(
        {
            "task_name": "fixture",
            "data": {
                role: {
                    "qa": {
                        "handler": "QADataset",
                        "args": {
                            "hf_args": {
                                "path": "json",
                                "split": "train",
                                "data_files": [str(source)],
                            }
                        },
                    }
                }
            },
        }
    )
    output = tmp_path / "run"
    write = (
        train._write_injection_input_manifest
        if mode == "inject"
        else train._write_unlearning_input_manifest
    )
    write(output, cfg)
    manifest = json.loads((output / "input_manifest.json").read_text())
    assert manifest["operation"] == ("inject" if mode == "inject" else "unlearning")
    (item,) = manifest["datasets"]
    assert (
        item["split"] == role
        and item["source"] == "json"
        and item["source_split"] == "train"
    )
    assert item["files"] == [
        {
            "path": str(source),
            "records": 2 if mode == "inject" else None,
            "sha256": hashlib.sha256(contents).hexdigest(),
            "provenance_path": str(provenance),
        }
    ]


def test_sequential_history_uses_the_pristine_reference_and_restores_modes(
    tmp_path, monkeypatch
):
    model = torch.nn.Linear(2, 2).train()
    original = torch.nn.Linear(2, 2).eval()
    trainer = SimpleNamespace(model=model)

    def evaluate(*, model, original_model, edit_requests, **kwargs):
        assert original_model is original and edit_requests == ["one", "two"]
        model.eval()
        return {"reliability": 0.5}

    monkeypatch.setattr(train, "_run_inline_edit_evaluation", evaluate)
    callback = train._make_edit_history_callback(
        checkpoints={2},
        trainer=trainer,
        tokenizer=None,
        template_args={},
        eval_cfgs={},
        output_dir=tmp_path,
        original_model=original,
    )
    callback(1, ["one"])
    assert not (tmp_path / "history").exists()
    callback(2, ["one", "two"])
    assert model.training
    index = json.loads((tmp_path / "history/index.json").read_text())
    assert index["reference"] == "pristine_model"
    assert index["checkpoints"][0]["evaluated_request_indices"] == [0, 1]
    assert index["checkpoints"][0]["summary"] == {"reliability": 0.5}
