"""Exact and interrupted SERAC training through the editor and CLI."""

import copy
import importlib.util
import json
import random

import numpy as np
import pytest
import torch


from test_memory_edit_algorithms import ROOT, resume_editor, resume_rows, tokenizer


@pytest.mark.parametrize("stop_step", [1, 2, 3])
def test_serac_resume_matches_continuous_training_with_dropout_and_tail_batch(
    tmp_path, monkeypatch, stop_step
):
    settings = {"num_epochs": 2, "batch_size": 2, "lr": 1e-3}

    def record_batches(editor):
        batches = []
        original = editor._scope_log_similarities

        def record(prompts, queries):
            batches.append(list(prompts))
            # Exercise non-Torch RNG restoration as well as genuine dropout.
            random.random()
            np.random.random()
            return original(prompts, queries)

        monkeypatch.setattr(editor, "_scope_log_similarities", record)
        return batches

    continuous = resume_editor(tmp_path / "continuous")
    full_batches = record_batches(continuous)
    full_history = continuous.train_serac(resume_rows(), **settings)
    full_rng = (torch.rand(4), random.random(), np.random.random())

    first = resume_editor(tmp_path / "first")
    first_batches = record_batches(first)
    checkpoint = tmp_path / "checkpoint.pt"
    first.train_serac(
        resume_rows(),
        **settings,
        checkpoint_path=checkpoint,
        checkpoint_every=1,
        stop_after_steps=stop_step,
    )
    assert first.training_metadata["status"] == "incomplete"
    assert first.training_metadata["optimizer_steps"] == stop_step
    with pytest.raises(RuntimeError, match="offline-trained"):
        first.save_archive(tmp_path / "must_not_exist.pt")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert saved["progress"] == {
        "optimizer_steps": stop_step,
        "next_epoch": stop_step // 2,
        "next_record_offset": (stop_step % 2) * 2,
    }
    assert saved["optimizer"]["state"]
    assert saved["contract"]["scheduler"] is None

    resumed = resume_editor(tmp_path / "resumed")
    remaining_batches = record_batches(resumed)
    torch.manual_seed(888)
    random.seed(888)
    np.random.seed(888)
    final_checkpoint = tmp_path / "finished.pt"
    resumed_history = resumed.train_serac(
        resume_rows(),
        **settings,
        resume_from_checkpoint=checkpoint,
        checkpoint_path=final_checkpoint,
        checkpoint_every=1,
    )
    resumed_rng = (torch.rand(4), random.random(), np.random.random())
    assert first_batches + remaining_batches == full_batches
    assert resumed_history == full_history
    assert resumed.training_metadata["optimizer_steps"] == 4
    assert resumed.training_metadata["resume_start_optimizer_step"] == stop_step
    assert resumed.training_metadata["status"] == "trained"
    for left, right in (
        (continuous.classifier, resumed.classifier),
        (continuous.replacement, resumed.replacement),
    ):
        for name, value in left.state_dict().items():
            torch.testing.assert_close(value, right.state_dict()[name], rtol=0, atol=0)
    torch.testing.assert_close(full_rng[0], resumed_rng[0], rtol=0, atol=0)
    assert full_rng[1:] == resumed_rng[1:]
    final = torch.load(final_checkpoint, map_location="cpu", weights_only=True)
    assert final["progress"] == {
        "optimizer_steps": 4,
        "next_epoch": 2,
        "next_record_offset": 0,
    }


@pytest.mark.parametrize(
    "change",
    [
        "data",
        "batch",
        "lr",
        "base",
        "auxiliary",
        "progress",
        "optimizer",
        "weight_nan",
        "optimizer_nan",
    ],
)
def test_serac_resume_rejects_changed_inputs_settings_or_progress(tmp_path, change):
    settings = {"num_epochs": 2, "batch_size": 2, "lr": 1e-3}
    first = resume_editor(tmp_path / "first")
    checkpoint = tmp_path / "checkpoint.pt"
    first.train_serac(
        resume_rows(), **settings, checkpoint_path=checkpoint, stop_after_steps=1
    )
    resumed = resume_editor(tmp_path / "resumed")
    rows = resume_rows()
    if change == "data":
        rows[0]["target_new"] = "Tokyo"
    elif change == "batch":
        settings["batch_size"] = 1
    elif change == "lr":
        settings["lr"] = 2e-3
    elif change == "base":
        with torch.no_grad():
            next(resumed.model.parameters()).add_(0.01)
    elif change == "auxiliary":
        with torch.no_grad():
            next(resumed.replacement.parameters()).add_(0.01)
    elif change in {"progress", "optimizer", "weight_nan", "optimizer_nan"}:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if change == "progress":
            state["progress"]["next_record_offset"] = 0
        elif change == "optimizer":
            state["optimizer"]["param_groups"][0]["lr"] = 0.1
        elif change == "weight_nan":
            next(iter(state["auxiliary_weights"]["scope"].values())).fill_(float("nan"))
        else:
            next(iter(state["optimizer"]["state"].values()))["exp_avg"].fill_(
                float("nan")
            )
        torch.save(state, checkpoint)
    before = copy.deepcopy(resumed.replacement.state_dict())
    with pytest.raises(ValueError):
        resumed.train_serac(rows, **settings, resume_from_checkpoint=checkpoint)
    for name, value in resumed.replacement.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)
    assert not resumed._pretrained_loaded


def test_serac_failed_step_recovers_from_last_atomic_checkpoint(tmp_path, monkeypatch):
    settings = {"num_epochs": 1, "batch_size": 2, "lr": 1e-3}
    expected = resume_editor(tmp_path / "expected")
    expected.train_serac(resume_rows(), **settings)
    interrupted = resume_editor(tmp_path / "interrupted")
    original = interrupted._scope_log_similarities
    calls = 0

    def fail_second_batch(prompts, queries):
        nonlocal calls
        calls += 1
        if calls == 2:
            torch.rand(7)
            raise RuntimeError("injected training failure after checkpoint")
        return original(prompts, queries)

    monkeypatch.setattr(interrupted, "_scope_log_similarities", fail_second_batch)
    checkpoint = tmp_path / "last_good.pt"
    with pytest.raises(RuntimeError, match="injected training failure"):
        interrupted.train_serac(
            resume_rows(), **settings, checkpoint_path=checkpoint, checkpoint_every=1
        )
    assert interrupted.training_metadata == {"status": "failed", "optimizer_steps": 1}
    assert not interrupted._pretrained_loaded
    assert not checkpoint.with_name(checkpoint.name + ".tmp").exists()
    resumed = resume_editor(tmp_path / "resumed")
    resumed.train_serac(resume_rows(), **settings, resume_from_checkpoint=checkpoint)
    assert (
        resumed.training_metadata["trained_weights_sha256"]
        == expected.training_metadata["trained_weights_sha256"]
    )
    assert resumed.training_metadata["history"] == expected.training_metadata["history"]


@pytest.mark.parametrize("network", ["classifier", "replacement"])
def test_serac_nonfinite_final_update_preserves_last_good_checkpoint(
    tmp_path, monkeypatch, network
):
    editor = resume_editor(tmp_path / "training")
    original_step = torch.optim.Adam.step
    calls = 0

    def corrupt_final_update(optimizer, *args, **kwargs):
        nonlocal calls
        result = original_step(optimizer, *args, **kwargs)
        calls += 1
        if calls == 2:
            with torch.no_grad():
                next(getattr(editor, network).parameters()).fill_(float("nan"))
        return result

    monkeypatch.setattr(torch.optim.Adam, "step", corrupt_final_update)
    checkpoint = tmp_path / "last_good.pt"
    with pytest.raises(ValueError, match="optimizer update contains non-finite"):
        editor.train_serac(
            resume_rows(),
            num_epochs=1,
            batch_size=2,
            lr=1e-3,
            checkpoint_path=checkpoint,
            checkpoint_every=1,
        )
    assert editor.training_metadata == {"status": "failed", "optimizer_steps": 1}
    assert not editor._pretrained_loaded
    with pytest.raises(RuntimeError, match="offline-trained"):
        editor.save_archive(tmp_path / "invalid_archive.pt")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert saved["progress"]["optimizer_steps"] == 1
    assert all(
        torch.isfinite(value).all()
        for section in saved["auxiliary_weights"].values()
        for value in section.values()
    )
    assert not checkpoint.with_name(checkpoint.name + ".tmp").exists()


def test_serac_rng_checkpoint_touches_only_the_selected_cuda_device(monkeypatch):
    import trainer.edit.serac as module

    device = torch.device("cuda:3")
    calls = []
    monkeypatch.setattr(
        torch.cuda,
        "get_rng_state",
        lambda selected: calls.append(("get", selected))
        or torch.tensor([1], dtype=torch.uint8),
    )
    monkeypatch.setattr(
        torch.cuda,
        "set_rng_state",
        lambda state, selected: calls.append(("set", selected)),
    )
    state = module._training_rng_state(device)
    module._restore_training_rng(state, device)
    assert calls == [("get", device), ("set", device)]


def test_serac_cli_marks_incomplete_then_resumes_to_trained_archive(
    tmp_path, monkeypatch
):
    import sys

    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(
        "serac_resume_cli", ROOT / "scripts/train_serac.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    models = resume_editor(tmp_path / "source")
    paths = {name: tmp_path / name for name in ("base", "scope", "counterfactual")}
    for name, model in (
        ("base", models.model),
        ("scope", models.classifier),
        ("counterfactual", models.replacement),
    ):
        model.save_pretrained(paths[name])
        tokenizer().save_pretrained(paths[name])
    data, heldout = tmp_path / "training.json", tmp_path / "heldout.json"
    data.write_text(json.dumps(resume_rows()))
    heldout.write_text(
        json.dumps(
            [{"prompt": "Grace city ?", "subject": "Grace", "target_new": "Tokyo"}]
        )
    )
    arguments = [
        "train_serac.py",
        "--model",
        str(paths["base"]),
        "--scope-model",
        str(paths["scope"]),
        "--counterfactual-model",
        str(paths["counterfactual"]),
        "--data",
        str(data),
        "--heldout",
        str(heldout),
        "--device",
        "cpu",
        "--base-dtype",
        "float32",
        "--epochs",
        "2",
        "--batch-size",
        "2",
        "--lr",
        "0.001",
        "--max-length",
        "64",
        "--checkpoint-every",
        "1",
    ]
    first = tmp_path / "cli_first"
    monkeypatch.setattr(
        sys, "argv", arguments + ["--output", str(first), "--stop-after-steps", "1"]
    )
    module.main()
    assert (
        json.loads((first / "training_summary.json").read_text())["status"]
        == "incomplete"
    )
    assert (first / "training_checkpoint.pt").exists()
    assert not (first / "serac_auxiliary.pt").exists()
    resumed = tmp_path / "cli_resumed"
    monkeypatch.setattr(
        sys,
        "argv",
        arguments
        + [
            "--output",
            str(resumed),
            "--resume-from-checkpoint",
            str(first / "training_checkpoint.pt"),
        ],
    )
    module.main()
    report = json.loads((resumed / "training_summary.json").read_text())
    assert report["status"] == "trained"
    assert report["resume_start_optimizer_step"] == 1
    assert (resumed / "serac_auxiliary.pt").is_file()
