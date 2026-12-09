"""Factor-MEND pause, resume, archive validation and trainer-factory round trips."""

import copy

import pytest
import torch


from test_mend_local_completion import (
    make_editor,
    request,
    single_cpu_thread as single_cpu_thread,
    splits,
    train,
    tokenizer,
)


def test_cpu_checkpoint_cannot_silently_resume_with_new_cuda_rng_streams(
    tmp_path, monkeypatch
):
    first = make_editor(tmp_path / "first")
    train(first, tmp_path / "state.pt", stop_after_steps=1)
    resumed = make_editor(tmp_path / "resumed")
    before = copy.deepcopy(resumed.networks.state_dict())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    with pytest.raises(ValueError, match="visible-device topology"):
        train(resumed, tmp_path / "new.pt", resume_from=tmp_path / "state.pt")
    for key, value in resumed.networks.state_dict().items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)


@pytest.mark.parametrize("budget", [0, -1, True, 1.5])
def test_mend_bounded_pause_rejects_invalid_step_count(tmp_path, budget):
    editor = make_editor(tmp_path)
    with pytest.raises(ValueError, match="stop_after_steps"):
        train(editor, tmp_path / "state.pt", stop_after_steps=budget)


def test_no_random_or_compact_checkpoint_can_be_used(tmp_path):
    editor = make_editor(tmp_path)
    with pytest.raises(RuntimeError, match="trained factor"):
        editor.edit(request("Alice"))
    with pytest.raises(RuntimeError, match="completed training"):
        editor.save_edit_network(tmp_path / "random.pt")
    with pytest.raises(ValueError, match="compact"):
        editor._load_payload({"format": "know_surgery_compact_mend_v2"})


def test_optimizer_rng_sample_order_resume_is_exact(tmp_path):
    uninterrupted = make_editor(tmp_path / "full")
    torch.manual_seed(17)
    complete = train(uninterrupted, tmp_path / "full.pt")
    interrupted = make_editor(tmp_path / "part")
    torch.manual_seed(17)
    part = train(interrupted, tmp_path / "part.pt", stop_after_steps=1)
    assert not part["completed"]
    with pytest.raises(RuntimeError, match="completed training"):
        interrupted.save_edit_network(tmp_path / "premature.pt")
    restored = make_editor(tmp_path / "restored")
    resumed = train(restored, tmp_path / "resumed.pt", resume_from=tmp_path / "part.pt")
    assert complete["history"] == resumed["history"]
    assert complete["validation"] == resumed["validation"]
    for key, tensor in uninterrupted.networks.state_dict().items():
        torch.testing.assert_close(
            tensor, restored.networks.state_dict()[key], rtol=0, atol=0
        )
    torch.testing.assert_close(
        uninterrupted.edit_lrs, restored.edit_lrs, rtol=0, atol=0
    )
    full = torch.load(tmp_path / "full.pt", weights_only=True)
    resumed_checkpoint = torch.load(tmp_path / "resumed.pt", weights_only=True)
    assert full["progress"] == resumed_checkpoint["progress"]
    for key, state in full["optimizer"]["state"].items():
        for name, value in state.items():
            torch.testing.assert_close(
                value,
                resumed_checkpoint["optimizer"]["state"][key][name],
                rtol=0,
                atol=0,
            )


def test_training_observer_keeps_exact_recovery_and_records_consumed_examples(tmp_path):
    full = make_editor(tmp_path / "full")
    full_events = []
    complete = train(
        full,
        tmp_path / "full.pt",
        event_callback=lambda name, row: full_events.append((name, row)),
    )
    part = make_editor(tmp_path / "part")
    part_events = []
    train(
        part,
        tmp_path / "part.pt",
        stop_after_steps=1,
        event_callback=lambda name, row: part_events.append((name, row)),
    )
    restored = make_editor(tmp_path / "restored")
    resumed_events = []
    resumed = train(
        restored,
        tmp_path / "resumed.pt",
        resume_from=tmp_path / "part.pt",
        event_callback=lambda name, row: resumed_events.append((name, row)),
    )

    def examples(rows):
        return [row for name, row in rows if name == "example_completed"]

    assert examples(full_events) == examples(part_events) + examples(resumed_events)
    assert len(examples(full_events)) == 6
    assert resumed_events[0] == ("resume_loaded", {"step": 1})
    assert complete["history"] == resumed["history"]
    for name, value in full.networks.state_dict().items():
        torch.testing.assert_close(
            value, restored.networks.state_dict()[name], rtol=0, atol=0
        )


def test_resume_rejects_changed_data_and_checkpoint_rejects_wrong_model(tmp_path):
    editor = make_editor(tmp_path / "train")
    train(editor, tmp_path / "state.pt")
    path = tmp_path / "editor.pt"
    editor.save_edit_network(path)
    wrong = copy.deepcopy(editor.model)
    with torch.no_grad():
        next(wrong.parameters()).add_(0.01)
    with pytest.raises(ValueError, match="identity|weights|state"):
        make_editor(tmp_path / "wrong", model=wrong, edit_network_path=str(path))
    with pytest.raises(ValueError, match="configuration"):
        make_editor(
            tmp_path / "config",
            model=copy.deepcopy(editor.model),
            rank=3,
            edit_network_path=str(path),
        )
    training, validation = splits()
    training[0].target_new = "Tokyo"
    with pytest.raises(ValueError, match="contract"):
        editor.train_edit_network(
            training,
            validation_requests=validation,
            max_steps=3,
            batch_size=2,
            lr=1e-5,
            lr_lr=1e-5,
            seed=6,
            resume_from=tmp_path / "state.pt",
        )


def test_checkpoint_receipt_matches_export_bytes(tmp_path):
    import hashlib
    import json

    editor = make_editor(tmp_path)
    train(editor, tmp_path / "train.pt")
    target = tmp_path / "editor.pt"
    editor.save_edit_network(target)
    receipt = json.loads((tmp_path / "editor.pt.metadata.json").read_text())
    assert (
        receipt["checkpoint_sha256"] == hashlib.sha256(target.read_bytes()).hexdigest()
    )
    assert receipt["config"] == editor._config()
    assert receipt["training_metadata"]["completed"]


def test_hydra_trainer_factory_loads_trained_network_with_listconfig(tmp_path):
    from omegaconf import ListConfig, OmegaConf

    from trainer import load_trainer

    trained = make_editor(tmp_path / "training")
    train(trained, tmp_path / "training.pt")
    archive = tmp_path / "factor.pt"
    trained.save_edit_network(archive)
    settings = {
        key: value
        for key, value in trained._config().items()
        if key not in {"outer_objective", "factor_dtype"}
    }
    settings["edit_network_path"] = str(archive)
    config = OmegaConf.create(
        {
            "handler": "MENDFactorEditor",
            "args": {
                "output_dir": str(tmp_path / "loaded"),
                "use_cpu": True,
                "report_to": "none",
                "disable_tqdm": True,
            },
            "method_args": settings,
        }
    )
    assert isinstance(config.method_args.inner_params, ListConfig)
    loaded, _ = load_trainer(
        config, model=copy.deepcopy(trained.model), tokenizer=tokenizer()
    )
    assert loaded._config() == trained._config()
    assert loaded._pretrained_loaded
    expected = trained._updates(request("Erin"), update_stats=False)
    actual = loaded._updates(request("Erin"), update_stats=False)
    for name in expected:
        torch.testing.assert_close(expected[name], actual[name], rtol=0, atol=0)
    assert loaded.edit(request("Erin"))["success"]


@pytest.mark.parametrize("buffer_name", ["count", "mean", "m2"])
@pytest.mark.parametrize("operation", ["save", "load"])
def test_changed_normalization_state_cannot_use_prior_validation(
    tmp_path, buffer_name, operation
):
    editor = make_editor(tmp_path)
    train(editor, tmp_path / "training.pt")
    target = tmp_path / "editor.pt"
    if operation == "save":
        network = next(iter(editor.networks.values()))
        with torch.no_grad():
            getattr(network, buffer_name).add_(1)
        with pytest.raises(RuntimeError, match="network state.*validated"):
            editor.save_edit_network(target)
        assert not target.exists()
    else:
        editor.save_edit_network(target)
        payload = torch.load(target, weights_only=True)
        key = next(
            name for name in payload["networks"] if name.endswith("." + buffer_name)
        )
        payload["networks"][key].add_(1)
        damaged = tmp_path / "changed_normalization.pt"
        torch.save(payload, damaged)
        with pytest.raises(ValueError, match="network state.*validated"):
            make_editor(
                tmp_path / "loaded",
                model=copy.deepcopy(editor.model),
                edit_network_path=str(damaged),
            )


def test_calibration_cannot_export_or_resume_as_formal_training(tmp_path):
    editor = make_editor(tmp_path)
    result = train(editor, tmp_path / "calibration.pt", purpose="calibration")
    assert result["completed"] and result["purpose"] == "calibration"
    assert not editor._pretrained_loaded
    with pytest.raises(RuntimeError, match="completed training"):
        editor.save_edit_network(tmp_path / "fake_formal.pt")
    with pytest.raises(ValueError, match="contract"):
        train(
            editor,
            tmp_path / "formal.pt",
            resume_from=tmp_path / "calibration.pt",
            purpose="training",
        )
    training, validation = splits()
    with pytest.raises(ValueError, match="contract"):
        editor.train_edit_network(
            training,
            validation_requests=validation,
            max_steps=4,
            batch_size=2,
            lr=1e-5,
            lr_lr=1e-5,
            seed=6,
            resume_from=tmp_path / "calibration.pt",
            purpose="calibration",
        )
