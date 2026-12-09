"""Separate validation peaks while retaining complete-run memory maxima."""

from types import SimpleNamespace

import torch

from scripts.train_mend_edit_network import _FactorRunProfile


def test_phase_reset_preserves_global_peak_and_measures_both_devices(
    tmp_path, monkeypatch
):
    peaks = {0: [100, 150], 1: [200, 250]}
    resets = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (100, 1000))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "test")
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 50)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 75)
    monkeypatch.setattr(
        torch.cuda, "max_memory_allocated", lambda device: peaks[device][0]
    )
    monkeypatch.setattr(
        torch.cuda, "max_memory_reserved", lambda device: peaks[device][1]
    )

    def reset(device):
        resets.append(device)
        peaks[device] = [50, 75]

    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", reset)
    monkeypatch.setattr(
        "scripts.train_mend_edit_network.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(stdout=""),
    )
    profile = _FactorRunProfile(tmp_path / "profile.jsonl", [0, 1], 10)
    profile("training_started", {})
    profile("validation_started", {})
    assert resets == [0, 1]
    peaks[0] = [80, 125]
    peaks[1] = [220, 275]
    profile("validation_completed", {})
    assert profile.overall_peaks[0] == {
        "max_memory_allocated": 100,
        "max_memory_reserved": 150,
    }
    assert profile.overall_peaks[1] == {
        "max_memory_allocated": 220,
        "max_memory_reserved": 275,
    }
    assert profile.phase_peaks["training"][0]["phase_max_memory_allocated"] == 100
    assert profile.phase_peaks["validation"][0]["phase_max_memory_allocated"] == 80
    assert profile.phase_peaks["validation"][1]["phase_max_memory_allocated"] == 220
