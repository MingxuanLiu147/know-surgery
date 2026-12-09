"""Small local inputs and optional archived resources for regression tests."""

import json
import os
from pathlib import Path

import pytest


@pytest.fixture
def counterfact_file(tmp_path):
    """A synthetic edit with the same fields accepted by CounterFactDataset."""
    path = tmp_path / "counterfact.json"
    path.write_text(
        json.dumps(
            [
                {
                    "subject": "Example Observatory",
                    "prompt": "Example Observatory is in",
                    "ground_truth": "Northfield",
                    "target_new": "Southfield",
                }
            ]
        ),
        encoding="utf-8",
    )
    return path


@pytest.fixture
def historical_injection_root(monkeypatch):
    """Use the optional archived checkout only for tests of its retired recipes."""
    setting = "KNOW_SURGERY_HISTORICAL_INJECTION_ROOT"
    value = os.environ.get(setting)
    if value is None:
        pytest.skip(
            f"Retired injection research inputs require an archived checkout via {setting}"
        )
    root = Path(value).expanduser().resolve()
    for relative in (
        "configs/surgery.yaml",
        "scripts/prepare_injection_diagnostics.py",
    ):
        if not (root / relative).is_file():
            pytest.fail(
                f"{setting} points to an incomplete archive: missing {relative}"
            )
    import surgery

    monkeypatch.setattr(surgery, "config_dir", lambda: root / "configs")
    return root
