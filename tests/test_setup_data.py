"""Offline unit tests for setup_data.py."""

import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "setup_data.py"


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def test_help_and_list_and_demo():
    assert _run("--help").returncode == 0
    listed = _run("--list")
    assert listed.returncode == 0
    assert "--eval-data" in listed.stdout
    assert "--tofu" in listed.stdout
    demo = _run("--demo")
    assert demo.returncode == 0, demo.stderr
    assert "eiffel_tower.jsonl" in demo.stdout


def test_dry_run_downloads_make_no_network_calls():
    res = _run("--eval-data", "--tofu", "--idk", "--wmdp", "--dry-run")
    assert res.returncode == 0, res.stderr
    assert "open-unlearning/eval" in res.stdout
    assert "locuslab/TOFU" in res.stdout


def test_normalize_custom_data(tmp_path):
    raw = tmp_path / "raw.jsonl"
    raw.write_text(
        json.dumps(
            {
                "subject": "Eiffel Tower",
                "prompt": "The Eiffel Tower is located in the city of",
                "target_old": "Paris",
                "target_new": "Rome",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "cases.jsonl"
    dry = _run(
        "--normalize",
        str(raw),
        "--operation",
        "edit",
        "--output",
        str(out),
        "--dry-run",
    )
    assert dry.returncode == 0, dry.stderr
    assert not out.exists()
    live = _run("--normalize", str(raw), "--operation", "edit", "--output", str(out))
    assert live.returncode == 0, live.stderr
    assert out.is_file()
    assert "Rome" in out.read_text(encoding="utf-8")
