"""Exercise local release handoff discovery without model or network access."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "release_runtime", ROOT / "scripts/skill_runtime.py"
)
runtime = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime)


def test_missing_materials_and_existing_command(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "ROOT", tmp_path)
    args = runtime.build_parser().parse_args(["release"])
    report = runtime._release_materials(args)
    assert all(
        report[key]["status"] == "pending" for key in ("paper", "video", "reproduction")
    )
    assert report["public_download"] == report["live_demo"] == "unverified"
    assert report["reproduction"]["rerun"] == "unverified"
    (tmp_path / "paper").mkdir()
    (tmp_path / "paper" / "figure.pdf").write_bytes(b"figure")
    assert runtime._release_materials(args)["paper"]["status"] == "pending"


def test_explicit_files_and_partial_run(tmp_path, monkeypatch):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    monkeypatch.setattr(runtime, "ROOT", checkout)
    video = tmp_path / "recording.mp4"
    video.write_bytes(b"media")
    paper = checkout / "submission.tex"
    paper.write_text("manuscript")
    run = checkout / "local_run"
    run.mkdir()
    (run / "command.txt").write_text("python src/surgery.py")
    args = SimpleNamespace(paper=str(paper), video=str(video), run_dir=str(run))
    report = runtime._release_materials(args)
    assert report["paper"]["paths"] == ["submission.tex"]
    assert report["video"]["paths"] == ["<external>/recording.mp4"]
    assert report["reproduction"]["status"] == "pending"
    candidate = report["reproduction"]["candidates"][0]
    assert candidate["directory"] == "local_run"
    assert candidate["present_files"] == ["command.txt"]
    for name in candidate["missing_files"]:
        (run / name).write_text("record")
    assert runtime._release_materials(args)["reproduction"]["status"] == "present"


def test_conventional_files_are_discovered(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "ROOT", tmp_path)
    (tmp_path / "paper").mkdir()
    (tmp_path / "paper/main.tex").write_text("paper")
    (tmp_path / "demos").mkdir()
    (tmp_path / "demos/video.webm").write_bytes(b"media")
    assert runtime._release_materials(SimpleNamespace())["paper"]["paths"] == [
        "paper/main.tex"
    ]
    assert runtime._release_materials(SimpleNamespace())["video"]["paths"] == [
        "demos/video.webm"
    ]
