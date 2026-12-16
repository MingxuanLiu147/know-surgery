"""Exercise local release handoff discovery without model or network access."""

from types import SimpleNamespace

from know_surgery.workflows import release
from know_surgery.workflows.cli import build_parser


def test_missing_materials_and_existing_command(tmp_path, monkeypatch):
    monkeypatch.setattr(release, "resource_root", lambda: tmp_path)
    args = build_parser().parse_args(["release"])
    report = release._release_materials(args)
    assert all(
        report[key]["status"] == "pending" for key in ("paper", "video", "reproduction")
    )
    assert report["public_download"] == report["live_demo"] == "unverified"
    assert report["reproduction"]["rerun"] == "unverified"
    (tmp_path / "paper").mkdir()
    (tmp_path / "paper" / "figure.pdf").write_bytes(b"figure")
    assert release._release_materials(args)["paper"]["status"] == "pending"


def test_explicit_files_and_partial_run(tmp_path, monkeypatch):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    monkeypatch.setattr(release, "resource_root", lambda: checkout)
    video = tmp_path / "recording.mp4"
    video.write_bytes(b"media")
    paper = checkout / "submission.tex"
    paper.write_text("manuscript")
    run = checkout / "local_run"
    run.mkdir()
    (run / "command.txt").write_text("python src/surgery.py")
    args = SimpleNamespace(paper=str(paper), video=str(video), run_dir=str(run))
    report = release._release_materials(args)
    assert report["paper"]["paths"] == ["submission.tex"]
    assert report["video"]["paths"] == ["<external>/recording.mp4"]
    assert report["reproduction"]["status"] == "pending"
    candidate = report["reproduction"]["candidates"][0]
    assert candidate["directory"] == "local_run"
    assert candidate["present_files"] == ["command.txt"]
    for name in candidate["missing_files"]:
        (run / name).write_text("record")
    assert release._release_materials(args)["reproduction"]["status"] == "present"


def test_conventional_files_are_discovered(tmp_path, monkeypatch):
    monkeypatch.setattr(release, "resource_root", lambda: tmp_path)
    (tmp_path / "paper").mkdir()
    (tmp_path / "paper/main.tex").write_text("paper")
    (tmp_path / "videos").mkdir()
    (tmp_path / "videos/video.webm").write_bytes(b"media")
    assert release._release_materials(SimpleNamespace())["paper"]["paths"] == [
        "paper/main.tex"
    ]
    assert release._release_materials(SimpleNamespace())["video"]["paths"] == [
        "videos/video.webm"
    ]
