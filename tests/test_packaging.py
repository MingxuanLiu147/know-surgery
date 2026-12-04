"""Public source and distribution checks. Pass release archives to check their contents."""

from __future__ import annotations

from fnmatch import fnmatch
from pathlib import Path, PurePosixPath
import runpy
import subprocess
import sys
import tarfile
import tomllib
from unittest.mock import patch
import zipfile

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parents[1]
RESTRICTED = {"unke_editor.py", "preservation.py", "research_unke_backend.py"}
PRIVATE_ROOTS = {"artifacts", "data", "saves", "models", "emnlp_demo"}
WEIGHT_SUFFIXES = {".pt", ".pth", ".bin", ".ckpt", ".safetensors", ".gguf"}


def forbidden(path: PurePosixPath, *, wheel: bool = False) -> bool:
    root = path.parts[0] if path.parts else ""
    # data/ in site-packages contains the public Python dataset adapters.
    dataset_payload = root == "data" and (not wheel or path.suffix != ".py")
    return (
        path.name in RESTRICTED
        or path.name.startswith(".env")
        or path.suffix in WEIGHT_SUFFIXES | {".key", ".pem"}
        or root in PRIVATE_ROOTS - {"data"}
        or dataset_payload
        or path.parts[:3] == ("webui", "backend", "data")
    )


def check_archive(archive: Path) -> None:
    wheel = archive.suffix == ".whl"
    if wheel:
        with zipfile.ZipFile(archive) as bundle:
            names = {PurePosixPath(n) for n in bundle.namelist() if not n.endswith("/")}
    else:
        with tarfile.open(archive) as bundle:
            names = {
                PurePosixPath(*PurePosixPath(m.name).parts[1:])
                for m in bundle
                if m.isfile()
            }
    assert names, archive
    leaks = [
        p for p in sorted(names) if forbidden(p, wheel=wheel) or "tests" == p.parts[0]
    ]
    assert not leaks, (archive, leaks)
    prefix = PurePosixPath("know_surgery") if wheel else PurePosixPath(".")
    skills = {p for p in names if p.match("*/SKILL.md") and ".claude" in p.parts}
    expected_skills = {
        prefix / path.relative_to(ROOT).as_posix()
        for path in (ROOT / ".claude/skills").glob("*/SKILL.md")
    }
    assert len(expected_skills) == 19 and skills == expected_skills, (archive, skills)
    assert prefix / "configs/surgery.yaml" in names
    runtime = runpy.run_path(str(ROOT / "src/know_surgery/skill_export.py"))[
        "WORKFLOW_SCRIPTS"
    ]
    assert {prefix / "scripts" / name for name in runtime} <= names
    configs = {
        prefix / p.relative_to(ROOT).as_posix()
        for p in (ROOT / "configs").rglob("*.yaml")
    }
    assert configs <= names, sorted(configs - names)
    assert PurePosixPath("webui/backend/app.py") in names
    assert PurePosixPath("webui/frontend/dist/index.html") in names
    assert any(
        str(path).startswith("webui/frontend/dist/assets/") and path.suffix == ".js"
        for path in names
    )


def test_public_source_tree():
    tracked = (
        subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
        .decode()
        .split("\0")
    )
    assert not [name for name in tracked if name and forbidden(PurePosixPath(name))]
    assert not any((ROOT / "src/trainer/edit" / name).exists() for name in RESTRICTED)


@pytest.mark.parametrize("name", sorted(RESTRICTED))
def test_source_guard_rejects_restricted_modules(tmp_path, name):
    directory = tmp_path / "src/trainer/edit"
    directory.mkdir(parents=True)
    (directory / name).touch()
    with patch("setuptools.setup"):
        guard = runpy.run_path(str(ROOT / "setup.py"))["require_public_source"]
    with patch.dict(guard.__globals__, {"ROOT": tmp_path}):
        with pytest.raises(RuntimeError, match=name):
            guard()


def test_build_context_and_source_manifest():
    ignore = (ROOT / ".dockerignore").read_text().splitlines()
    manifest = (ROOT / "MANIFEST.in").read_text()
    assert "**" == next(rule for rule in ignore if rule and not rule.startswith("#"))
    for name in PRIVATE_ROOTS | {"tests"}:
        assert f"/{name}" in ignore and f"prune {name}" in manifest
    for name in RESTRICTED:
        assert (
            f"src/trainer/edit/{name}" in ignore
            and f"src/trainer/edit/{name}" in manifest
        )
    for name in (
        ".env",
        ".env.local",
        "local.bin",
        "model.safetensors",
        "checkpoint.pt",
        "model.pth",
        "secret.key",
    ):
        assert any(
            fnmatch("nested/" + name, pat) for pat in ignore if pat.startswith("**/")
        )
    assert "!.claude/skills/**" in ignore


def test_runtime_and_optional_dependencies_match_paper_lock():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    lock = {
        canonicalize_name(name): version
        for name, version in (
            line.split("==")
            for line in (ROOT / "requirements-know.lock").read_text().splitlines()
            if "==" in line and not line.startswith("#")
        )
    }
    extras = project["optional-dependencies"]
    assert set(extras["all"]) == set().union(
        *(extras[name] for name in ("gpu", "webui", "reft", "eval"))
    )
    assert extras["eval"] == extras["lm-eval"]
    assert all("==" not in spec for spec in project["dependencies"])
    direct_pins = [
        line
        for line in (ROOT / "requirements.txt").read_text().splitlines()
        if line and not line.startswith("#")
    ]
    for raw in [*project["dependencies"], *extras["all"], *extras["dev"], *direct_pins]:
        spec = Requirement(raw)
        assert lock[canonicalize_name(spec.name)] in spec.specifier, raw


if __name__ == "__main__":
    for name in sys.argv[1:]:
        check_archive(Path(name))
        print(f"Verified distribution contents: {name}")
