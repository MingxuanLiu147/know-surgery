"""Check the Git snapshots used by the staged and CI size gates."""

import json
from pathlib import Path
import subprocess
import sys

import pytest

GATE = Path(__file__).resolve().parents[1] / "scripts/check_file_sizes.py"
LIMIT = 20_480


def git(repo, *args):
    return subprocess.check_output(["git", *args], cwd=repo).strip()


@pytest.fixture
def repo(tmp_path):
    git(tmp_path, "init", "-q")
    git(tmp_path, "config", "user.name", "Size test")
    git(tmp_path, "config", "user.email", "size@example.invalid")
    git(tmp_path, "config", "commit.gpgsign", "false")
    return tmp_path


def file(repo, path, size):
    dest = repo / path
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(b"x" * size)


def caps(repo, entries):
    path = repo / "scripts/size-baseline.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entries))


def commit(repo):
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "snapshot")
    return git(repo, "rev-parse", "HEAD").decode()


def gate(repo, *args, ok=True):
    result = subprocess.run(
        [sys.executable, str(GATE), *args],
        cwd=repo,
        capture_output=True,
        text=True,
    )
    assert result.returncode == (0 if ok else 1), result.stderr
    return result.stderr


def test_staged_snapshot_handles_newlines_and_partial_staging(repo):
    name = "new file\nwith spaces.py"
    file(repo, name, LIMIT + 1)
    git(repo, "add", "--", name)
    file(repo, name, LIMIT)
    assert repr(name) in gate(repo, ok=False)
    git(repo, "add", "--", name)
    file(repo, name, LIMIT + 1)
    gate(repo)
    gate(repo, "--all", ok=False)


def test_index_and_merge_base_reject_raised_caps(repo):
    path = "src/train.py"
    file(repo, path, LIMIT + 25)
    caps(repo, {path: LIMIT + 25})
    base = commit(repo)
    file(repo, path, LIMIT + 26)
    caps(repo, {path: LIMIT + 26})
    git(repo, "add", "-A")
    gate(repo, ok=False)
    gate(repo, "--all", ok=False)
    commit(repo)
    file(repo, path, LIMIT)
    gate(repo, "--base", base, ok=False)


@pytest.mark.parametrize("initial", [0, LIMIT])
def test_bootstrap_cannot_grant_new_or_small_files_exceptions(repo, initial):
    path = "src/extra.py"
    file(repo, "seed.txt", 1)
    if initial:
        file(repo, path, initial)
    base = commit(repo)
    file(repo, path, LIMIT + 1)
    caps(repo, {path: LIMIT + 1})
    git(repo, "add", "-A")
    gate(repo, ok=False)
    commit(repo)
    gate(repo, "--base", base, ok=False)


def test_shrink_then_split_removes_baseline_and_prevents_regrowth(repo):
    path = "existing.py"
    file(repo, path, LIMIT + 2)
    base = commit(repo)
    file(repo, path, LIMIT + 1)
    caps(repo, {path: LIMIT + 1})
    git(repo, "add", "-A")
    gate(repo)
    commit(repo)
    gate(repo, "--base", base)
    file(repo, path, LIMIT)
    file(repo, "split.py", 1)
    git(repo, "add", "-A")
    assert "remove the entry" in gate(repo, ok=False)
    caps(repo, {})
    git(repo, "add", "-A")
    gate(repo)
    commit(repo)
    file(repo, path, LIMIT + 1)
    gate(repo, "--all", ok=False)


def test_ci_uses_common_ancestor(repo):
    file(repo, "seed", 1)
    commit(repo)
    git(repo, "branch", "target")
    file(repo, "changed.py", LIMIT + 1)
    commit(repo)
    git(repo, "checkout", "-q", "target")
    file(repo, "changed.py", LIMIT + 10)
    commit(repo)
    git(repo, "checkout", "-q", "-")
    caps(repo, {"changed.py": LIMIT + 1})
    commit(repo)
    gate(repo, "--base", "target", ok=False)


def test_precise_exemptions_and_lookalikes(repo):
    for path in (
        "webui/frontend/package-lock.json",
        "requirements-gpu.lock",
        "graphic.png",
        "docs/image.svg",
        "paper.pdf",
        "body.woff2",
        "webui/frontend/public/fonts/LICENSE.txt",
        "configs/data.yaml",
        "examples/counterfact_anyedit/results/example.json",
        "docs/codex-tasks/task.md",
        "webui/frontend/src/data/benchmark-results.json",
    ):
        file(repo, path, LIMIT + 1)
    git(repo, "add", "-A")
    gate(repo)
    for path in (
        "notes.lock",
        "docs/new.md",
        "src/data/benchmark-results.json",
        "examples/large.json",
    ):
        file(repo, path, LIMIT + 1)
    git(repo, "add", "-A")
    errors = gate(repo, ok=False)
    assert all(
        path in errors
        for path in (
            "notes.lock",
            "docs/new.md",
            "src/data/benchmark-results.json",
            "examples/large.json",
        )
    )
