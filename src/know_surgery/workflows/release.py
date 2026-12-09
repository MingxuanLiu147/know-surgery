"""Check UI connectivity and release materials."""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from typing import Any

from .hooks import checkout_root
from .inspection import _yaml_count
from .io import _path, _utc, _write_json


def cmd_debug_ui(args: argparse.Namespace) -> int:
    import urllib.request

    try:
        with urllib.request.urlopen(
            args.url.rstrip("/") + "/api/v1/health", timeout=args.timeout
        ) as response:
            body = response.read().decode("utf-8")
            status = "passed" if response.status == 200 else "failed"
    except Exception as exc:
        body = str(exc)
        status = "failed"
    output = _write_json(
        _path(args.output),
        {"url": args.url, "status": status, "response": body, "checked_at": _utc()},
    )
    print(output)
    return 0 if status == "passed" else 1


def _release_materials(args: argparse.Namespace) -> dict[str, Any]:
    """Inventory handoff evidence locally. Keep paths portable in public reports."""
    from itertools import islice

    root = checkout_root()

    def display(path):
        if path.is_relative_to(root):
            return path.relative_to(root).as_posix()
        return f"<external>/{path.name}"

    def evidence_file(path):
        try:
            if not path.is_file():
                return False
            with path.open("rb") as stream:
                return bool(stream.read(1))
        except OSError:
            return False

    def entries(directory):
        try:
            with os.scandir(directory) as listing:
                return [directory / entry.name for entry in islice(listing, 128)]
        except OSError:
            return []

    def document(kind, directories, extensions, names):
        supplied = getattr(args, kind, None)
        if supplied:
            candidates = [_path(supplied).resolve()]
        else:
            candidates = [root / name for name in names]
            for directory in directories:
                candidates.extend(
                    p
                    for p in entries(root / directory)
                    if kind != "paper"
                    or p.stem.lower() in {"main", "paper", "manuscript", "submission"}
                )
        paths = sorted(
            {
                display(p)
                for p in candidates
                if p.suffix.lower() in extensions and evidence_file(p)
            }
        )
        return {
            "status": "present" if paths else "pending",
            "paths": paths,
            "next_check": f"Review the {kind} content and public access."
            if paths
            else f"Supply a nonempty local {kind} file with --{kind}.",
        }

    paper = document(
        "paper",
        ("paper", "papers", "manuscript", "docs/paper"),
        {".pdf", ".tex"},
        ("paper.pdf", "manuscript.pdf", "paper.tex"),
    )
    video = document(
        "video",
        ("video", "videos", "demos", "docs/video", "assets/video"),
        {".mp4", ".webm", ".mov", ".m4v"},
        ("demo.mp4", "demo.webm"),
    )
    required = (
        "command.txt",
        "resolved_config.yaml",
        "input_manifest.json",
        "environment.json",
        "run_trace.json",
    )
    supplied_run = getattr(args, "run_dir", None)
    if supplied_run:
        directories = [_path(supplied_run).resolve()]
    else:
        directories = []
        for operation in ("edit", "inject", "unlearn", "unlearning"):
            directories.extend(entries(root / "saves" / operation))
    records = []
    for directory in directories:
        present = [name for name in required if evidence_file(directory / name)]
        if not present and not supplied_run:
            continue
        records.append(
            {
                "directory": display(directory),
                "present_files": present,
                "missing_files": [name for name in required if name not in present],
            }
        )
    complete = any(not record["missing_files"] for record in records)
    reproduction = {
        "status": "present" if complete else "pending",
        "candidates": records,
        "required_files": list(required),
        "rerun": "unverified",
        "next_check": "Reproduce the recorded run."
        if complete
        else "Supply the missing run records or select --run-dir.",
    }
    licenses = [
        name
        for name in ("LICENSE", "THIRD_PARTY_NOTICES.md")
        if (root / name).is_file()
    ]
    return {
        "paper": paper,
        "video": video,
        "reproduction": reproduction,
        "license_files": licenses,
        "public_release_status": "unverified",
        "redistribution_permissions": "unverified",
        "public_download": "unverified",
        "live_demo": "unverified",
        "discovery_scope": "Explicit paths or conventional checkout locations, up to 128 entries per directory; local file presence only.",
    }


def cmd_release(args: argparse.Namespace) -> int:
    """Check a usable source checkout without requiring private validation records."""
    root = checkout_root()
    skill_root = root / ".claude/skills"
    skills = (
        sorted(
            path.name for path in skill_root.iterdir() if (path / "SKILL.md").is_file()
        )
        if skill_root.is_dir()
        else []
    )
    dependencies = {
        name: importlib.util.find_spec(name) is not None
        for name in (
            "yaml",
            "hydra",
            "torch",
            "transformers",
            "datasets",
            "accelerate",
            "peft",
        )
    }
    checks = {
        "python_311_or_newer": sys.version_info >= (3, 11),
        "runtime_dependencies": all(dependencies.values()),
        "skill_count_19": len(skills) == 19,
        "skill_wrappers": bool(skills)
        and all((skill_root / name / "scripts/run.py").is_file() for name in skills),
        "skill_runtime": (root / "scripts/skill_runtime.py").is_file(),
        "plan_schema": (
            skill_root / "_shared/references/surgery-plan.schema.json"
        ).is_file(),
        "unified_entrypoint": (root / "src/surgery.py").is_file(),
        "surgery_config": (root / "configs/surgery.yaml").is_file(),
        "model_configs": bool(_yaml_count(root / "configs/model")),
        "dataset_configs": bool(_yaml_count(root / "configs/data/datasets")),
        "trainer_configs": bool(_yaml_count(root / "configs/trainer")),
        "license": (root / "LICENSE").is_file(),
        "third_party_notices": (root / "THIRD_PARTY_NOTICES.md").is_file(),
    }
    ready = all(checks.values())
    output = _write_json(
        _path(args.output),
        {
            "checked_at": _utc(),
            "checks": checks,
            "dependencies": dependencies,
            "release_materials": _release_materials(args),
            "skills": skills,
            "optional_components": {
                "codex_skill_discovery": (root / ".agents/skills").is_dir(),
                "webui_backend": (root / "webui/backend/app.py").is_file(),
                "webui_frontend": (root / "webui/frontend/package.json").is_file(),
            },
            "status": "passed" if ready else "incomplete",
            "release_ready": ready,
            "scope": "source structure and installed dependency discovery",
            "evidence_level": "local_validation",
            "limitations": [
                "Dependency discovery does not prove import, device or model compatibility.",
                "This check does not execute models, certify licenses, or publish a package.",
                "Preview the intended job and run a bounded model check before full execution.",
            ],
        },
    )
    print(output)
    return 0 if ready else 1
