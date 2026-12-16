"""Inspect the environment, validate additions and check a source release."""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

import yaml

from ..core import PUBLIC_OPERATIONS as OPERATIONS
from ..resources import resource_root
from . import _path, _utc, _write_json, run
from .plan import _records


def cmd_environment(args: argparse.Namespace) -> int:
    packages = {}
    for name in (
        "torch",
        "transformers",
        "accelerate",
        "hydra",
        "peft",
        "fastapi",
    ):
        try:
            module = __import__(name)
            packages[name] = getattr(module, "__version__", "installed")
        except (
            ImportError,
            OSError,
            RuntimeError,
        ) as exc:  # pragma: no cover - environment dependent
            packages[name] = f"unavailable: {exc}"
    gpu = run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,memory.used,memory.free",
            "--format=csv,noheader",
        ],
        timeout=20,
    )
    cache_paths = getattr(args, "model_cache", [])
    if not cache_paths:
        from huggingface_hub.constants import HF_HUB_CACHE

        cache_paths = [HF_HUB_CACHE]
    payload = {
        "generated_at": _utc(),
        "python": sys.version,
        "python_executable": sys.executable,
        "packages": packages,
        "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
        "gpu_query": {k: gpu[k] for k in ("status", "returncode", "stdout", "stderr")},
        "model_caches": [
            {"path": str(path), "exists": path.is_dir()}
            for path in (Path(raw).expanduser() for raw in cache_paths)
        ],
        "evidence_level": "local_validation",
    }
    output = _write_json(_path(args.output), payload)
    print(output)
    return 0


def _yaml_count(path: Path) -> int:
    return (
        sum(1 for item in path.rglob("*.yaml") if item.is_file())
        if path.exists()
        else 0
    )


def cmd_inspect(args: argparse.Namespace) -> int:
    root = resource_root()
    recipes_file = root / "configs/extensions/recipes.yaml"
    recipes = (
        yaml.safe_load(recipes_file.read_text(encoding="utf-8"))
        if recipes_file.exists()
        else {"recipes": []}
    )
    inventory = {
        "generated_at": _utc(),
        "entrypoint": "src/surgery.py",
        "operations": sorted(OPERATIONS),
        "counts": {
            "models": _yaml_count(root / "configs/model"),
            "trainers": _yaml_count(root / "configs/trainer"),
            "datasets": _yaml_count(root / "configs/data/datasets"),
            "evaluations": _yaml_count(root / "configs/eval"),
            "recipes": len(recipes.get("recipes", [])),
            "skills": len(
                [
                    p
                    for p in (root / ".claude/skills").iterdir()
                    if (p / "SKILL.md").is_file()
                ]
            ),
        },
        "recipes": [
            {
                k: item.get(k)
                for k in (
                    "id",
                    "operation",
                    "experiment",
                    "model",
                    "method",
                    "datasets",
                    "evaluation",
                    "knowledge_types",
                )
            }
            for item in recipes.get("recipes", [])
        ],
        "registry": {
            area: sorted(
                path.relative_to(root / "configs" / folder).with_suffix("").as_posix()
                for path in (root / "configs" / folder).rglob("*.yaml")
            )
            for area, folder in {
                "model_ids": "model",
                "dataset_ids": "data/datasets",
                "trainer_ids": "trainer",
            }.items()
        },
        "evidence_level": "configured",
        "limitations": ["Inventory lists configurations and registered components."],
    }
    output = _write_json(_path(args.output), inventory)
    print(output)
    return 0


def cmd_validate_config(args: argparse.Namespace) -> int:
    path = _path(args.path)
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Config must be a mapping")
    output = _write_json(
        _path(args.output),
        {
            "path": str(path),
            "kind": args.kind,
            "keys": sorted(payload),
            "status": "configured",
            "checked_at": _utc(),
        },
    )
    print(output)
    return 0


def cmd_validate_mm(args: argparse.Namespace) -> int:
    from PIL import Image

    source = _path(args.input)
    records = _records(source)
    errors = []
    if not records:
        errors.append({"error": "no records"})
    for index, item in enumerate(records):
        if not isinstance(item, dict):
            errors.append({"index": index, "error": "record must be an object"})
            continue
        images = item.get("images") or (
            [item.get("image")] if item.get("image") else []
        )
        if isinstance(images, str):
            images = [images]
        if not isinstance(images, list):
            errors.append({"index": index, "error": "images must be a path or list"})
            continue
        if not images:
            errors.append({"index": index, "error": "missing image"})
        for raw in images:
            if not isinstance(raw, str) or not raw.strip():
                errors.append(
                    {"index": index, "error": "image path must be nonempty text"}
                )
                continue
            path = Path(raw).expanduser()
            if not path.is_absolute():
                path = source.parent / path
            if not path.is_file():
                errors.append({"index": index, "error": f"image not found: {raw}"})
                continue
            try:
                with Image.open(path) as image:
                    image.verify()
            except (OSError, ValueError) as exc:
                errors.append(
                    {
                        "index": index,
                        "error": f"unreadable image: {raw} ({type(exc).__name__})",
                    }
                )
    output = _write_json(
        _path(args.output),
        {
            "records": len(records),
            "errors": errors,
            "status": "configured" if not errors else "blocked",
        },
    )
    print(output)
    return 0 if not errors else 1


def cmd_debug_ui(args: argparse.Namespace) -> int:
    import urllib.request

    try:
        with urllib.request.urlopen(
            args.url.rstrip("/") + "/api/v1/health", timeout=args.timeout
        ) as response:
            body = response.read().decode("utf-8")
            status = "passed" if response.status == 200 else "failed"
    except (OSError, ValueError) as exc:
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

    root = resource_root()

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
        ("video", "videos", "docs/video", "assets/video"),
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
        for name in ("LICENSE", "LICENSES/THIRD_PARTY_NOTICES.md")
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
    root = resource_root()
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
        "third_party_notices": (root / "LICENSES/THIRD_PARTY_NOTICES.md").is_file(),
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
