"""Inspect local runtime dependencies and the registered inventory."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import yaml

from ..core.operations import PUBLIC_OPERATIONS as OPERATIONS
from .hooks import checkout_root
from .io import _path, _utc, _write_json, run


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
        except Exception as exc:  # pragma: no cover - environment dependent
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
        cache_home = Path(os.getenv("XDG_CACHE_HOME", str(Path.home() / ".cache")))
        hf_home = Path(os.getenv("HF_HOME", str(cache_home / "huggingface")))
        cache_paths = [os.getenv("HF_HUB_CACHE", str(hf_home / "hub"))]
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
    root = checkout_root()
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
