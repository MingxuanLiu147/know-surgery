"""Check loader inputs and bounded metadata against caller-supplied trust roots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml


def contained(path: Path, roots: list[Path]) -> bool:
    """Check resolved targets, including symlinks, against explicit roots."""
    try:
        resolved = path.resolve(strict=True)
        return any(resolved.is_relative_to(root.resolve()) for root in roots)
    except (OSError, RuntimeError):
        return False


def read_small(path: Path, roots: list[Path]) -> Any:
    try:
        if (
            not contained(path, roots)
            or not path.is_file()
            or path.stat().st_size > 8_000_000
        ):
            return {}
        text = path.read_text(encoding="utf-8")
        return (
            yaml.safe_load(text)
            if path.suffix in {".yaml", ".yml"}
            else json.loads(text)
        )
    except (OSError, ValueError, yaml.YAMLError):
        return {}


def weights_present(path: Path, roots: list[Path], adapter: bool = False) -> bool:
    def valid(file):
        try:
            return contained(file, roots) and file.is_file() and file.stat().st_size > 0
        except OSError:
            return False

    names = (
        ("adapter_model.safetensors", "adapter_model.bin")
        if adapter
        else ("model.safetensors", "pytorch_model.bin")
    )
    if any(valid(path / name) for name in names):
        return True
    if adapter:
        return False
    for name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        index = read_small(path / name, roots)
        mapping = index.get("weight_map", {}) if isinstance(index, dict) else {}
        if (
            isinstance(mapping, dict)
            and mapping
            and all(
                isinstance(file, str) and Path(file).name == file and valid(path / file)
                for file in mapping.values()
            )
        ):
            return True
    return False


def loading_files_safe(path: Path, roots: list[Path]) -> bool:
    """Validate every loader input, including optional tokenizer and weight files.

    HF snapshots may link into their cache's blobs directory. Other symlink
    escapes are rejected even if a second, valid weight file also exists.
    """
    if not contained(path, roots):
        return False
    try:
        for file in path.iterdir():
            if file.suffix in {
                ".json",
                ".yaml",
                ".yml",
                ".bin",
                ".pt",
                ".safetensors",
                ".model",
                ".txt",
                ".jinja",
            }:
                if not contained(file, roots) or not file.is_file():
                    return False
                if file.name.endswith(".index.json"):
                    index = read_small(file, roots)
                    mapping = (
                        index.get("weight_map", {}) if isinstance(index, dict) else {}
                    )
                    if not isinstance(mapping, dict) or any(
                        not isinstance(name, str) or Path(name).name != name
                        for name in mapping.values()
                    ):
                        return False
        return True
    except OSError:
        return False
