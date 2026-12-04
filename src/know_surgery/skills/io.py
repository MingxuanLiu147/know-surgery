"""I/O and validated config paths used across planning and execution skills."""

from __future__ import annotations

import csv
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return path


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _records(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".json":
        payload = _read_json(path)
        return payload if isinstance(payload, list) else [payload]
    if suffix == ".jsonl":
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    if suffix == ".csv":
        with path.open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))
    if suffix == ".txt":
        chunks = [
            chunk.strip()
            for chunk in re.split(r"\n\s*\n", path.read_text(encoding="utf-8"))
            if chunk.strip()
        ]
        return [{"text": chunk} for chunk in chunks]
    raise ValueError("Supported input formats: .json, .jsonl, .csv, .txt")


def config_path(root: Path, kind: str, component: str) -> Path:
    configs = root / "configs"
    path = configs / kind / f"{component}.yaml"
    if not path.is_file() or not path.resolve().is_relative_to(configs.resolve()):
        raise ValueError(f"Unregistered {kind}: {component}")
    return path


def recipe_rows(root: Path):
    path = root / "configs" / "extensions" / "recipes.yaml"
    return yaml.safe_load(path.read_text()).get("recipes", []) if path.is_file() else []


def input_path(raw: str | Path, root: Path) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else root / path
