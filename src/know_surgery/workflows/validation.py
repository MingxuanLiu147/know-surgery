"""Validate configuration and multimodal inputs."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from .cases import _records
from .io import _path, _utc, _write_json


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
