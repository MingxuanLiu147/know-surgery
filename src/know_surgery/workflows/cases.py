"""Normalize records and bind datasets to operation-specific plans."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from ..core.operations import DATASET_ROLES
from .hooks import checkout_root
from .io import _path, _utc, _write_json, read_json


def _records(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".json":
        payload = read_json(path)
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


def _first(record: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        value = record.get(key)
        if value not in (None, ""):
            return value
    return None


def cmd_normalize(args: argparse.Namespace) -> int:
    from know_surgery.data_contract import normalize_record

    operation = args.operation
    source = _path(args.input)
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    accepted, rejected = [], []
    first_row_by_id = {}
    duplicate_id_rows = {}
    for index, record in enumerate(_records(source)):
        try:
            normalized = normalize_record(
                record,
                operation,
                knowledge_type=args.knowledge_type,
                index=index,
                role=getattr(args, "role", None),
            )
            normalized["import_provenance"] = {
                "filename": source.name,
                "sha256": source_hash,
                "row": index,
            }
            record_id = normalized["id"]
            if record_id in first_row_by_id:
                if record_id not in duplicate_id_rows:
                    duplicate_id_rows[record_id] = [first_row_by_id[record_id]]
                duplicate_id_rows[record_id].append(index)
            else:
                first_row_by_id[record_id] = index
            accepted.append(normalized)
        except (ValueError, TypeError) as exc:
            rejected.append({"index": index, "error": str(exc), "record": record})
    output = _path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in accepted),
        encoding="utf-8",
    )
    _write_json(output.with_suffix(".rejected.json"), rejected)
    _write_json(
        output.with_suffix(".manifest.json"),
        {
            "operation": operation,
            "accepted": len(accepted),
            "unique_id_count": len(first_row_by_id),
            "duplicate_id_rows": duplicate_id_rows,
            "rejected": len(rejected),
            "source": source.name,
            "source_sha256": source_hash,
            "semantic_chunking": False,
        },
    )
    print(output)
    return 0 if accepted and not rejected else 2


def cmd_build_cases(args: argparse.Namespace) -> int:
    from know_surgery.data_contract import build_cases

    source = _path(args.input)
    cases, manifest = build_cases(_records(source), args.operation)
    output = _path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in cases),
        encoding="utf-8",
    )
    manifest.update(
        operation=args.operation,
        source=source.name,
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        created_at=_utc(),
    )
    if args.operation == "unlearning":
        for role in ("forget", "retain"):
            path = output.with_name(output.stem + f".{role}.jsonl")
            path.write_text(
                "".join(
                    json.dumps(item, ensure_ascii=False) + "\n"
                    for item in cases
                    if item["dataset_role"] == role
                ),
                encoding="utf-8",
            )
    _write_json(output.with_suffix(".manifest.json"), manifest)
    print(output)
    return 0


def _bind_plan_cases(plan: dict[str, Any], source: Path, plan_path: Path) -> None:
    """Bind validated custom cases to explicit generic adapters and immutable inputs."""
    from know_surgery.data_contract import build_cases

    root = checkout_root()
    cases, manifest = build_cases(_records(source), plan["operation"])
    if plan.get("modality", "text") == "multimodal":
        if plan["operation"] != "inject":
            raise ValueError(
                "Custom multimodal cases currently support injection; use a benchmark recipe for editing/unlearning."
            )
        from PIL import Image

        for index, case in enumerate(cases):
            images = case.get("images") or (
                [case["image"]] if case.get("image") else []
            )
            if not isinstance(images, list) or not images:
                raise ValueError(f"Case {index} requires image or images.")
            resolved = []
            for image_path in images:
                path = Path(image_path)
                if not path.is_absolute():
                    path = source.parent / path
                with Image.open(path) as image:
                    image.verify()
                resolved.append(str(path.resolve()))
            case["images"] = resolved
            case.pop("image", None)
    if plan["operation"] == "edit" and set(plan["methods"]) & {
        "ROME",
        "MEMIT",
        "AlphaEdit",
        "AnyEdit",
    }:
        if any(
            not isinstance(case.get("subject"), str) or not case["subject"].strip()
            for case in cases
        ):
            raise ValueError(
                "The selected rank editor requires an explicit subject for every case."
            )
    roles = DATASET_ROLES[plan["operation"]]
    inputs = {}
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    for role in roles:
        selected = [case for case in cases if case["dataset_role"] == role]
        if len(selected) < plan["num_cases"]:
            raise ValueError(
                f"Requested {plan['num_cases']} cases but {role} contains {len(selected)}."
            )
        selected = selected[: plan["num_cases"]]
        path = plan_path.with_name(plan_path.stem + f".{role}.jsonl")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "".join(json.dumps(case, ensure_ascii=False) + "\n" for case in selected)
        )
        inputs[role] = {
            "path": str(path.relative_to(root))
            if path.is_relative_to(root)
            else str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "records": len(selected),
            "source_sha256": source_hash,
        }
    kinds = {case["knowledge_type"] for case in cases}
    if len(kinds) == 1:
        plan["knowledge_type"] = kinds.pop()
    plan["inputs"] = inputs
    plan["warnings"].append(
        "Custom cases use canonical adapters; original dataset_id records the selected logical dataset. "
        f"Missing probes: {', '.join(manifest['missing_probes']) or 'none'}."
    )
