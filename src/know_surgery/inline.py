"""Prepare a reproducible local input for a single text update."""

import errno
import hashlib
import json
import os
from pathlib import Path
import tempfile

from know_surgery.data_contract import build_cases


def stage_case(operation: str, fields: dict) -> Path:
    """Publish a normalized case and manifest once so a later review sees the same file."""
    raw = {
        key: value
        for key, value in {
            "id": "inline-1",
            "prompt": fields["prompt"],
            "target_new": fields["target"],
            "subject": fields["subject"],
            "target_old": fields["old_target"],
            "rephrase": fields["rephrase"],
        }.items()
        if value is not None
    }
    if (fields["locality_prompt"] is None) != (fields["locality_target"] is None):
        raise ValueError(
            "--locality-prompt and --locality-target must be supplied together."
        )
    if fields["locality_prompt"] is not None:
        raw["locality"] = [
            {
                "prompt": fields["locality_prompt"],
                "ground_truth": fields["locality_target"],
            }
        ]
    cases, summary = build_cases([raw], operation)
    content = (
        json.dumps(cases, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    ).encode()
    digest = hashlib.sha256(content).hexdigest()
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    root = (cache / "know-surgery" / "inputs").resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    destination = root / digest
    source = destination / "cases.json"
    manifest = {
        "operation": operation,
        "source": "inline",
        "data_path": str(source),
        "sha256": digest,
        **summary,
    }
    metadata = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode()
    files = {
        "cases.json": content,
        "input_manifest.json": metadata,
        "provenance.json": metadata,
    }
    if not destination.is_dir():
        with tempfile.TemporaryDirectory(dir=root) as temporary:
            staging = Path(temporary) / "input"
            staging.mkdir(mode=0o700)
            for name, data in files.items():
                (staging / name).write_bytes(data)
            try:
                staging.rename(destination)
            except OSError as exc:
                if exc.errno not in {errno.EEXIST, errno.ENOTEMPTY}:
                    raise
    if any((destination / name).read_bytes() != data for name, data in files.items()):
        raise ValueError(f"The staged inline input has changed. Inspect {destination}.")
    return source
