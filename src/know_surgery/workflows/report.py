"""Render reports and recover reproduction commands."""

from __future__ import annotations

import argparse
import json

from .io import _path, _utc, _write_json, read_json


def cmd_report(args: argparse.Namespace) -> int:
    payload = read_json(_path(args.input))
    json_output = _write_json(_path(args.json_output), payload)
    lines = [
        "# Know-Surgery Auditable Report",
        "",
        f"Generated: {_utc()}",
        "",
        "## Evidence",
        "",
        "```json",
        json.dumps(payload, ensure_ascii=False, indent=2),
        "```",
        "",
        "## Limitations",
        "",
        "- This report preserves the evidence level of its inputs.",
        "- Missing metrics are not replaced with zero.",
    ]
    md = _path(args.markdown_output)
    md.parent.mkdir(parents=True, exist_ok=True)
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(md)
    print(json_output)
    return 0


def cmd_reproduce(args: argparse.Namespace) -> int:
    run_dir = _path(args.run_dir)
    command_file = run_dir / "command.txt"
    if not command_file.exists():
        raise FileNotFoundError(command_file)
    command = command_file.read_text(encoding="utf-8").strip()
    if not command:
        raise ValueError("The run's command.txt is empty")
    payload = {
        "run_dir": str(run_dir),
        "command": command,
        "resolved_config": str(run_dir / "resolved_config.yaml")
        if (run_dir / "resolved_config.yaml").exists()
        else None,
        "environment": str(run_dir / "environment.json")
        if (run_dir / "environment.json").exists()
        else None,
        "checked_at": _utc(),
    }
    output = _write_json(_path(args.output), payload)
    print(output)
    return 0
