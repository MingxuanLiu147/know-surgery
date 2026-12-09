"""Workflow paths, JSON artifacts and bounded subprocess execution."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .hooks import checkout_root, resolve_hook


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _path(raw: str | Path) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else checkout_root() / path


def _write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return path


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _run(
    argv: list[str], *, timeout: int, env: dict[str, str] | None = None
) -> dict[str, Any]:
    started = _utc()
    try:
        proc = subprocess.run(
            argv,
            cwd=checkout_root(),
            env={**os.environ, **(env or {})},
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            check=False,
        )
    except OSError as exc:
        proc = subprocess.CompletedProcess(argv, 127, stdout="", stderr=str(exc))
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout or ""
        stderr = exc.stderr or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode(errors="replace")
        if isinstance(stderr, bytes):
            stderr = stderr.decode(errors="replace")
        proc = subprocess.CompletedProcess(
            argv, 124, stdout=stdout, stderr=f"{stderr}\nTimed out after {timeout}s."
        )
    return {
        "started_at": started,
        "finished_at": _utc(),
        "argv": argv,
        "command": shlex.join(argv),
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "status": "passed" if proc.returncode == 0 else "failed",
    }


EVIDENCE_LEVELS = {
    "planned",
    "configured",
    "local_validation",
    "verified_smoke",
    "verified_result",
}


def read_json(path: Path) -> Any:
    return resolve_hook(_read_json)(path)


def run(argv: list[str], **options) -> dict[str, Any]:
    """Forward the caller's exact timeout and environment arguments to its run hook."""
    return resolve_hook(_run)(argv, **options)
