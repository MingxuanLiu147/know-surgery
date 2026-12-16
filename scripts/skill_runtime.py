#!/usr/bin/env python3
"""Deterministic thin runtime shared by the repository Agent Skills."""
# ruff: noqa: E402 -- Allow direct execution from an unpacked checkout.

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from know_surgery.workflows.cli import main


if __name__ == "__main__":
    raise SystemExit(main())
