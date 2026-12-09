#!/usr/bin/env python3
"""Audit the exact zsRE dataset and saved independent editing runs."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from know_surgery.zsre_audit import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
