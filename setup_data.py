#!/usr/bin/env python3
"""Prepare benchmark datasets, evaluation logs, demos, or canonical custom inputs."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

DATASETS = (
    ("eval-data", "saves/eval/", "Reference retain/finetuned eval logs (TOFU, MUSE)"),
    ("tofu", "data/tofu/", "TOFU unlearning benchmark splits"),
    ("idk", "data/", "OpenUnlearning idk refusal dataset"),
    ("wmdp", "data/wmdp/", "WMDP bio & cyber unlearning corpora"),
    (
        "demo",
        "examples/data/",
        "Bundled Eiffel Tower counterfactual edit demo (offline)",
    ),
)


def _print_list() -> None:
    print(f"{'Flag':<14} {'Destination':<18} Description")
    for flag, dest, desc in DATASETS:
        print(f"--{flag:<12} {dest:<18} {desc}")
    print(
        "--normalize    <--output>         "
        "Convert custom JSON/JSONL/CSV/TXT via skill_runtime"
    )


def _download_snapshot(
    repo_id: str, local_dir: str, allow_patterns: str | None, dry_run: bool
) -> None:
    print(f"[setup_data] snapshot_download {repo_id} -> {local_dir}")
    if dry_run:
        return
    from huggingface_hub import snapshot_download

    kwargs = {"repo_id": repo_id, "repo_type": "dataset", "local_dir": local_dir}
    if allow_patterns:
        kwargs["allow_patterns"] = allow_patterns
    snapshot_download(**kwargs)


def _download_wmdp(dry_run: bool) -> None:
    url = "https://cais-wmdp.s3.us-west-1.amazonaws.com/wmdp-corpora.zip"
    dest_dir = Path("data/wmdp")
    zip_path = dest_dir / "wmdp-corpora.zip"
    print(f"[setup_data] download & extract {url} -> {dest_dir}")
    if dry_run:
        return
    dest_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["wget", url, "-O", str(zip_path)], check=True)
    subprocess.run(
        ["unzip", "-P", "wmdpcorpora", str(zip_path), "-d", str(dest_dir)], check=True
    )


def _check_demo() -> None:
    sample = ROOT / "examples/data/eiffel_tower.jsonl"
    if not sample.is_file():
        raise FileNotFoundError(f"Bundled demo input missing: {sample}")
    records = [
        json.loads(line)
        for line in sample.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    print(
        f"[setup_data] verified offline demo input: {sample.relative_to(ROOT)} ({len(records)} record)"
    )


def _normalize_custom(
    raw_path: str, operation: str, output_path: str, dry_run: bool
) -> None:
    out = Path(output_path)
    normalized_tmp = out.with_name(f"{out.stem}.normalized.jsonl")
    cmd_norm = [
        sys.executable,
        str(ROOT / "scripts/skill_runtime.py"),
        "normalize",
        "--operation",
        operation,
        "--input",
        raw_path,
        "--output",
        str(normalized_tmp),
    ]
    cmd_cases = [
        sys.executable,
        str(ROOT / "scripts/skill_runtime.py"),
        "build-cases",
        "--operation",
        operation,
        "--input",
        str(normalized_tmp),
        "--output",
        str(out),
    ]
    print(f"[setup_data] normalize ({operation}): {raw_path} -> {out}")
    if dry_run:
        return
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    subprocess.run(cmd_norm, check=True, env=env)
    subprocess.run(cmd_cases, check=True, env=env)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--list", action="store_true", help="List supported dataset presets"
    )
    parser.add_argument(
        "--eval-data",
        "--eval_logs",
        dest="eval_data",
        action="store_true",
        help="Download TOFU and MUSE retain/finetuned eval logs to saves/eval/",
    )
    parser.add_argument(
        "--tofu", action="store_true", help="Download TOFU splits to data/tofu/"
    )
    parser.add_argument(
        "--idk", action="store_true", help="Download idk dataset to data/"
    )
    parser.add_argument(
        "--wmdp", action="store_true", help="Download WMDP corpora to data/wmdp/"
    )
    parser.add_argument(
        "--demo", action="store_true", help="Verify bundled offline demo inputs"
    )
    parser.add_argument(
        "--normalize", metavar="INPUT", help="Normalize custom JSON/JSONL/CSV/TXT file"
    )
    parser.add_argument(
        "--operation",
        choices=("edit", "inject", "unlearning"),
        default="edit",
        help="Target operation when using --normalize",
    )
    parser.add_argument(
        "--output", metavar="OUTPUT", help="Output JSONL path for --normalize"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print planned actions without writing"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.normalize and not args.output:
        parser.error("--normalize requires --output")
    selected = any(
        (
            args.list,
            args.eval_data,
            args.tofu,
            args.idk,
            args.wmdp,
            args.demo,
            args.normalize,
        )
    )
    if not selected:
        parser.print_help()
        return 0
    if args.list:
        _print_list()
    if args.demo:
        _check_demo()
    if args.eval_data:
        _download_snapshot("open-unlearning/eval", "saves/eval", "*.json", args.dry_run)
    if args.idk:
        _download_snapshot("open-unlearning/idk", "data", "*.jsonl", args.dry_run)
    if args.tofu:
        _download_snapshot("locuslab/TOFU", "data/tofu", None, args.dry_run)
    if args.wmdp:
        _download_wmdp(args.dry_run)
    if args.normalize:
        _normalize_custom(args.normalize, args.operation, args.output, args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
