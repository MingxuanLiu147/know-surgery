#!/usr/bin/env python3
"""Register a local JSONL file as a selectable native EditingDataset."""

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import sys
import tempfile

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
REQUIRED = {"subject", "prompt", "target_new"}
OPTIONAL = {
    "id",
    "target_old",
    "source",
    "rephrase_prompts",
    "locality_inputs",
    "portability_inputs",
}
PAIRS = ("locality", "portability")
ALIASES = {
    "target_old": ("target_true", "ground_truth", "answer"),
    "rephrase_prompts": ("rephrase_prompt", "rephrase"),
    "locality_inputs": ("locality",),
    "portability_inputs": ("portability",),
    **{f"{role}_answer": (f"{role}_ground_truth",) for role in PAIRS},
}
FIELDS = (
    REQUIRED
    | OPTIONAL
    | {f"{group}_{key}" for group in PAIRS for key in ("prompt", "answer")}
)


def selector(value):
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", value):
        raise ValueError(f"Invalid configuration name: {value!r}")
    return value


def mapping(entries):
    result = {}
    for entry in entries:
        dest, sep, path = entry.partition("=")
        if not sep or dest not in FIELDS or dest in result or not all(path.split(".")):
            raise ValueError(f"Invalid or duplicate mapping: {entry!r}")
        result[dest] = path
    for group in PAIRS:
        prompt, answer = f"{group}_prompt", f"{group}_answer"
        if (prompt in result) != (answer in result) or (
            prompt in result and f"{group}_inputs" in result
        ):
            raise ValueError(f"Map both {prompt} and {answer}, or map {group}_inputs")
    return result


def strings(value):
    items = value if isinstance(value, list) else [value]
    if not items or any(not isinstance(x, str) or not x.strip() for x in items):
        raise ValueError("Expected non-empty text or a non-empty list of texts")
    return items


def probes(payload, group):
    if isinstance(payload, dict) and not ({"prompt", "question"} & payload.keys()):
        groups = payload
    else:
        groups = {group: payload}
    if not groups:
        raise ValueError(f"Empty {group} probes")
    result = {}
    for name, items in groups.items():
        result[name] = []
        for item in items if isinstance(items, list) else [items]:
            if not isinstance(item, dict):
                raise ValueError(f"{group} needs prompt and answer objects")
            questions = strings(item.get("prompt", item.get("question")))
            answer = next(
                (
                    item[key]
                    for key in (
                        "ground_truth",
                        "expected",
                        "answer",
                        "target",
                        "target_new",
                        "target_true",
                    )
                    if key in item
                ),
                None,
            )
            answers = strings(answer)
            if len(questions) > 1 and isinstance(answer, str):
                answers = answers * len(questions)
            for question, answer in zip(questions, answers, strict=True):
                result[name].append({"prompt": question, "ground_truth": answer})
        if not result[name]:
            raise ValueError(f"Empty {group} probe group {name!r}")
    return result


def convert(row, fields):
    if not isinstance(row, dict):
        raise ValueError("Expected a JSON object")
    case = {}
    for dest in sorted(FIELDS):
        path = fields.get(dest)
        if path is None:
            path = next(
                (key for key in (dest, *ALIASES.get(dest, ())) if key in row), None
            )
            if path is None and dest not in REQUIRED:
                continue
            path = path or dest
        value = row
        for key in path.split("."):
            if not isinstance(value, dict) or key not in value:
                raise ValueError(f"Missing {fields.get(dest, dest)!r} for {dest}")
            value = value[key]
        case[dest] = value
    for key in REQUIRED | {"target_old"}:
        if key in case and (not isinstance(case[key], str) or not case[key].strip()):
            raise ValueError(f"{key} needs non-empty text")
    if "rephrase_prompts" in case:
        case["rephrase_prompts"] = strings(case["rephrase_prompts"])
    for group in PAIRS:
        dest, prompt, answer = f"{group}_inputs", f"{group}_prompt", f"{group}_answer"
        if prompt in case or answer in case:
            if dest in case or not {prompt, answer} <= case.keys():
                raise ValueError(f"Conflicting or incomplete {group} fields")
            case[dest] = {"prompt": case.pop(prompt), "ground_truth": case.pop(answer)}
        if dest in case:
            case[dest] = probes(case[dest], group)
    return case


def publish(path, content):
    """Publish a complete file once. Identical repeated registration is harmless."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write(content)
        tmp.flush()
        try:
            os.link(tmp.name, path)
        except FileExistsError:
            if path.read_bytes() != content:
                raise ValueError(
                    f"Existing file has different contents: {path}"
                ) from None


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load_selection(name, fixture=None):
    from data import get_datasets
    from surgery import _compose_config

    cfg, _ = _compose_config(["operation=edit", f"data/datasets@data.edit={name}"])
    cfg.paths.root_dir = str(ROOT)
    selection = cfg.data.edit
    if len(selection) != 1:
        raise ValueError(f"Expected one edit adapter for {name}")
    adapter = next(iter(selection.values()))
    if fixture:
        from omegaconf import open_dict

        with open_dict(adapter.args):
            adapter.args.data_path = str(fixture)
    dataset = get_datasets(selection)
    if not len(dataset):
        raise ValueError(f"{name} yielded no editing cases")
    return dataset


def register(args):
    name = selector(args.name)
    old = selector(args.regression_dataset)
    if old == name:
        raise ValueError("Choose a new selection distinct from the regression dataset")
    if args.max_length < 2:
        raise ValueError("--max-length must be at least 2")
    fields = mapping(args.map)
    source = args.input.resolve(strict=True)
    raw = source.read_bytes()
    cases = []
    source_records = []
    for i, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if line.strip():
            try:
                case = convert(json.loads(line), fields)
                cases.append(case)
                source_records.append({"line": i, "id": case.get("id")})
            except ValueError as exc:
                raise ValueError(f"{source.name}, line {i}: {exc}") from exc
    if not cases:
        raise ValueError("The input contains no cases")
    out = (args.output_dir or ROOT / "artifacts" / "datasets" / name).resolve()
    cases_file = out / "cases.jsonl"
    config = ROOT / "configs" / "data" / "datasets" / f"{name}.yaml"
    fixture = args.regression_fixture.resolve(strict=True)
    if cases_file in (source, fixture):
        raise ValueError("Source or regression fixture collides with the cases output")
    data = "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases).encode()
    path = str(cases_file)
    if cases_file.is_relative_to(ROOT):
        path = "${paths.root_dir}/" + cases_file.relative_to(ROOT).as_posix()
    params = dict(
        data_path=path,
        target_old_key="target_old",
        max_length=args.max_length,
        expected_sha256=sha(data),
        expected_num_samples=len(cases),
    )
    if args.split:
        params["split"] = args.split
    config_bytes = yaml.safe_dump(
        {name: {"handler": "EditingDataset", "args": params}}, sort_keys=False
    ).encode()
    if config.exists() and config.read_bytes() != config_bytes:
        raise ValueError(f"Existing dataset configuration: {config}")
    previous = load_selection(old, fixture)
    baseline = asdict(previous.data[0])
    publish(cases_file, data)
    publish(config, config_bytes)
    actual = load_selection(name)
    previous_after = load_selection(old, fixture)
    after = asdict(previous_after.data[0])
    if (
        type(previous_after) is not type(previous)
        or len(previous_after) != len(previous)
        or after != baseline
        or source.read_bytes() != raw
    ):
        raise ValueError("Regression loader output or original source changed")
    report = {
        "dataset": name,
        "config": str(config),
        "source": str(source),
        "source_sha256": sha(raw),
        "command": shlex.join([sys.executable, *sys.argv]),
        "split": args.split,
        "mapping": fields,
        "source_records": source_records,
        "cases_file": str(cases_file),
        "cases_sha256": sha(data),
        "count": len(actual),
        "handler": type(actual).__name__,
        "loaded_example": asdict(actual.data[0]),
        "regression": {
            "dataset": old,
            "handler": type(previous).__name__,
            "fixture": str(fixture),
            "fixture_sha256": sha(fixture.read_bytes()),
            "count": len(previous),
            "before": baseline,
            "after": after,
            "matched": True,
        },
    }
    receipt = out / "registration.json"
    publish(receipt, (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode())
    print(receipt)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--name", required=True, help="New configs/data/datasets YAML stem")
    p.add_argument(
        "--map",
        action="append",
        default=[],
        metavar="DEST=SOURCE.PATH",
        help="Repeat for renamed or nested fields. Destinations: "
        + ", ".join(sorted(FIELDS)),
    )
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument(
        "--output-dir", type=Path, help="Prepared cases and registration receipt"
    )
    p.add_argument("--split", help="Declared source split if known")
    p.add_argument("--regression-dataset", default="Canonical_edit")
    p.add_argument(
        "--regression-fixture",
        type=Path,
        default=ROOT / "demos/editing/replacement/requests.jsonl",
    )
    try:
        args = p.parse_args()
        register(args)
    except (ValueError, OSError) as exc:
        p.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
