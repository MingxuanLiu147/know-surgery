"""Build role-aware cases and reproducible surgery plans."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import yaml

from ..core import DATASET_ROLES
from ..core import PUBLIC_OPERATIONS as OPERATIONS
from ..resources import resource_root
from . import _path, _utc, _write_json, read_json
from .intent import (
    KNOWN_METHODS,
    _dataset_from_intent,
    _experiments,
    _methods_from_intent,
    _model_from_intent,
    _num_cases,
    _operation_from_intent,
    dataset_recipes,
)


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

    root = resource_root()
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


def _component(root: Path, group: str, name: str) -> Path:
    directory = root / "configs" / group
    path = directory / f"{name}.yaml"
    if (
        Path(name).name != name
        or not path.resolve().is_relative_to(directory.resolve())
        or not path.is_file()
    ):
        raise ValueError(f"Unregistered {group}: {name}")
    return path


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    root = resource_root()
    operation = args.operation or _operation_from_intent(args.intent)
    if operation not in OPERATIONS:
        raise ValueError(f"Unsupported operation: {operation}")
    requested_model = args.model_id or _model_from_intent(args.intent)
    modality = getattr(args, "modality", None)
    if modality is None and any(
        word in args.intent.lower()
        for word in ("multimodal", "image-text", "多模态", "图文")
    ):
        modality = "multimodal"
    model = requested_model or (
        "Qwen2.5-VL-3B" if modality == "multimodal" else "Qwen2.5-7B-Instruct"
    )
    model_config = yaml.safe_load(_component(root, "model", model).read_text())
    model_modality = "multimodal" if model_config.get("model_family") else "text"
    modality = modality or model_modality
    if model_modality != modality:
        raise ValueError("Model does not match the selected modality.")
    dataset, knowledge_type = _dataset_from_intent(args.intent, operation)
    dataset = args.dataset_id or dataset
    methods = (
        [method.strip() for method in args.methods.split(",")]
        if args.methods
        else _methods_from_intent(args.intent, operation)
    )
    if modality == "multimodal":
        knowledge_type = "multimodal"
        dataset = (
            args.dataset_id
            or {
                "inject": "Canonical_MM_inject",
                "edit": "MMEdit_VQA",
                "unlearning": "MLLMU_Bench_unlearn",
            }[operation]
        )
        explicit_methods = (
            methods
            if args.methods
            else [
                method
                for method in (*KNOWN_METHODS, "MMNPO")
                if re.search(
                    r"(?<![a-z])" + re.escape(method.lower()) + r"(?![a-z])",
                    args.intent.lower(),
                )
            ]
        )
        if operation == "unlearning" and dataset == "MLLMU_Bench_unlearn":
            explicit_methods = list(
                dict.fromkeys(
                    "MMNPO"
                    if re.fullmatch(r"(?:mm)?npo(?:[\s_+-]*rt)?", method, re.I)
                    else method
                    for method in explicit_methods
                )
            )
        if explicit_methods:
            methods = [
                method
                if method.startswith("MM")
                else (
                    "MM_LoRA"
                    if operation == "inject" and method == "LoRA"
                    else "MM_LORA"
                    if operation == "edit" and method == "LoRA"
                    else f"MM_{method}"
                    if operation == "edit"
                    else f"MM{method}"
                )
                for method in explicit_methods
            ]
        else:
            methods = [
                {"inject": "MM_LoRA", "edit": "MM_LORA", "unlearning": "MMGradAscent"}[
                    operation
                ]
            ]
    paper_mllmu = (
        modality == "multimodal"
        and operation == "unlearning"
        and model == "Qwen2.5-VL-3B"
        and dataset == "MLLMU_Bench_unlearn"
    )
    paper_npo = paper_mllmu and methods == ["MMNPO"]
    short_run = re.search(r"\bsmoke\b|短测|冒烟", args.intent, re.I)
    default_cases = 381 if paper_npo and not short_run else 1
    num_cases = (
        args.num_cases
        if args.num_cases is not None
        else _num_cases(args.intent, default_cases)
    )
    if num_cases < 1:
        raise ValueError("num_cases must be positive")
    evaluators = {
        "unlearning": ["forget_efficacy", "retention", "privacy", "utility"],
        "inject": ["task_accuracy", "knowledge_retention"],
        "edit": ["reliability", "generalization", "locality", "portability"],
    }[operation]
    if operation == "inject" and dataset == "WikiDYK_train_inject":
        evaluators = ["acquisition", "generalization", "retention"]
    if modality == "multimodal" and operation == "inject":
        evaluators = [
            "train_tf_token_accuracy_before_after",
            "retain_tf_token_accuracy_before_after",
        ]
    warnings = []
    if requested_model is None:
        warnings.append(f"No model was explicit; selected {model}.")
    lowered_intent = args.intent.lower()
    if (
        model == "Qwen2.5-7B-Instruct"
        and re.search(r"\b7b\b", lowered_intent)
        and not any(
            family in lowered_intent
            for family in ("qwen", "llama", "deepseek", "gemma", "zephyr")
        )
    ):
        warnings.append(
            "Only the 7B size was explicit; selected Qwen2.5-7B-Instruct because registered long-text recipes target it."
        )
    rows = dataset_recipes(dataset)
    experiments = _experiments(model, dataset, methods, operation, recipes=rows)
    if paper_mllmu:
        # Our MLLMU main experiment uses NPO+RT. Pure NPO is an explicit control.
        requested_pure = re.search(r"(?:纯\s*|\bpure[\s-]+)(?:mm)?npo", lowered_intent)
        requested_rt = re.search(r"npo[\s_+-]*rt(?![a-z])", lowered_intent)
        explicit_rt = any(
            re.fullmatch(r"(?:mm)?npo[\s_+-]*rt", m.strip(), re.I)
            for m in (args.methods or "").split(",")
        )
        recipes = {
            "MMGradAscent": "mllmu_ga_qwen25vl3b",
            "MMGradDiff": "mllmu_mip_qwen25vl3b",
            "MMNPO": (
                "mllmu_npo_mip_qwen25vl3b"
                if requested_pure and not (requested_rt or explicit_rt)
                else "mllmu_npo_rt_qwen25vl3b"
            ),
            "MMMANU": "manu_mip_qwen25vl3b_mllmu",
            "MMVKD": "vkd_qwen25vl3b_mllmu",
        }
        for method in methods:
            if method in recipes:
                experiments[method] = "unlearn/multimodal/" + recipes[method]
    if args.dataset_id:
        kinds = {kind for row in rows for kind in row["knowledge_types"]}
        if len(kinds) == 1:
            knowledge_type = kinds.pop()
    for method, experiment in experiments.items():
        if experiment is None:
            warnings.append(
                f"{method} has no curated exact recipe for this model/dataset; manual compose is required."
            )
    if model == "Qwen2.5-7B-Instruct":
        warnings.append(
            "Check the local Qwen2.5-7B model path and available GPU memory before running."
        )
    if operation == "inject" and "LoReFT" in methods:
        warnings.append("LoReFT requires pyreft and the ReFT data collator.")
    if operation == "edit" and any(method.upper() == "UNKE" for method in methods):
        raise ValueError(
            "The UnKE editor is unavailable in this distribution. "
            "Use AnyEdit with MEMIT or AlphaEdit for UnKEBench records."
        )
    if operation == "edit" and "AnyEdit" in methods:
        warnings.append(
            "AnyEdit MEMIT/AlphaEdit backends require method-specific statistics when enabled."
        )
    if modality == "multimodal" and operation == "inject":
        warnings.append(
            "Multimodal injection requires local image-text cases; review target and retention probes separately."
        )
    sequence = ["plan-surgery", "inspect-repo"]
    if modality == "multimodal":
        sequence.append("add-multimodal-case")
    if re.search(
        r"\b(?:new|add|onboard|register)\b.{0,32}\bdataset\b", args.intent, flags=re.I
    ):
        sequence.append("add-dataset")
    sequence.extend(["normalize-knowledge", "build-cases", "smoke-test"])
    sequence.extend(
        {"unlearning": ["run-unlearn"], "inject": ["run-inject"], "edit": ["run-edit"]}[
            operation
        ]
    )
    if len(methods) > 1:
        sequence.extend(["aggregate-results", "compare-methods"])
    sequence.extend(["generate-report", "reproduce-run"])
    payload = {
        "schema_version": "1.0",
        "intent": args.intent,
        "operation": operation,
        "modality": modality,
        "knowledge_type": knowledge_type,
        "model_id": model,
        "dataset_id": dataset,
        "methods": methods,
        "num_cases": num_cases,
        "evaluators": evaluators,
        "experiments": experiments,
        "overrides": {},
        "steps": [
            {
                "skill": name,
                "status": "completed" if name == "plan-surgery" else "ready",
                "reason": "Workflow steps selected for the requested operation.",
            }
            for name in sequence
        ],
        "warnings": warnings,
        "requires_confirmation": True,
    }
    group = "trainer" if operation == "unlearning" else f"trainer/{operation}"
    for method in methods:
        _component(root, group, method)
    if any(method.startswith("MM") != (modality == "multimodal") for method in methods):
        raise ValueError("Method does not match the selected modality.")
    if modality == "multimodal" and operation == "unlearning":
        from mm_registry import get_mm_algorithm

        for method in methods:
            get_mm_algorithm(method)
    dataset_config = yaml.safe_load(
        _component(root, "data/datasets", dataset).read_text()
    )
    dataset_is_mm = bool(dataset_config.get("benchmark")) or any(
        isinstance(value, dict)
        and str(value.get("handler", "")).startswith(("MM", "VLKEB"))
        for value in dataset_config.values()
    )
    if dataset_is_mm != (modality == "multimodal"):
        raise ValueError("Dataset does not match the selected modality.")
    if getattr(args, "cases", None):
        _bind_plan_cases(payload, _path(args.cases), _path(args.output))
    return payload


def cmd_plan(args: argparse.Namespace) -> int:
    output = _write_json(_path(args.output), build_plan(args))
    print(output)
    return 0
