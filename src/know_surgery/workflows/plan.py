"""Build editable, evidence-aware surgery plans."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

import yaml

from ..core.operations import PUBLIC_OPERATIONS as OPERATIONS
from .cases import _bind_plan_cases
from .hooks import checkout_root
from .intent import (
    KNOWN_METHODS,
    _dataset_from_intent,
    _experiments,
    _methods_from_intent,
    _model_from_intent,
    _num_cases,
    _operation_from_intent,
)
from .io import _path, _write_json


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    root = checkout_root()
    operation = args.operation or _operation_from_intent(args.intent)
    if operation not in OPERATIONS:
        raise ValueError(f"Unsupported operation: {operation}")
    requested_model = args.model_id or _model_from_intent(args.intent)
    model = requested_model or "Qwen2.5-7B-Instruct"
    modality = getattr(args, "modality", None)
    if modality is None:
        model_config = yaml.safe_load(
            (root / "configs/model" / f"{model}.yaml").read_text()
        )
        modality = (
            "multimodal"
            if model_config.get("model_family")
            or any(
                word in args.intent.lower()
                for word in ("multimodal", "image-text", "多模态", "图文")
            )
            else "text"
        )
    if modality == "multimodal" and requested_model is None:
        model = "Qwen2.5-VL-3B"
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
    experiments = _experiments(model, dataset, methods, operation)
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
            "MMManu": "manu_mip_qwen25vl3b_mllmu",
            "MMVKD": "vkd_qwen25vl3b_mllmu",
        }
        for method in methods:
            if method in recipes:
                experiments[method] = "unlearn/multimodal/" + recipes[method]
    if args.dataset_id:
        registry = root / "configs/extensions/recipes.yaml"
        rows = (
            yaml.safe_load(registry.read_text()).get("recipes", [])
            if registry.is_file()
            else []
        )
        kinds = {
            kind
            for row in rows
            if any(
                Path(value).stem == dataset
                for value in row.get("datasets", {}).values()
            )
            for kind in row.get("knowledge_types", [])
        }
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
        if not (root / "src/trainer/edit/unke_editor.py").is_file():
            raise ValueError(
                "The UnKE editor is unavailable in this distribution. "
                "Use AnyEdit with MEMIT or AlphaEdit for UnKEBench records."
            )
        warnings.append("UNKE requires preservation data.")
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
    for kind, ids in (
        ("model", [model]),
        ("data/datasets", [dataset]),
        (
            "trainer",
            [
                (
                    "edit/"
                    if operation == "edit"
                    else "inject/"
                    if operation == "inject"
                    else ""
                )
                + m
                for m in methods
            ],
        ),
    ):
        for component in ids:
            config = root / "configs" / kind / (component + ".yaml")
            if not config.is_file() or not config.resolve().is_relative_to(
                (root / "configs").resolve()
            ):
                raise ValueError(f"Unregistered {kind}: {component}")
    model_config = yaml.safe_load(
        (root / "configs/model" / f"{model}.yaml").read_text()
    )
    model_modality = (
        "text"
        if model_config.get("model_args") and model_config.get("tokenizer_args")
        else "multimodal"
    )
    if model_modality != modality:
        raise ValueError("Model does not match the selected modality.")
    if any(method.startswith("MM") != (modality == "multimodal") for method in methods):
        raise ValueError("Method does not match the selected modality.")
    if modality == "multimodal" and operation == "unlearning":
        from mm_registry import get_mm_algorithm

        for method in methods:
            get_mm_algorithm(method)
    dataset_config = yaml.safe_load(
        (root / "configs/data/datasets" / f"{dataset}.yaml").read_text()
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
