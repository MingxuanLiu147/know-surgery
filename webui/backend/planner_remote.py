"""Remote OpenAI-compatible planner request execution and validation helpers."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Callable

from know_surgery.providers import ProviderError, chat_message, public_value

from .catalog import RepositoryCatalog
from .schemas import PlanRequest


class PlannerError(RuntimeError):
    """Raised when a planner cannot return a registry-valid SurgeryPlan."""


def extract_json(content: str) -> dict[str, Any]:
    content = content.strip()
    fence = chr(96) * 3
    if content.startswith(fence):
        content = re.sub(r"^.{3}(?:json)?\s*", "", content)
        content = re.sub(r"\s*.{3}$", "", content)
    try:
        value = json.loads(content)
    except json.JSONDecodeError as exc:
        raise PlannerError(f"Provider returned invalid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise PlannerError("Provider response must be a JSON object.")
    return value


def validate_remote_choice(
    choice: dict[str, Any],
    baseline: dict[str, Any],
    catalog: RepositoryCatalog,
    language: str = "en",
    *,
    local_plan_fn: Callable[[PlanRequest], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if local_plan_fn is None:
        from .planner import _local_plan as local_plan_fn

    for name in ("operation", "modality", "model_id", "dataset_id"):
        if name in choice and not isinstance(choice[name], str):
            raise PlannerError("Provider returned an invalid registry selection.")
    if "num_cases" in choice and type(choice["num_cases"]) is not int:
        raise PlannerError("Provider returned an invalid sample count.")
    reasons = choice.get("reasoning", [])
    warnings = choice.get("warnings", [])
    if not isinstance(reasons, list) or any(
        not isinstance(item, dict)
        or not all(isinstance(item.get(key), str) for key in ("field", "reason"))
        for item in reasons
    ):
        raise PlannerError("Provider returned invalid plan reasoning.")
    if not isinstance(warnings, list) or not all(
        isinstance(item, str) for item in warnings
    ):
        raise PlannerError("Provider returned invalid plan warnings.")
    snapshot = catalog.snapshot()
    modality = choice.get("modality", baseline.get("modality", "text"))
    if modality not in {"text", "multimodal"}:
        raise PlannerError("Provider selected an unsupported modality.")
    models = {item["id"] for item in snapshot["models"] if item["modality"] == modality}
    datasets = {
        item["id"] for item in snapshot["datasets"] if item["modality"] == modality
    }
    methods_by_operation = {
        operation: {
            Path(item["id"]).name for item in rows if item["modality"] == modality
        }
        for operation, rows in snapshot["trainers"].items()
    }
    operation = choice.get("operation", baseline["operation"])
    if operation not in methods_by_operation:
        raise PlannerError("Provider selected an unsupported operation.")
    model = choice.get("model_id", baseline["model_id"])
    dataset = choice.get("dataset_id", baseline["dataset_id"])
    methods = choice.get("methods", baseline["methods"])
    if model not in models:
        raise PlannerError(f"Provider selected an unregistered model: {model}")
    if dataset not in datasets:
        raise PlannerError(f"Provider selected an unregistered dataset: {dataset}")
    if (
        not isinstance(methods, list)
        or not methods
        or any(str(method) not in methods_by_operation[operation] for method in methods)
    ):
        raise PlannerError("Provider selected one or more unregistered methods.")
    baseline.update(
        {
            "operation": operation,
            "modality": modality,
            "model_id": model,
            "dataset_id": dataset,
            "methods": [str(item) for item in methods],
            "num_cases": max(
                1,
                min(
                    100_000,
                    int(choice.get("num_cases", baseline["num_cases"])),
                ),
            ),
            "reasoning": choice.get("reasoning") or baseline["reasoning"],
            "warnings": [
                *baseline.get("warnings", []),
                *[
                    str(item)
                    for item in choice.get("warnings", [])
                    if str(item).strip()
                ],
            ],
        }
    )
    # Rebuild every derived field after a provider changes the typed choices.
    rebuilt = local_plan_fn(
        PlanRequest(
            intent=baseline["intent"],
            language=language,
            operation=operation,
            modality=modality,
            model_id=model,
            dataset_id=dataset,
            methods=baseline["methods"],
            num_cases=baseline["num_cases"],
        )
    )
    for key in ("experiments", "evaluators", "steps", "knowledge_type"):
        baseline[key] = rebuilt[key]
    baseline["reasoning"] = choice.get("reasoning") or rebuilt["reasoning"]
    baseline["warnings"] = list(
        dict.fromkeys(
            [*rebuilt["warnings"], *[str(item) for item in choice.get("warnings", [])]]
        )
    )
    return baseline


def remote_plan(
    provider: str,
    request: PlanRequest,
    baseline: dict[str, Any],
    catalog: RepositoryCatalog,
    *,
    local_plan_fn: Callable[[PlanRequest], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    snapshot = catalog.snapshot()
    compact_catalog = {
        "operations": [item["id"] for item in snapshot["operations"]],
        "models": [
            item["id"]
            for item in snapshot["models"]
            if item["modality"] == baseline.get("modality", "text")
        ],
        "datasets": [
            item["id"]
            for item in snapshot["datasets"]
            if item["modality"] == baseline.get("modality", "text")
        ],
        "methods": {
            key: [
                Path(item["id"]).name
                for item in value
                if item["modality"] == baseline.get("modality", "text")
            ]
            for key, value in snapshot["trainers"].items()
        },
    }
    system = (
        "You are the Know-Surgery planner. Return JSON only. Select only IDs "
        "listed in the supplied registry. Keep public operation names exactly "
        "unlearning, inject, or edit. Include target efficacy and side-effect "
        "evaluation. Return operation, modality, model_id, dataset_id, methods, num_cases, "
        "reasoning (array of field/reason objects), and warnings. "
        "Use operation, model, dataset, methods, evaluation and num_cases as reasoning "
        "field keys; keep registry IDs and field keys unchanged. "
        "Describe sample counts and training steps concretely. Do not use labels such as "
        "smoke test, 冒烟测试, 冒烟, 极小试运行 or 不代表正式评测. "
        "The baseline steps are suggested workflow definitions, not a mandatory sequence "
        "or a record of completed tool calls. Raw-data preparation is needed only for "
        "unprepared inputs; reporting and reproduction are optional."
    )
    system += (
        " Write all explanatory reasons and warnings in Simplified Chinese."
        if request.language == "zh"
        else " Write all explanatory reasons and warnings in English."
    )
    body = {
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "intent": request.intent,
                        "registry": compact_catalog,
                        "deterministic_baseline": baseline,
                    },
                    ensure_ascii=False,
                ),
            },
        ],
    }
    try:
        message = chat_message(provider, body, timeout=45)
    except ProviderError as exc:
        raise PlannerError(str(exc)) from None
    content = message.get("content")
    if not isinstance(content, str):
        raise PlannerError("Provider returned an unexpected response.")
    choice = extract_json(content)
    if set(choice) - {
        "operation",
        "modality",
        "model_id",
        "dataset_id",
        "methods",
        "num_cases",
        "reasoning",
        "warnings",
    }:
        raise PlannerError("Provider returned unsupported plan fields.")
    choice = public_value(choice)
    for field in (
        "operation",
        "modality",
        "model_id",
        "dataset_id",
        "methods",
        "num_cases",
    ):
        explicit = getattr(request, field)
        if explicit is not None and field in choice and choice[field] != explicit:
            raise PlannerError(f"Provider changed the explicit user selection: {field}")
    plan = validate_remote_choice(
        choice,
        baseline,
        catalog,
        language=request.language,
        local_plan_fn=local_plan_fn,
    )
    plan["provider"] = provider
    return plan
