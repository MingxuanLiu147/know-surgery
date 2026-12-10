"""Evidence-aware local and OpenAI-compatible planning providers."""

from __future__ import annotations

import os
import re
from argparse import Namespace
import uuid
from typing import Any

from know_surgery.workflows.plan import build_plan
from know_surgery.workflows.io import _write_json
from pathlib import Path
from know_surgery.providers import REMOTE, provider_info, public_text, public_value
from know_surgery.intent import requested_sample_count
from know_surgery.resources import reference_trainer_for_experiment

from .catalog import ROOT, RepositoryCatalog
from .planner_remote import (
    PlannerError,
    extract_json as _extract_json,  # noqa: F401
    remote_plan as _remote_plan,
    validate_remote_choice as _validate_remote_choice,  # noqa: F401
)
from .schemas import ComposeRequest, PlanRequest


def provider_status() -> list[dict[str, Any]]:
    return [provider_info(name) for name in ("local", *REMOTE)]


def _local_plan(request: PlanRequest) -> dict[str, Any]:
    output = (
        Path(
            os.environ.get(
                "KNOW_SURGERY_WEBUI_PLAN_DIR", ROOT / "artifacts/webui/plans"
            )
        )
        / f"{uuid.uuid4().hex}.json"
    )
    try:
        plan = build_plan(
            Namespace(
                intent=request.intent,
                operation=request.operation,
                modality=request.modality,
                model_id=request.model_id,
                dataset_id=request.dataset_id,
                methods=",".join(request.methods) if request.methods else None,
                num_cases=request.num_cases,
            )
        )
        plan = public_value(plan)
        _write_json(output, plan)
    except (ValueError, OSError, KeyError) as exc:
        raise PlannerError(public_text(str(exc))) from None
    plan["plan_id"] = output.stem
    plan["provider"] = "local"
    plan["reasoning"] = _local_reasoning(plan, request.language)
    for step in plan.get("steps", []):
        step["reason"] = _step_reason(step["skill"], request.language)
    plan["warnings"] = [
        _localize_warning(warning, request.language)
        for warning in plan.get("warnings", [])
    ]
    return plan


def _step_reason(skill: str, language: str) -> str:
    """Describe suggested workflow steps without implying tool execution."""
    descriptions = {
        "plan-surgery": (
            "根据目标生成可修改的模型、方法、数据和评估配置。",
            "Propose editable model, method, data and evaluation settings.",
        ),
        "inspect-repo": (
            "核对所选模型、方法和数据是否已注册。",
            "Check that the selected model, method and dataset are registered.",
        ),
        "normalize-knowledge": (
            "导入原始数据时统一字段；已规范化的数据可跳过。",
            "Normalize fields when importing raw data; skip for normalized data.",
        ),
        "build-cases": (
            "需要时构造任务样本与评估探针；已有可用样本可跳过。",
            "Build task cases and evaluation probes when needed; reuse ready cases.",
        ),
        "smoke-test": (
            "预览配置并核对输入；需要时检查不超过 2 条样本。",
            "Preview the configuration and inputs; optionally check up to 2 cases.",
        ),
        "run-edit": (
            "执行确认后的编辑配置，并保存输出与评估结果。",
            "Run the reviewed editing configuration and save outputs and metrics.",
        ),
        "run-inject": (
            "执行确认后的注入配置，并保存输出与评估结果。",
            "Run the reviewed injection configuration and save outputs and metrics.",
        ),
        "run-unlearn": (
            "执行确认后的遗忘配置，并检查遗忘集和保留集。",
            "Run the reviewed unlearning configuration and evaluate forget and retain sets.",
        ),
        "aggregate-results": (
            "有多次运行时汇总已保存的指标。",
            "Collect saved metrics when there are multiple runs.",
        ),
        "compare-methods": (
            "需要比较方法时，核对运行条件后比较指标。",
            "Compare methods when requested, after checking their run settings.",
        ),
        "generate-report": (
            "按需将已有运行结果整理成报告。",
            "Optionally turn existing run results into a report.",
        ),
        "reproduce-run": (
            "按需提取已保存运行的命令和配置，供再次运行。",
            "Optionally recover a saved run's command and configuration for reuse.",
        ),
        "add-multimodal-case": (
            "使用图文数据时检查图像路径与样本字段。",
            "Check image paths and case fields when using image-text data.",
        ),
        "add-dataset": (
            "使用新数据集时注册其配置和字段映射。",
            "Register the configuration and field mapping when adding a dataset.",
        ),
    }
    fallback = (
        "按任务需要使用此工作流步骤。",
        "Use this workflow step when the task requires it.",
    )
    return descriptions.get(skill, fallback)[0 if language == "zh" else 1]


def _localize_warning(warning: str, language: str = "zh") -> str:
    if language == "en":
        if warning.startswith(
            (
                "The selected Qwen2.5-7B route is configured",
                "Check the local Qwen2.5-7B model path",
            )
        ):
            return "Check the local Qwen2.5-7B model path and available GPU memory before running."
        if warning.startswith("LoReFT requires pyreft"):
            return "LoReFT requires pyreft and the ReFT data collator."
        return warning
    if warning.startswith("No model was explicit; selected "):
        model = warning.removeprefix("No model was explicit; selected ").removesuffix(
            "."
        )
        return f"未明确指定模型，已选择 {model}。"
    match = re.match(
        r"(.+) has no curated exact recipe for this model/dataset; "
        r"manual compose is required\.",
        warning,
    )
    if match:
        return f"{match.group(1)} 没有适用于该模型与数据集的精选配方，需要手工组合。"
    if warning.startswith("Only the 7B size was explicit;"):
        return (
            "请求只明确了 7B 规模；由于已注册的长文本配方以 "
            "Qwen2.5-7B-Instruct 为目标，规划器选择了该模型。"
        )
    if warning.startswith(
        (
            "The selected Qwen2.5-7B route is configured",
            "Check the local Qwen2.5-7B model path",
        )
    ):
        return "运行前请检查本地 Qwen2.5-7B 模型路径和可用 GPU 显存。"
    if warning.startswith("LoReFT requires pyreft"):
        return "LoReFT 需要 pyreft 与 ReFT 数据整理器。"
    if warning.startswith("Multimodal injection requires"):
        return "多模态注入需要本地图文样本；请分别检查目标效果和保留探针。"
    if warning.startswith("UNKE requires preservation data"):
        return "UNKE 需要保留数据，公开包未提供此方法。"
    if warning.startswith("AnyEdit MEMIT/AlphaEdit backends require"):
        return "AnyEdit 的 MEMIT/AlphaEdit 后端在启用统计校正时需要相应统计量。"
    return "规划器发现需要人工检查的兼容性问题。"


def _local_reasoning(
    plan: dict[str, Any], language: str = "en"
) -> list[dict[str, str]]:
    operation = plan["operation"]
    model_was_explicit = "No model was explicit" not in " ".join(
        plan.get("warnings", [])
    )
    size_only_selection = "Only the 7B size was explicit" in " ".join(
        plan.get("warnings", [])
    )
    if language == "zh":
        reasons = {
            "unlearning": "选择了区分遗忘集与保留集并检查模型能力的路线。",
            "inject": "选择了参数高效的知识注入路线，并同时评估知识保持。",
            "edit": "选择了局部知识编辑路线，并评估可靠性与副作用。",
        }
        if size_only_selection:
            model_reason = (
                "请求指定了 7B 规模；根据长文本配方覆盖选择 Qwen2.5-7B-Instruct。"
            )
        else:
            model_reason = (
                "采用请求中明确指定的模型。"
                if model_was_explicit
                else f"请求未明确指定模型，因此采用 {plan['model_id']}。"
            )
        method_reason = "方法仅限已注册的训练器或编辑器标识。"
        evaluation_reason = "同时评估目标效果和副作用。"
    else:
        reasons = {
            "unlearning": "Selected a forget/retain-aware route with utility checks.",
            "inject": "Selected parameter-efficient injection with retention evaluation.",
            "edit": "Selected localized editing with reliability and side-effect probes.",
        }
        if size_only_selection:
            model_reason = (
                "Uses Qwen2.5-7B-Instruct because the request specified 7B and "
                "the registered long-text recipes target that model."
            )
        else:
            model_reason = (
                "Uses the explicit model request."
                if model_was_explicit
                else f"Uses {plan['model_id']} because no model was specified."
            )
        method_reason = (
            "Methods are limited to registered trainer or editor identifiers."
        )
        evaluation_reason = "Target efficacy and side effects are evaluated together."
    if plan.get("modality") == "multimodal":
        model_reason = (
            "采用计划中列出的视觉语言模型。"
            if language == "zh"
            else "Uses the vision-language model listed in the plan."
        )
        evaluation_reason = (
            "运行后核对目标效果和保留探针；缺少探针不代表已完成评估。"
            if language == "zh"
            else "Review target and retention probes after execution; absent probes are not completed evaluation."
        )
        if operation == "inject":
            reasons[operation] = (
                "选择图文样本的 LoRA 注入路线。"
                if language == "zh"
                else "Selected image-text injection with LoRA."
            )
    return [
        {"field": "operation", "reason": reasons[operation]},
        {"field": "model", "reason": model_reason},
        {"field": "methods", "reason": method_reason},
        {"field": "evaluation", "reason": evaluation_reason},
    ]


def create_plan(
    request: PlanRequest,
    catalog: RepositoryCatalog,
) -> dict[str, Any]:
    baseline = _local_plan(request)
    plan = (
        baseline
        if request.provider == "local"
        else _remote_plan(
            request.provider,
            request,
            baseline,
            catalog,
            local_plan_fn=_local_plan,
        )
    )
    plan["language"] = request.language
    step_match = re.search(
        r"(\d+)\s*(?:(?:个|次)?\s*训练步|(?:training\s+)?steps?\b)",
        request.intent,
        flags=re.I,
    )
    max_steps = int(step_match.group(1)) if step_match else None
    if max_steps is not None and max_steps < 1:
        raise PlannerError("Training steps must be positive. / 训练步数必须大于零。")
    count = requested_sample_count(request.intent)
    explicit_samples = request.num_cases is not None or count is not None
    if request.num_cases is not None:
        plan["num_cases"] = request.num_cases
    elif count is not None:
        if not 1 <= count <= 100_000:
            raise PlannerError("Sample count must be between 1 and 100000.")
        plan["num_cases"] = count
    # A step-only request keeps the selected dataset's range. The shared planner's
    # default num_cases=1 is not evidence that the user requested one training row.
    limit_samples = plan["operation"] == "edit" or max_steps is None or explicit_samples
    plan["configuration_limits"] = {
        "max_samples": plan["num_cases"] if limit_samples else None,
        "max_steps": max_steps if plan["operation"] != "edit" else None,
    }
    configurations = {}
    configuration_errors = {}
    for method in plan["methods"]:
        try:
            configuration = configuration_from_plan(
                plan, method, limit_samples=limit_samples, max_steps=max_steps
            )
            catalog.validate_request(configuration)
            configurations[method] = configuration.model_dump()
        except (PlannerError, ValueError, TypeError) as exc:
            configuration_errors[method] = str(exc)
    plan["configurations"] = configurations
    plan["configuration"] = configurations.get(plan["methods"][0])
    plan["configuration_errors"] = configuration_errors
    return plan


def configuration_from_plan(
    plan: dict[str, Any],
    method: str,
    *,
    limit_samples: bool = True,
    max_steps: int | None = None,
) -> ComposeRequest:
    """Translate explicit plan choices without replacing their model or sample budget."""
    if method not in plan["methods"]:
        raise PlannerError("Method is outside the generated plan.")
    operation = plan["operation"]
    modality = plan.get("modality", "text")
    experiment = plan.get("experiments", {}).get(method)
    overrides = dict(plan.get("overrides", {}))
    task_name = (
        overrides.pop("task_name", None) or f"webui_{operation}_{uuid.uuid4().hex[:12]}"
    )
    seed = overrides.pop("trainer.args.seed", overrides.pop("seed", 42))
    datasets = {}
    for key in list(overrides):
        if key.startswith("data/datasets@data."):
            datasets[key.rsplit(".", 1)[-1]] = overrides.pop(key)
    if not (modality == "multimodal" and operation == "unlearning"):
        role = {"edit": "edit", "inject": "train", "unlearning": "forget"}[operation]
        datasets[role] = plan["dataset_id"]
    if operation == "unlearning" and not experiment:
        if modality == "multimodal" or "retain" not in datasets:
            raise PlannerError(
                "Select an experiment with explicit forget and retain data. / 请选择包含遗忘集与保留集的实验配置。"
            )
    if plan.get("inputs"):
        # Do not discard a role-bound input contract in favor of a dataset ID.
        raise PlannerError(
            "Apply the registered upload configuration for bound inputs. / 绑定输入请使用上传注册后返回的配置。"
        )
    limit_key = (
        "max_edits"
        if operation == "edit"
        else "data.max_samples"
        if modality == "multimodal"
        else "++max_train_samples"
    )
    if limit_samples:
        overrides[limit_key] = int(plan["num_cases"])
    if max_steps is not None and operation != "edit":
        overrides["++trainer.args.max_steps"] = max_steps
    trainer = ("" if operation == "unlearning" else f"{operation}/") + method
    trainer = reference_trainer_for_experiment(experiment, trainer)
    evaluation = (
        None
        if experiment or modality == "multimodal" and operation == "inject"
        else "mm_edit"
        if modality == "multimodal"
        else operation
    )
    return ComposeRequest(
        operation=operation,
        modality=modality,
        experiment=experiment,
        model=plan["model_id"],
        trainer=trainer,
        datasets=datasets,
        evaluation=evaluation,
        task_name=str(task_name),
        seed=int(seed),
        smoke=False,
        overrides=overrides,
    )
