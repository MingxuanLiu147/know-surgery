"""Infer typed operations, models, methods and recipe selections."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterable

import yaml

from .hooks import checkout_root

KNOWN_METHODS = (
    "GradAscent",
    "GradDiff",
    "NPO",
    "SimNPO",
    "RMU",
    "PDU",
    "LoRA",
    "DoRA",
    "AdaLoRA",
    "LoReFT",
    "FT",
    "ROME",
    "MEMIT",
    "MEND",
    "GRACE",
    "WISE",
    "IKE",
    "SERAC",
    "AlphaEdit",
    "UNKE",
    "AnyEdit",
)

LONG_TEXT_MARKERS = (
    "long text",
    "long-form",
    "long form",
    "unstructured",
    "free text",
    "长文本",
    "非结构化",
    "自由文本",
)


def _operation_from_intent(text: str) -> str:
    lowered = text.lower()
    if any(
        token in lowered
        for token in (
            "rome",
            "memit",
            "counterfact",
            "replace",
            "update",
            "edit",
            "修改",
            "替换",
            "编辑",
        )
    ):
        return "edit"
    if any(
        token in lowered
        for token in (
            "unlearn",
            "forget",
            "remove knowledge",
            "delete knowledge",
            "遗忘",
            "删除知识",
        )
    ):
        return "unlearning"
    if any(
        token in lowered
        for token in (
            "inject",
            "fine-tune",
            "finetune",
            "add knowledge",
            "注入",
            "新增知识",
        )
    ):
        return "inject"
    raise ValueError(
        "Cannot determine operation; specify --operation unlearning|inject|edit"
    )


def _model_from_intent(text: str) -> str | None:
    lowered = text.lower().replace("_", "-")
    # Honor explicit registered Llama IDs before size/family fallbacks.
    for path in sorted(
        (checkout_root() / "configs/model").glob("Llama*.yaml"),
        key=lambda path: (-len(path.stem), path.stem),
    ):
        if re.search(
            r"(?<![a-z0-9])" + re.escape(path.stem.lower()) + r"(?![a-z0-9])",
            lowered,
        ):
            return path.stem
    for model in (
        "Qwen2.5-VL-3B",
        "Qwen2VL-2B",
        "Qwen2VL-7B",
        "Qwen3-VL-4B",
        "LLaVA-1.5-7B",
    ):
        if re.sub(r"[^a-z0-9]", "", model.lower()) in re.sub(r"[^a-z0-9]", "", lowered):
            return model
    if "deepseek" in lowered and "7b" in lowered:
        return "DeepSeek-R1-Distill-Qwen-7B"
    if re.search(r"(?:qwen(?:2\.5)?|qwen25).{0,12}7b", lowered):
        return "Qwen2.5-7B-Instruct"
    if re.search(r"llama[ -]?2.{0,12}7b", lowered):
        return "Llama-2-7b-chat-hf" if "chat" in lowered else "Llama-2-7b-hf"
    if "gemma" in lowered and "7b" in lowered:
        return "gemma-7b-it"
    if "zephyr" in lowered and "7b" in lowered:
        return "zephyr-7b-beta"
    if "qwen2.5-1.5b" in lowered or "qwen25-1.5b" in lowered:
        if re.search(r"qwen(?:2\.5|25)-1\.5b\s+base\b", lowered):
            return "Qwen2.5-1.5B"
        return "Qwen2.5-1.5B-Instruct"
    if "qwen2.5-3b" in lowered or "qwen25-3b" in lowered:
        return "Qwen2.5-3B-Instruct"
    if "llama-3.2-1b" in lowered:
        return "Llama-3.2-1B-Instruct"
    if "gpt2" in lowered or "gpt-2" in lowered:
        return "gpt2"
    if re.search(r"\b7b\b", lowered):
        return "Qwen2.5-7B-Instruct"
    if "wikidyk" in lowered:
        return "Qwen2.5-1.5B"
    return None


def _is_long_text(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in LONG_TEXT_MARKERS)


def _dataset_from_intent(text: str, operation: str) -> tuple[str, str]:
    lowered = text.lower()
    workbench_datasets = {
        "unlearning": ("TOFU_workbench_forget", "fact"),
        "inject": ("RuleTaker_workbench_inject", "rule"),
        "edit": ("CounterFact_workbench_edit", "fact"),
    }
    dataset_id, knowledge_type = workbench_datasets[operation]
    if dataset_id.lower() in lowered:
        return dataset_id, knowledge_type
    if operation == "edit" and "zsre" in lowered:
        return (
            ("LEME_zsre_edit", "free_text")
            if "leme" in lowered
            else ("ZSRE_edit", "fact")
        )
    if operation == "edit" and "akew" in lowered:
        return "AKEW_counterfact_unstructured_edit", "free_text"
    if operation == "edit" and "leme" in lowered:
        return "LEME_counterfact_edit", "free_text"
    if "counterfact" in lowered:
        return "CounterFact_edit", "fact"
    if operation == "edit" and (
        "unke" in lowered or "anyedit" in lowered or _is_long_text(text)
    ):
        return "UnKE_edit", "free_text"
    if operation == "inject" and "wikidyk" in lowered:
        return "WikiDYK_train_inject", "fact"
    if "tofu" in lowered:
        return "TOFU_workbench_forget", "fact"
    if "ruletaker" in lowered or "rule" in lowered or "规则" in lowered:
        return "RuleTaker_train_inject", "rule"
    if "wikihow" in lowered or "procedure" in lowered or "过程" in lowered:
        return "WikiHow_train_inject", "procedural"
    defaults = {
        "unlearning": ("TOFU_workbench_forget", "fact"),
        "inject": ("Alpaca_inject", "free_text"),
        "edit": ("CounterFact_edit", "fact"),
    }
    return defaults[operation]


def _methods_from_intent(text: str, operation: str) -> list[str]:
    # The dataset ID and benchmark name can appear beside an explicit editor.
    lowered = re.sub(r"\bunke(?:_edit|bench|\s+dataset)\b", "", text.lower())
    found = sorted(
        (
            method
            for method in KNOWN_METHODS
            if re.search(
                r"(?<![a-z])" + re.escape(method.lower()) + r"(?![a-z])", lowered
            )
        ),
        key=lambda method: lowered.index(method.lower()),
    )
    if found:
        return found
    if operation == "inject" and any(
        marker in lowered
        for marker in (
            "representation fine-tuning",
            "representation finetuning",
            "representation tuning",
            "representational fine-tuning",
            "表示微调",
            "表征微调",
        )
    ):
        return ["LoReFT"]
    if _is_long_text(text):
        if operation == "inject":
            return ["LoReFT"]
        if operation == "edit":
            return [
                method
                for method in ("UNKE", "AnyEdit")
                if (
                    checkout_root() / "configs/trainer/edit" / f"{method}.yaml"
                ).is_file()
            ]
    return {"unlearning": ["NPO"], "inject": ["LoRA"], "edit": ["FT"]}[operation]


def _num_cases(text: str, default: int = 1) -> int:
    from know_surgery.intent import requested_sample_count

    count = requested_sample_count(text)
    if count is not None:
        return max(1, count)
    qa_count = re.search(r"(?<![\d,])(\d+)\s*qas?\b", text, re.I)
    if qa_count:
        return max(1, int(qa_count.group(1)))
    match = re.search(
        r"\b(?:edit|inject|unlearn|forget|update|replace)\s+(\d+)\b",
        text,
        flags=re.I,
    )
    return max(1, int(match.group(1))) if match else default


def _experiments(
    model: str, dataset: str, methods: Iterable[str], operation: str | None = None
) -> dict[str, str | None]:
    result: dict[str, str | None] = {}
    for method in methods:
        experiment = None
        if dataset == "CounterFact_edit" and model == "Qwen2.5-1.5B-Instruct":
            if method == "ROME":
                experiment = "edit/counterfact/qwen25_1_5b_rome_100"
            elif method == "MEMIT":
                experiment = "edit/counterfact/qwen25_1_5b_memit_100"
            elif method == "FT":
                experiment = "edit/model_coverage/qwen25_1_5b_ft_counterfact"
        elif dataset == "CounterFact_edit" and model == "gpt2":
            candidates = {
                "FT": "edit/counterfact/gpt2_ft_workbench",
                "ROME": "edit/counterfact/gpt2_rome_real",
                "MEMIT": "edit/counterfact/gpt2_memit_real",
                "IKE": "edit/model_coverage/gpt2_ike_counterfact",
                "SERAC": "edit/model_coverage/gpt2_serac_counterfact",
            }
            experiment = candidates.get(method)
        elif dataset == "Alpaca_inject" and model == "Qwen2.5-7B-Instruct":
            candidates = {
                "LoRA": "inject/alpaca/default",
                "DoRA": "inject/alpaca/dora",
                "AdaLoRA": "inject/alpaca/adalora",
                "LoReFT": "inject/alpaca/qwen25_7b_loreft",
            }
            experiment = candidates.get(method)
        elif dataset == "UnKE_edit" and model == "Qwen2.5-7B-Instruct":
            candidates = {
                "AnyEdit": "edit/unke/anyedit",
                "ROME": "edit/unke/rome",
                "MEMIT": "edit/unke/memit",
                "AlphaEdit": "edit/unke/alphaedit",
            }
            experiment = candidates.get(method)
        elif (
            dataset == "AKEW_counterfact_unstructured_edit"
            and model == "Qwen2.5-7B-Instruct"
            and method == "AnyEdit"
        ):
            experiment = "edit/akew/anyedit"
        elif (
            dataset == "LEME_counterfact_edit"
            and model == "Qwen2.5-7B-Instruct"
            and method == "MEMIT"
        ):
            experiment = "edit/leme/memit"
        if experiment is None:
            registry = checkout_root() / "configs/extensions/recipes.yaml"
            rows = (
                yaml.safe_load(registry.read_text()).get("recipes", [])
                if registry.is_file()
                else []
            )
            for row in rows:
                if (operation is None or row.get("operation") == operation) and (
                    Path(row.get("model", "")).stem == model
                    and Path(row.get("method", "")).stem
                    in {
                        method,
                        f"{method}_Official",
                        f"{method}Official",
                        f"{method}_official",
                    }
                    and any(
                        Path(value).stem == dataset
                        for value in row.get("datasets", {}).values()
                    )
                ):
                    experiment = row["experiment"]
                    break
        result[method] = experiment
    return result


def _task_name(plan: dict[str, Any], method: str, *, prefix: str = "skill") -> str:
    explicit = plan.get("overrides", {}).get("task_name")
    if explicit:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", str(explicit)):
            raise ValueError("Invalid task_name in plan overrides.")
        return f"{explicit}_{method.lower()}"
    raw = f"{prefix}_{plan['operation']}_{method}_{plan['num_cases']}".lower()
    return re.sub(r"[^a-z0-9_-]+", "_", raw).strip("_")
