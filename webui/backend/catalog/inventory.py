"""Discover available repository configurations."""

from __future__ import annotations

import re
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

from know_surgery.core.operations import OPERATION_DIR

EVALUATION_SUPPORT = {
    "edit": ("text", ("edit",)),
    "edit_benchmark": ("text", ("edit",)),
    "inject": ("text", ("inject",)),
    "tofu": ("text", ("unlearning",)),
    "muse": ("text", ("unlearning",)),
    "lm_eval": ("text", ("unlearning", "inject", "edit")),
    "clear": ("multimodal", ("unlearning",)),
    "mllmu": ("multimodal", ("unlearning",)),
    "mm_edit": ("multimodal", ("edit",)),
    "mm_edit_main": ("multimodal", ("edit",)),
    "mm_edit_portability_only": ("multimodal", ("edit",)),
}


class CatalogError(ValueError):
    """Raised when a UI request references an unsupported repository ID."""


def _yaml(path: Path) -> dict[str, Any]:
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _component_name(reference: str | None, group: str) -> str | None:
    if not reference:
        return None
    path = PurePosixPath(reference)
    prefix = PurePosixPath("configs") / group
    try:
        relative = path.relative_to(prefix)
    except ValueError:
        return None
    return str(relative.with_suffix(""))


def _declared_unlearning_role(name: str) -> str | None:
    """Recognize explicit forget/retain names without classifying generic data."""
    roles = set(re.findall(r"(?:^|[_-])(forget|retain)(?=$|[_-]|\d)", name.lower()))
    return next(iter(roles)) if len(roles) == 1 else None


ROOT = Path(__file__).resolve().parents[3]


class CatalogInventory:
    """Discover models, methods, datasets, evaluations and curated recipes."""

    def __init__(self, root: Path = ROOT):
        self.root = Path(root)
        self.configs = self.root / "configs"

    def _scan(self, group: str, *, recursive: bool = True) -> list[str]:
        base = self.configs / group
        if not base.exists():
            return []
        iterator = base.rglob("*.yaml") if recursive else base.glob("*.yaml")
        return sorted(
            path.relative_to(base).with_suffix("").as_posix() for path in iterator
        )

    def models(self) -> list[dict[str, Any]]:
        rows = []
        for name in self._scan("model", recursive=False):
            config = _yaml(self.configs / "model" / f"{name}.yaml")
            modality = (
                "text"
                if config.get("model_args") and config.get("tokenizer_args")
                else "multimodal"
            )
            model_args = (
                config.get("model_args")
                if isinstance(config.get("model_args"), dict)
                else {}
            )
            source = model_args.get("pretrained_model_name_or_path")
            rows.append(
                {
                    "id": name,
                    "modality": modality,
                    "source": source,
                    "local": bool(source and str(source).startswith(("/", "."))),
                    "status": "configured",
                }
            )
        return rows

    def trainers(self) -> dict[str, list[dict[str, str]]]:
        from src.mm_registry import MM_UNLEARNING_ALGORITHMS

        rows: dict[str, list[dict[str, str]]] = {key: [] for key in OPERATION_DIR}
        for operation, group in (
            ("unlearning", "trainer"),
            ("inject", "trainer/inject"),
            ("edit", "trainer/edit"),
        ):
            for name in self._scan(group, recursive=False):
                if name in {"finetune", "base_inject", "base_editor"}:
                    continue
                config = _yaml(self.configs / group / f"{name}.yaml")
                handler = str(config.get("handler", name))
                multimodal = name.startswith("MM")
                if operation == "unlearning" and multimodal:
                    registration = MM_UNLEARNING_ALGORITHMS.get(handler)
                    if not registration or not registration.runnable:
                        continue
                rows[operation].append(
                    {
                        "id": name
                        if operation == "unlearning"
                        else f"{operation}/{name}",
                        "status": "configured",
                        "modality": "multimodal" if multimodal else "text",
                    }
                )
        return rows

    def datasets(self) -> list[dict[str, Any]]:
        rows = []
        for name in self._scan("data/datasets", recursive=False):
            config = _yaml(self.configs / "data" / "datasets" / f"{name}.yaml")
            handlers = [
                value.get("handler")
                for value in config.values()
                if isinstance(value, dict) and value.get("handler")
            ]
            lowered = name.lower()
            operations = []
            if "forget" in lowered or "retain" in lowered or "unlearn" in lowered:
                operations.append("unlearning")
            if "inject" in lowered or "train" in lowered or "alpaca" in lowered:
                operations.append("inject")
            if "edit" in lowered or any(
                "Editing" in str(item) or str(item).startswith(("MMEdit", "MMKE"))
                for item in handlers
            ):
                operations.append("edit")
            rows.append(
                {
                    "id": name,
                    "unlearning_role": _declared_unlearning_role(name),
                    "handlers": handlers,
                    "modality": "multimodal"
                    if (
                        config.get("benchmark")
                        or name.startswith("Canonical_MM_")
                        or any(
                            str(item).startswith(("MM", "VLKEB")) for item in handlers
                        )
                    )
                    else "text",
                    "operations": operations or ["unlearning", "inject", "edit"],
                    "status": "configured",
                }
            )
        return rows

    def evaluation_support(self) -> list[dict[str, Any]]:
        """Expose built-in evaluator scopes while leaving extension IDs available."""
        return [
            {"id": name, "modality": modality, "operations": list(operations)}
            for name in self._scan("eval", recursive=False)
            if name in EVALUATION_SUPPORT
            for modality, operations in [EVALUATION_SUPPORT[name]]
        ]

    def experiments(self) -> list[dict[str, str]]:
        rows = []
        base = self.configs / "experiment"
        paths = sorted(base.rglob("*.yaml")) if base.exists() else []
        for path in paths:
            relative = path.relative_to(base).with_suffix("").as_posix()
            operation = relative.split("/", 1)[0]
            public = "unlearning" if operation == "unlearn" else operation
            if public in OPERATION_DIR:
                config = _yaml(path)
                model = next(
                    (
                        value
                        for item in config.get("defaults", [])
                        if isinstance(item, dict)
                        for key, value in item.items()
                        if key in {"model", "/model", "override /model"}
                    ),
                    None,
                )
                model_cfg = (
                    _yaml(self.configs / "model" / f"{model}.yaml") if model else {}
                )
                modality = config.get("modality") or (
                    "multimodal"
                    if "multimodal" in path.parts or model_cfg.get("model_family")
                    else "text"
                )
                rows.append(
                    {
                        "id": relative,
                        "operation": public,
                        "modality": modality,
                        "status": "configured",
                    }
                )
        return rows

    def recipes(self) -> list[dict[str, Any]]:
        payload = _yaml(self.configs / "extensions" / "recipes.yaml")
        rows = []
        for raw in payload.get("recipes", []):
            if not isinstance(raw, dict):
                continue
            experiment = raw.get("experiment")
            references = [
                raw.get("model"),
                raw.get("method"),
                raw.get("evaluation"),
                *(raw.get("datasets") or {}).values(),
            ]
            files_exist = all(
                isinstance(item, str) and (self.root / item).is_file()
                for item in references
                if item is not None
            )
            experiment_exists = bool(
                experiment
                and (self.configs / "experiment" / f"{experiment}.yaml").is_file()
            )
            rows.append(
                {
                    "id": raw.get("id"),
                    "operation": raw.get("operation"),
                    "modality": raw.get("modality", "text"),
                    "experiment": experiment,
                    "model": _component_name(raw.get("model"), "model"),
                    "trainer": _component_name(raw.get("method"), "trainer"),
                    "datasets": {
                        role: _component_name(value, "data/datasets")
                        for role, value in (raw.get("datasets") or {}).items()
                    },
                    "evaluation": _component_name(raw.get("evaluation"), "eval"),
                    "model_family": raw.get("model_family"),
                    "knowledge_types": raw.get("knowledge_types") or [],
                    "status": (
                        "configured" if files_exist and experiment_exists else "planned"
                    ),
                    "default_runnable": bool(files_exist and experiment_exists),
                }
            )
        return rows

    def snapshot(self) -> dict[str, Any]:
        return {
            "schema_version": "1.0",
            "operations": [
                {
                    "id": "unlearning",
                    "label": {"en": "Unlearning", "zh": "知识遗忘"},
                    "accent": "coral",
                    "metrics": [
                        "forget efficacy",
                        "retention",
                        "utility",
                        "privacy",
                    ],
                },
                {
                    "id": "inject",
                    "label": {"en": "Injection", "zh": "知识注入"},
                    "accent": "teal",
                    "metrics": ["target efficacy", "retention", "runtime"],
                },
                {
                    "id": "edit",
                    "label": {"en": "Editing", "zh": "知识编辑"},
                    "accent": "gold",
                    "metrics": [
                        "reliability",
                        "generalization",
                        "locality",
                        "portability",
                    ],
                },
            ],
            "models": self.models(),
            "trainers": self.trainers(),
            "datasets": self.datasets(),
            "evaluations": self._scan("eval", recursive=False),
            "evaluation_support": self.evaluation_support(),
            "experiments": self.experiments(),
            "recipes": self.recipes(),
        }

    def recipe(self, recipe_id: str) -> dict[str, Any]:
        for recipe in self.recipes():
            if recipe["id"] == recipe_id:
                return recipe
        raise CatalogError(f"Unknown recipe id: {recipe_id}")
