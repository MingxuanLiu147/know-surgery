"""Discover and compose built-in curated recipe records."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

from ..core.operations import PUBLIC_OPERATIONS, REQUIRED_ROLES
from .bundle import _safe_project_path, _safe_yaml
from .compose import _compose_recipe
from .records import CatalogRecord
from .references import _load_static_registry, _recipes_file
from .schema import (
    SCHEMA_VERSION,
    TEXT_MODALITY,
    ExtensionManifest,
    ExtensionSchemaError,
    _require_mapping,
    _safe_relative_path,
    _strict_keys,
    _string,
    _string_tuple,
)
from .validator import _validate_refs_and_compatibility, _validate_smoke_argv


def curated_records(project_root: Path) -> list[CatalogRecord]:
    path = _recipes_file(project_root)
    if not path.is_file():
        return [
            CatalogRecord(
                "curated-recipes",
                "disabled",
                (f"missing curated recipe registry: {path}",),
                None,
                "built_in_curated",
                None,
                False,
                "edit",
            )
        ]
    try:
        payload = _safe_yaml(path.read_bytes(), str(path))
        mapping = _strict_keys(
            _require_mapping(payload, "curated recipes"),
            required={"schema_version", "recipes"},
            where="curated recipes",
        )
        if str(mapping["schema_version"]) != SCHEMA_VERSION:
            raise ExtensionSchemaError("curated recipe schema_version mismatch")
        recipes = mapping["recipes"]
        if not isinstance(recipes, list):
            raise ExtensionSchemaError("curated recipes must be a list")
    except ExtensionSchemaError as error:
        return [
            CatalogRecord(
                "curated-recipes",
                "disabled",
                (str(error),),
                None,
                "built_in_curated",
                None,
                False,
                "edit",
            )
        ]

    records: list[CatalogRecord] = []
    seen: set[str] = set()
    for index, raw in enumerate(recipes):
        try:
            recipe = _strict_keys(
                _require_mapping(raw, f"recipes[{index}]"),
                required={
                    "id",
                    "operation",
                    "modality",
                    "experiment",
                    "model",
                    "method",
                    "datasets",
                    "evaluation",
                    "model_family",
                    "knowledge_types",
                    "model_hparams",
                    "argv",
                },
                where=f"recipes[{index}]",
            )
            recipe_id = _string(recipe["id"], f"recipes[{index}].id")
            if recipe_id in seen:
                raise ExtensionSchemaError(f"duplicate curated recipe id: {recipe_id}")
            seen.add(recipe_id)
            operation = _string(recipe["operation"], f"recipes[{index}].operation")
            if operation not in PUBLIC_OPERATIONS:
                raise ExtensionSchemaError("curated recipe has invalid operation")
            if recipe["modality"] != TEXT_MODALITY:
                raise ExtensionSchemaError("curated recipe must use modality=text")
            experiment = _string(recipe["experiment"], f"recipes[{index}].experiment")
            argv = _string_tuple(recipe["argv"], f"recipes[{index}].argv")
            if _validate_smoke_argv(argv, operation, bounded=False) != experiment:
                raise ExtensionSchemaError(
                    "curated recipe experiment does not match argv"
                )
            refs = [
                _safe_relative_path(
                    recipe["model"],
                    "recipe model",
                    prefix="configs",
                    yaml_only=True,
                ),
                _safe_relative_path(
                    recipe["method"],
                    "recipe method",
                    prefix="configs",
                    yaml_only=True,
                ),
                _safe_relative_path(
                    recipe["evaluation"],
                    "recipe evaluation",
                    prefix="configs",
                    yaml_only=True,
                ),
            ]
            datasets = _require_mapping(recipe["datasets"], "recipe datasets")
            required_roles = REQUIRED_ROLES[operation]
            if not required_roles.issubset(datasets):
                raise ExtensionSchemaError(
                    f"curated recipe lacks roles: {sorted(required_roles - set(datasets))}"
                )
            refs.extend(
                _safe_relative_path(
                    value, "recipe dataset", prefix="configs", yaml_only=True
                )
                for value in datasets.values()
            )
            if recipe["model_hparams"] is not None:
                refs.append(
                    _safe_relative_path(
                        recipe["model_hparams"],
                        "recipe model_hparams",
                        prefix="configs",
                        yaml_only=True,
                    )
                )
            missing = [
                ref
                for ref in refs
                if not _safe_project_path(project_root, ref).is_file()
            ]
            experiment_ref = f"configs/experiment/{experiment}.yaml"
            if not _safe_project_path(project_root, experiment_ref).is_file():
                missing.append(experiment_ref)
            if missing:
                raise ExtensionSchemaError(
                    f"curated recipe references missing configs: {missing}"
                )
            # Compose through a synthetic manifest so the same gate is used.
            synthetic = ExtensionManifest.from_mapping(
                {
                    "schema_version": SCHEMA_VERSION,
                    "id": recipe_id,
                    "kind": "model",
                    "operation": operation,
                    "modality": TEXT_MODALITY,
                    "handler": "AutoModelForCausalLM",
                    "config_path": refs[0],
                    "supports": {
                        "model_families": [recipe["model_family"]],
                        "knowledge_types": recipe["knowledge_types"],
                        "dataset_roles": list(datasets),
                        "data_formats": [],
                        "edit_modes": ["single"] if operation == "edit" else [],
                        "architecture_specific": False,
                    },
                    "requires": {
                        "python_packages": [],
                        "files": [],
                        "checkpoints": [],
                        "statistics": [],
                    },
                    "recipe": {
                        "id": recipe_id,
                        "operation": operation,
                        "model": refs[0],
                        "method": refs[1],
                        "datasets": dict(datasets),
                        "evaluation": refs[2],
                        "model_family": recipe["model_family"],
                        "knowledge_types": recipe["knowledge_types"],
                        "model_hparams": recipe["model_hparams"],
                        "smoke": {
                            "argv": list(argv),
                            "expected_artifacts": ["run_trace.json"],
                        },
                    },
                }
            )
            registry = _load_static_registry(project_root)
            compatibility_errors, unknown_scaffold = _validate_refs_and_compatibility(
                synthetic,
                project_root=project_root,
                bundle=None,
                registry=registry,
                curated=True,
            )
            if unknown_scaffold:
                compatibility_errors.append(
                    "curated recipe cannot use an unregistered scaffold"
                )
            compose_errors = compatibility_errors + _compose_recipe(
                synthetic,
                project_root=project_root,
                bundle=None,
                bounded=False,
            )
            if compose_errors:
                raise ExtensionSchemaError("; ".join(compose_errors))
            records.append(
                CatalogRecord(
                    recipe_id,
                    "configured",
                    ("built-in curated recipe; no benchmark result is implied",),
                    synthetic,
                    "built_in_curated",
                    experiment,
                    True,
                    operation,
                )
            )
        except ExtensionSchemaError as error:
            fallback_id = (
                raw.get("id", f"curated-{index}")
                if isinstance(raw, Mapping)
                else f"curated-{index}"
            )
            fallback_operation = (
                raw.get("operation", "edit") if isinstance(raw, Mapping) else "edit"
            )
            records.append(
                CatalogRecord(
                    str(fallback_id),
                    "disabled",
                    (str(error),),
                    None,
                    "built_in_curated",
                    None,
                    False,
                    str(fallback_operation),
                )
            )
    return records
