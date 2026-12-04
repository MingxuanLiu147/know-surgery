"""Convert curated YAML recipes to the same manifest and compose checks as extensions."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

from .schema import (
    CatalogRecord,
    ExtensionManifest,
    ExtensionSchemaError,
    PUBLIC_OPERATIONS,
    REQUIRED_ROLES,
    SCHEMA_VERSION,
    TEXT_MODALITY,
    _config_ref,
    _require_mapping,
    _strict_keys,
    _string,
    _string_tuple,
)
from .bundles import _safe_project_path, _safe_yaml
from .validation import (
    _compose_recipe,
    _load_static_registry,
    _recipes_file,
    _validate_refs_and_compatibility,
    _validate_smoke_argv,
)


def _curated_config_refs(recipe, operation, experiment, project_root):
    refs = [
        _config_ref(recipe[name], f"recipe {name}")
        for name in ("model", "method", "evaluation")
    ]
    datasets = _require_mapping(recipe["datasets"], "recipe datasets")
    missing_roles = REQUIRED_ROLES[operation] - set(datasets)
    if missing_roles:
        raise ExtensionSchemaError(
            f"curated recipe lacks roles: {sorted(missing_roles)}"
        )
    refs.extend(_config_ref(value, "recipe dataset") for value in datasets.values())
    if recipe["model_hparams"] is not None:
        refs.append(_config_ref(recipe["model_hparams"], "recipe model_hparams"))
    refs.append(f"configs/experiment/{experiment}.yaml")
    missing = [
        ref for ref in refs if not _safe_project_path(project_root, ref).is_file()
    ]
    if missing:
        raise ExtensionSchemaError(
            f"curated recipe references missing configs: {missing}"
        )
    return datasets, refs


def _curated_manifest(recipe, recipe_id, operation, datasets, refs, argv):
    return ExtensionManifest.from_mapping(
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


def _curated_record(raw, index, seen, project_root):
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
        raise ExtensionSchemaError("curated recipe experiment does not match argv")
    datasets, refs = _curated_config_refs(recipe, operation, experiment, project_root)
    synthetic = _curated_manifest(recipe, recipe_id, operation, datasets, refs, argv)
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
    return CatalogRecord(
        recipe_id,
        "configured",
        ("built-in curated recipe; no benchmark result is implied",),
        synthetic,
        "built_in_curated",
        experiment,
        True,
        operation,
    )


def curated_records(project_root: Path) -> list[CatalogRecord]:
    path = _recipes_file(project_root)
    try:
        if not path.is_file():
            raise ExtensionSchemaError(f"missing curated recipe registry: {path}")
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
            CatalogRecord.disabled("curated-recipes", [str(error)], "built_in_curated")
        ]

    records = []
    seen = set()
    for index, raw in enumerate(recipes):
        try:
            records.append(_curated_record(raw, index, seen, project_root))
        except ExtensionSchemaError as error:
            item = raw if isinstance(raw, Mapping) else {}
            records.append(
                CatalogRecord.disabled(
                    str(item.get("id", f"curated-{index}")),
                    [str(error)],
                    "built_in_curated",
                    str(item.get("operation", "edit")),
                )
            )
    return records
