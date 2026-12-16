"""Public extension registry and curated recipe catalog."""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Mapping

from ..core import PUBLIC_OPERATIONS, REQUIRED_ROLES
from .bundle import (
    CatalogRecord,
    ValidationResult,
    _curated_recipe_ids,
    _installed_manifest_paths,
    _load_static_registry,
    _project_root,
    _read_bundle,
    _recipes_file,
    _safe_project_path,
    _safe_yaml,
)
from .evidence import (
    _computed_evidence_status,
    _installed_import_errors,
    _run_installed_smoke,
)
from .schema import (
    DATASET_ROLES,
    KNOWLEDGE_TYPES,
    SCHEMA_VERSION,
    TEXT_MODALITY,
    VALID_STATUSES,
    ExtensionManifest,
    ExtensionRequirements,
    ExtensionSchemaError,
    ExtensionSupports,
    _require_mapping,
    _safe_relative_path,
    _strict_keys,
    _string,
    _string_tuple,
)
from .validator import (
    _bundle_structure_errors,
    _compose_recipe,
    _validate_refs_and_compatibility,
    _validate_smoke_argv,
)


def curated_records(project_root: Path) -> list[CatalogRecord]:
    path = _recipes_file(project_root)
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
    except (OSError, ExtensionSchemaError) as error:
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
            if isinstance(recipe["model_hparams"], str):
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


class ExtensionRegistry:
    """Registry facade used by the CLI and WebUI refresh path."""

    def __init__(self, project_root: str | Path | None = None):
        self.project_root = _project_root(project_root)

    def validate_bundle(self, path: str | Path) -> ValidationResult:
        manifest: ExtensionManifest | None = None
        try:
            bundle = _read_bundle(path)
            if not bundle.has_file("extension.yaml"):
                raise ExtensionSchemaError("bundle is missing extension.yaml")
            manifest = ExtensionManifest.from_mapping(
                _safe_yaml(bundle.read("extension.yaml"), "extension.yaml")
            )
            registry = _load_static_registry(self.project_root)
            installed, installed_errors = _installed_manifest_paths(
                self.project_root, registry
            )
            errors = list(installed_errors)
            reserved_ids = {item.id for _, item in installed} | _curated_recipe_ids(
                self.project_root
            )
            if manifest.id in reserved_ids:
                errors.append(f"duplicate extension id: {manifest.id}")
            errors.extend(_bundle_structure_errors(bundle, manifest))
            compatibility_errors, unknown_scaffold = _validate_refs_and_compatibility(
                manifest,
                project_root=self.project_root,
                bundle=bundle,
                registry=registry,
            )
            errors.extend(compatibility_errors)
            experiment = _validate_smoke_argv(
                manifest.recipe.smoke.argv, manifest.operation
            )
            if not errors:
                errors.extend(
                    _compose_recipe(
                        manifest, project_root=self.project_root, bundle=bundle
                    )
                )
            if errors:
                return ValidationResult(
                    manifest.id,
                    "disabled",
                    tuple(dict.fromkeys(errors)),
                    manifest,
                    "bundle",
                    experiment=experiment,
                )
            if unknown_scaffold:
                return ValidationResult(
                    manifest.id,
                    "planned",
                    ("algorithm scaffold is not installed or statically registered",),
                    manifest,
                    "bundle",
                    experiment=experiment,
                )
            return ValidationResult(
                manifest.id,
                "configured",
                ("schema, static handler compatibility and Hydra compose passed",),
                manifest,
                "bundle",
                experiment=experiment,
            )
        except (
            ExtensionSchemaError,
            OSError,
            RuntimeError,
            RecursionError,
            zipfile.BadZipFile,
            zipfile.LargeZipFile,
        ) as error:
            return ValidationResult(
                manifest.id if manifest else None,
                "disabled",
                (str(error),),
                manifest,
                "bundle",
            )

    def validate_installed(
        self, extension_id: str, *, smoke: bool = False
    ) -> ValidationResult:
        try:
            requested_id = _string(extension_id, "extension id")
            registry = _load_static_registry(self.project_root)
            installed, errors = _installed_manifest_paths(self.project_root, registry)
            matches = [
                (path, item) for path, item in installed if item.id == requested_id
            ]
            if errors:
                return ValidationResult(
                    requested_id,
                    "disabled",
                    tuple(errors),
                    matches[0][1] if matches else None,
                    "installed",
                )
            if not matches:
                return ValidationResult(
                    requested_id,
                    "disabled",
                    (f"extension is not statically installed: {requested_id}",),
                    None,
                    "installed",
                )
            manifest = matches[0][1]
            if manifest.id in _curated_recipe_ids(self.project_root):
                return ValidationResult(
                    manifest.id,
                    "disabled",
                    (
                        f"duplicate extension id reserved by a curated recipe: {manifest.id}",
                    ),
                    manifest,
                    "installed",
                )
            experiment = _validate_smoke_argv(
                manifest.recipe.smoke.argv, manifest.operation
            )
            compatibility_errors, unknown = _validate_refs_and_compatibility(
                manifest,
                project_root=self.project_root,
                bundle=None,
                registry=registry,
            )
            if unknown:
                compatibility_errors.append(
                    "installed extensions cannot use an unregistered handler"
                )
            compatibility_errors.extend(
                _compose_recipe(manifest, project_root=self.project_root, bundle=None)
            )
            if not compatibility_errors:
                compatibility_errors.extend(
                    _installed_import_errors(
                        manifest,
                        project_root=self.project_root,
                        registry=registry,
                    )
                )
            if compatibility_errors:
                return ValidationResult(
                    manifest.id,
                    "disabled",
                    tuple(dict.fromkeys(compatibility_errors)),
                    manifest,
                    "installed",
                    experiment=experiment,
                )
            command: tuple[str, ...] = ()
            evidence_path: str | None = None
            smoke_reasons: list[str] = []
            if smoke:
                succeeded, command, path, smoke_reasons = _run_installed_smoke(
                    manifest, self.project_root
                )
                evidence_path = str(path)
                if succeeded:
                    return ValidationResult(
                        manifest.id,
                        "smoke_verified",
                        ("real installed smoke completed and evidence was recorded",),
                        manifest,
                        "installed",
                        experiment=experiment,
                        evidence_path=evidence_path,
                        command=command,
                    )
            status, existing_evidence, evidence_reasons = _computed_evidence_status(
                manifest, self.project_root
            )
            if evidence_path is None:
                evidence_path = existing_evidence
            reasons = smoke_reasons + evidence_reasons
            if not reasons:
                reasons.append(
                    "static checks passed; run --smoke to create verification evidence"
                )
            return ValidationResult(
                manifest.id,
                status,
                tuple(reasons),
                manifest,
                "installed",
                experiment=experiment,
                evidence_path=evidence_path,
                command=command,
            )
        except (ExtensionSchemaError, OSError) as error:
            return ValidationResult(
                extension_id,
                "disabled",
                (str(error),),
                None,
                "installed",
            )

    def _curated_records(self) -> list[CatalogRecord]:
        return curated_records(self.project_root)

    def discover(self) -> tuple[CatalogRecord, ...]:
        records = self._curated_records()
        try:
            registry = _load_static_registry(self.project_root)
            installed, errors = _installed_manifest_paths(self.project_root, registry)
        except ExtensionSchemaError as error:
            records.append(
                CatalogRecord(
                    "extension-registry",
                    "disabled",
                    (str(error),),
                    None,
                    "installed",
                    None,
                    False,
                    "edit",
                )
            )
            return tuple(records)
        if errors:
            records.append(
                CatalogRecord(
                    "extension-registry",
                    "disabled",
                    tuple(errors),
                    None,
                    "installed",
                    None,
                    False,
                    "edit",
                )
            )
            return tuple(records)
        for _, manifest in installed:
            result = self.validate_installed(manifest.id)
            records.append(
                CatalogRecord(
                    manifest.id,
                    result.status,
                    result.reasons,
                    manifest,
                    "installed",
                    result.experiment,
                    result.default_runnable,
                    manifest.operation,
                )
            )
        return tuple(records)


def validate_bundle(
    path: str | Path, project_root: str | Path | None = None
) -> ValidationResult:
    """Validate an uninstalled ZIP/directory without importing its Python."""

    return ExtensionRegistry(project_root).validate_bundle(path)


def validate_installed(
    extension_id: str,
    project_root: str | Path | None = None,
    smoke: bool = False,
) -> ValidationResult:
    """Validate a statically installed extension and optionally run its smoke."""

    return ExtensionRegistry(project_root).validate_installed(extension_id, smoke=smoke)


def discover_extensions(
    project_root: str | Path | None = None,
) -> tuple[CatalogRecord, ...]:
    """Return curated recipes plus statically installed extension records."""

    return ExtensionRegistry(project_root).discover()


__all__ = [
    "CatalogRecord",
    "DATASET_ROLES",
    "ExtensionManifest",
    "ExtensionRegistry",
    "ExtensionRequirements",
    "ExtensionSchemaError",
    "ExtensionSupports",
    "KNOWLEDGE_TYPES",
    "PUBLIC_OPERATIONS",
    "SCHEMA_VERSION",
    "VALID_STATUSES",
    "ValidationResult",
    "discover_extensions",
    "validate_bundle",
    "validate_installed",
]
