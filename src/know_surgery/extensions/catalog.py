"""Validate and discover extensions in a project."""

from __future__ import annotations

import zipfile
from pathlib import Path

from .bundle import _installed_manifest_paths, _project_root, _read_bundle, _safe_yaml
from .compose import _compose_recipe
from .curated import curated_records
from .evidence import (
    _computed_evidence_status,
    _installed_import_errors,
    _run_installed_smoke,
)
from .records import CatalogRecord, ValidationResult
from .references import _curated_recipe_ids, _load_static_registry
from .schema import ExtensionManifest, ExtensionSchemaError, _string
from .validator import (
    _bundle_structure_errors,
    _validate_refs_and_compatibility,
    _validate_smoke_argv,
)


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
