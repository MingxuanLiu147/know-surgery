"""Typed schema and validation results for text extensions."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import PurePosixPath
from typing import Any, Literal, Mapping, Sequence

SCHEMA_VERSION = "1.0"
PUBLIC_OPERATIONS = ("unlearning", "inject", "edit")
EXTENSION_KINDS = ("model", "dataset", "algorithm")
TEXT_MODALITY = "text"
VALID_STATUSES = (
    "planned",
    "configured",
    "smoke_verified",
    "benchmark_verified",
    "disabled",
)
KNOWLEDGE_TYPES = ("fact", "event", "procedural", "rule", "free_text", "concept")
DATASET_ROLES = ("train", "edit", "forget", "retain", "eval")
DATA_FORMATS = ("json", "jsonl", "csv", "huggingface")
EDIT_MODES = ("single", "batch", "sequential", "independent")

REQUIRED_ROLES: dict[str, frozenset[str]] = {
    "unlearning": frozenset(("forget", "retain")),
    "inject": frozenset(("train",)),
    "edit": frozenset(("edit",)),
}

_PACKAGE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_ID_RE = re.compile(r"^[a-z][a-z0-9]*(?:[-_][a-z0-9]+)*$")
_HANDLER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class ExtensionSchemaError(ValueError):
    """Raised when a manifest or registry violates the public schema."""


def _require_mapping(value: Any, where: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ExtensionSchemaError(f"{where} must be a mapping")
    return dict(value)


def _strict_keys(
    value: Mapping[str, Any], *, required: set[str], where: str
) -> dict[str, Any]:
    mapping = dict(value)
    unknown = set(mapping) - required
    missing = required - set(mapping)
    if unknown:
        promoted = unknown & {
            "status",
            "verified",
            "verification",
            "evidence",
            "smoke_verified",
            "benchmark_verified",
        }
        if promoted:
            raise ExtensionSchemaError(
                f"{where} cannot declare verification state: {sorted(promoted)}"
            )
        raise ExtensionSchemaError(f"unknown {where} fields: {sorted(unknown)}")
    if missing:
        raise ExtensionSchemaError(f"missing {where} fields: {sorted(missing)}")
    return mapping


def _string(value: Any, where: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise ExtensionSchemaError(f"{where} must be a string")
    result = value.strip()
    if not result and not allow_empty:
        raise ExtensionSchemaError(f"{where} cannot be empty")
    if any(character in result for character in ("\x00", "\r", "\n")):
        raise ExtensionSchemaError(f"{where} contains a forbidden control character")
    return result


def _string_tuple(
    value: Any,
    where: str,
    *,
    allowed: Sequence[str] | None = None,
    allow_empty: bool = True,
) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise ExtensionSchemaError(f"{where} must be a list")
    result = tuple(_string(item, f"{where}[]") for item in value)
    if not allow_empty and not result:
        raise ExtensionSchemaError(f"{where} cannot be empty")
    if len(result) != len(set(result)):
        raise ExtensionSchemaError(f"{where} cannot contain duplicates")
    if allowed is not None:
        unknown = set(result) - set(allowed)
        if unknown:
            raise ExtensionSchemaError(
                f"{where} contains unsupported values: {sorted(unknown)}"
            )
    return result


def _safe_relative_path(
    value: Any,
    where: str,
    *,
    prefix: str | None = None,
    yaml_only: bool = False,
) -> str:
    raw = _string(value, where)
    if "\\" in raw:
        raise ExtensionSchemaError(f"{where} must use POSIX separators")
    path = PurePosixPath(raw)
    if path.is_absolute() or not path.parts or ".." in path.parts or "." in path.parts:
        raise ExtensionSchemaError(f"{where} must be a safe repository-relative path")
    if ":" in path.parts[0]:
        raise ExtensionSchemaError(f"{where} cannot contain a drive prefix")
    normalized = path.as_posix()
    if prefix is not None and not normalized.startswith(prefix.rstrip("/") + "/"):
        raise ExtensionSchemaError(f"{where} must be below {prefix}/")
    if yaml_only and path.suffix not in {".yaml", ".yml"}:
        raise ExtensionSchemaError(f"{where} must reference a YAML file")
    return normalized


def _config_ref(value, where):
    return _safe_relative_path(value, where, prefix="configs", yaml_only=True)


@dataclass(frozen=True)
class ExtensionSupports:
    """Compatibility claims supplied by an extension author."""

    model_families: tuple[str, ...]
    knowledge_types: tuple[str, ...]
    dataset_roles: tuple[str, ...]
    data_formats: tuple[str, ...]
    edit_modes: tuple[str, ...]
    architecture_specific: bool

    @classmethod
    def from_mapping(cls, value: Any) -> "ExtensionSupports":
        mapping = _strict_keys(
            _require_mapping(value, "supports"),
            required={
                "model_families",
                "knowledge_types",
                "dataset_roles",
                "data_formats",
                "edit_modes",
                "architecture_specific",
            },
            where="supports",
        )
        architecture_specific = mapping["architecture_specific"]
        if not isinstance(architecture_specific, bool):
            raise ExtensionSchemaError("supports.architecture_specific must be boolean")
        return cls(
            model_families=_string_tuple(
                mapping["model_families"],
                "supports.model_families",
                allow_empty=False,
            ),
            knowledge_types=_string_tuple(
                mapping["knowledge_types"],
                "supports.knowledge_types",
                allowed=KNOWLEDGE_TYPES,
                allow_empty=False,
            ),
            dataset_roles=_string_tuple(
                mapping["dataset_roles"],
                "supports.dataset_roles",
                allowed=DATASET_ROLES,
                allow_empty=False,
            ),
            data_formats=_string_tuple(
                mapping["data_formats"],
                "supports.data_formats",
                allowed=DATA_FORMATS,
            ),
            edit_modes=_string_tuple(
                mapping["edit_modes"],
                "supports.edit_modes",
                allowed=EDIT_MODES,
            ),
            architecture_specific=architecture_specific,
        )


@dataclass(frozen=True)
class ExtensionRequirements:
    """Packages and local artifacts required before an extension can run."""

    python_packages: tuple[str, ...]
    files: tuple[str, ...]
    checkpoints: tuple[str, ...]
    statistics: tuple[str, ...]

    @classmethod
    def from_mapping(cls, value: Any) -> "ExtensionRequirements":
        mapping = _strict_keys(
            _require_mapping(value, "requires"),
            required={"python_packages", "files", "checkpoints", "statistics"},
            where="requires",
        )
        packages = _string_tuple(mapping["python_packages"], "requires.python_packages")
        invalid_packages = [
            package for package in packages if not _PACKAGE_RE.fullmatch(package)
        ]
        if invalid_packages:
            raise ExtensionSchemaError(
                f"requires.python_packages contains invalid names: {invalid_packages}"
            )

        def paths(key: str) -> tuple[str, ...]:
            raw_paths = _string_tuple(mapping[key], f"requires.{key}")
            return tuple(
                _safe_relative_path(path, f"requires.{key}[]") for path in raw_paths
            )

        return cls(
            python_packages=packages,
            files=paths("files"),
            checkpoints=paths("checkpoints"),
            statistics=paths("statistics"),
        )


@dataclass(frozen=True)
class SmokeRecipe:
    """A shell-free surgery invocation and its expected run artifacts."""

    argv: tuple[str, ...]
    expected_artifacts: tuple[str, ...]

    @classmethod
    def from_mapping(cls, value: Any) -> "SmokeRecipe":
        mapping = _strict_keys(
            _require_mapping(value, "recipe.smoke"),
            required={"argv", "expected_artifacts"},
            where="recipe.smoke",
        )
        argv = _string_tuple(mapping["argv"], "recipe.smoke.argv", allow_empty=False)
        expected = _string_tuple(
            mapping["expected_artifacts"],
            "recipe.smoke.expected_artifacts",
            allow_empty=False,
        )
        safe_expected = tuple(
            _safe_relative_path(item, "recipe.smoke.expected_artifacts[]")
            for item in expected
        )
        return cls(argv=argv, expected_artifacts=safe_expected)


@dataclass(frozen=True)
class ExtensionRecipe:
    """One explicit, operation-scoped component combination."""

    id: str
    operation: str
    model: str
    method: str
    datasets: dict[str, str]
    evaluation: str
    model_family: str
    knowledge_types: tuple[str, ...]
    model_hparams: str | None
    smoke: SmokeRecipe

    @classmethod
    def from_mapping(cls, value: Any) -> "ExtensionRecipe":
        mapping = _strict_keys(
            _require_mapping(value, "recipe"),
            required={
                "id",
                "operation",
                "model",
                "method",
                "datasets",
                "evaluation",
                "model_family",
                "knowledge_types",
                "model_hparams",
                "smoke",
            },
            where="recipe",
        )
        recipe_id = _string(mapping["id"], "recipe.id")
        if not _ID_RE.fullmatch(recipe_id):
            raise ExtensionSchemaError("recipe.id must be a lowercase slug")
        operation = _string(mapping["operation"], "recipe.operation")
        if operation not in PUBLIC_OPERATIONS:
            raise ExtensionSchemaError(
                "recipe.operation must be one of: unlearning, inject, edit"
            )
        raw_datasets = _require_mapping(mapping["datasets"], "recipe.datasets")
        if not raw_datasets:
            raise ExtensionSchemaError("recipe.datasets cannot be empty")
        unknown_roles = set(raw_datasets) - set(DATASET_ROLES)
        if unknown_roles:
            raise ExtensionSchemaError(
                f"recipe.datasets contains unknown roles: {sorted(unknown_roles)}"
            )
        datasets = {
            role: _config_ref(path, f"recipe.datasets.{role}")
            for role, path in raw_datasets.items()
        }
        model_hparams = mapping["model_hparams"]
        if model_hparams is not None:
            model_hparams = _config_ref(model_hparams, "recipe.model_hparams")
        return cls(
            id=recipe_id,
            operation=operation,
            model=_config_ref(mapping["model"], "recipe.model"),
            method=_config_ref(mapping["method"], "recipe.method"),
            datasets=datasets,
            evaluation=_config_ref(mapping["evaluation"], "recipe.evaluation"),
            model_family=_string(mapping["model_family"], "recipe.model_family"),
            knowledge_types=_string_tuple(
                mapping["knowledge_types"],
                "recipe.knowledge_types",
                allowed=KNOWLEDGE_TYPES,
                allow_empty=False,
            ),
            model_hparams=model_hparams,
            smoke=SmokeRecipe.from_mapping(mapping["smoke"]),
        )


@dataclass(frozen=True)
class ExtensionManifest:
    """Strict public schema for one custom text extension."""

    schema_version: str
    id: str
    kind: Literal["model", "dataset", "algorithm"]
    operation: Literal["unlearning", "inject", "edit"]
    modality: Literal["text"]
    handler: str
    config_path: str
    supports: ExtensionSupports
    requires: ExtensionRequirements
    recipe: ExtensionRecipe

    @classmethod
    def from_mapping(cls, value: Any) -> "ExtensionManifest":
        mapping = _strict_keys(
            _require_mapping(value, "manifest"),
            required={
                "schema_version",
                "id",
                "kind",
                "operation",
                "modality",
                "handler",
                "config_path",
                "supports",
                "requires",
                "recipe",
            },
            where="manifest",
        )
        schema_version = _string(mapping["schema_version"], "schema_version")
        if schema_version != SCHEMA_VERSION:
            raise ExtensionSchemaError(
                f"unsupported schema_version {schema_version!r}; expected {SCHEMA_VERSION!r}"
            )
        extension_id = _string(mapping["id"], "id")
        if not _ID_RE.fullmatch(extension_id):
            raise ExtensionSchemaError(
                "id must be a lowercase slug using letters, digits, '-' or '_'"
            )
        kind = _string(mapping["kind"], "kind")
        if kind not in EXTENSION_KINDS:
            raise ExtensionSchemaError("kind must be one of: model, dataset, algorithm")
        operation = _string(mapping["operation"], "operation")
        if operation not in PUBLIC_OPERATIONS:
            raise ExtensionSchemaError(
                "operation must be one of: unlearning, inject, edit"
            )
        modality = _string(mapping["modality"], "modality")
        if modality != TEXT_MODALITY:
            raise ExtensionSchemaError(
                "custom extension v1 supports only modality: text"
            )
        handler = _string(mapping["handler"], "handler")
        if not _HANDLER_RE.fullmatch(handler):
            raise ExtensionSchemaError("handler must be a Python class name")
        config_path = _safe_relative_path(
            mapping["config_path"], "config_path", prefix="configs", yaml_only=True
        )
        supports = ExtensionSupports.from_mapping(mapping["supports"])
        requires = ExtensionRequirements.from_mapping(mapping["requires"])
        recipe = ExtensionRecipe.from_mapping(mapping["recipe"])
        if recipe.operation != operation:
            raise ExtensionSchemaError(
                "recipe.operation must match the manifest operation"
            )
        if recipe.model_family not in supports.model_families:
            raise ExtensionSchemaError(
                "recipe.model_family must be declared in supports.model_families"
            )
        if not set(recipe.knowledge_types).issubset(supports.knowledge_types):
            raise ExtensionSchemaError(
                "recipe.knowledge_types must be a subset of supports.knowledge_types"
            )
        required_roles = REQUIRED_ROLES[operation]
        if not required_roles.issubset(recipe.datasets):
            missing = sorted(required_roles - set(recipe.datasets))
            raise ExtensionSchemaError(
                f"recipe.datasets is missing required {operation} roles: {missing}"
            )
        if not required_roles.issubset(supports.dataset_roles):
            missing = sorted(required_roles - set(supports.dataset_roles))
            raise ExtensionSchemaError(
                f"supports.dataset_roles is missing required {operation} roles: {missing}"
            )
        if set(recipe.datasets) - set(supports.dataset_roles):
            raise ExtensionSchemaError(
                "every recipe dataset role must be declared in supports.dataset_roles"
            )
        if kind == "dataset" and not supports.data_formats:
            raise ExtensionSchemaError("dataset extensions must declare a data format")
        if operation == "edit" and not supports.edit_modes:
            raise ExtensionSchemaError("edit extensions must declare an edit mode")
        return cls(
            schema_version=schema_version,
            id=extension_id,
            kind=kind,  # type: ignore[arg-type]
            operation=operation,  # type: ignore[arg-type]
            modality=modality,  # type: ignore[arg-type]
            handler=handler,
            config_path=config_path,
            supports=supports,
            requires=requires,
            recipe=recipe,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a YAML/JSON-safe representation of the manifest."""

        return asdict(self)

    @property
    def digest(self) -> str:
        payload = json.dumps(
            self.to_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class ValidationResult:
    """Computed validation state for one bundle or installed extension."""

    id: str | None
    status: str
    reasons: tuple[str, ...]
    manifest: ExtensionManifest | None
    source: str
    experiment: str | None = None
    evidence_path: str | None = None
    command: tuple[str, ...] = ()

    @property
    def valid(self) -> bool:
        return self.status != "disabled"

    @property
    def default_runnable(self) -> bool:
        return self.status in {"smoke_verified", "benchmark_verified"}

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "status": self.status,
            "reasons": list(self.reasons),
            "manifest": self.manifest.to_dict() if self.manifest else None,
            "source": self.source,
            "experiment": self.experiment,
            "evidence_path": self.evidence_path,
            "command": list(self.command),
            "valid": self.valid,
            "default_runnable": self.default_runnable,
        }


@dataclass(frozen=True)
class CatalogRecord:
    """UI-facing catalog record for a curated recipe or extension."""

    id: str
    status: str
    reasons: tuple[str, ...]
    manifest: ExtensionManifest | None
    source: str
    experiment: str | None
    default_runnable: bool
    operation: str
    modality: str = TEXT_MODALITY

    @classmethod
    def disabled(cls, record_id, reasons, source, operation="edit"):
        """Build a disabled discovery row with its original identifier and reasons."""
        return cls(
            record_id, "disabled", tuple(reasons), None, source, None, False, operation
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "status": self.status,
            "reasons": list(self.reasons),
            "manifest": self.manifest.to_dict() if self.manifest else None,
            "source": self.source,
            "experiment": self.experiment,
            "default_runnable": self.default_runnable,
            "operation": self.operation,
            "modality": self.modality,
        }
