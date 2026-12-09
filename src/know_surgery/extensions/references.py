"""Look up handlers and curated recipes in static configuration."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from .bundle import _safe_yaml
from .schema import (
    EXTENSION_KINDS,
    SCHEMA_VERSION,
    ExtensionSchemaError,
    _require_mapping,
    _strict_keys,
)


def _handler_names(config: Any) -> set[str]:
    """Collect handler values without interpreting or instantiating YAML."""

    found: set[str] = set()
    if isinstance(config, Mapping):
        for key, value in config.items():
            if key == "handler" and isinstance(value, str):
                found.add(value)
            elif isinstance(value, (Mapping, list)):
                found.update(_handler_names(value))
    elif isinstance(config, list):
        for value in config:
            found.update(_handler_names(value))
    return found


def _primary_handler(kind: str, config: Any) -> str | None:
    if not isinstance(config, Mapping):
        return None
    if kind == "model":
        value = config.get("model_handler", "AutoModelForCausalLM")
        return value if isinstance(value, str) else None
    if kind == "algorithm":
        value = config.get("handler")
        return value if isinstance(value, str) else None
    handlers = _handler_names(config)
    return next(iter(handlers)) if len(handlers) == 1 else None


def _registry_file(project_root: Path) -> Path:
    return project_root / "configs" / "extensions" / "registry.yaml"


def _recipes_file(project_root: Path) -> Path:
    return project_root / "configs" / "extensions" / "recipes.yaml"


def _curated_recipe_ids(project_root: Path) -> set[str]:
    path = _recipes_file(project_root)
    if not path.is_file():
        return set()
    payload = _safe_yaml(path.read_bytes(), str(path))
    if not isinstance(payload, Mapping) or not isinstance(payload.get("recipes"), list):
        return set()
    return {
        item["id"]
        for item in payload["recipes"]
        if isinstance(item, Mapping) and isinstance(item.get("id"), str)
    }


def _load_static_registry(project_root: Path) -> dict[str, Any]:
    path = _registry_file(project_root)
    if not path.is_file():
        raise ExtensionSchemaError(f"missing static extension registry: {path}")
    data = _safe_yaml(path.read_bytes(), str(path))
    mapping = _strict_keys(
        _require_mapping(data, "extension registry"),
        required={"schema_version", "installed", "handlers"},
        where="extension registry",
    )
    if str(mapping["schema_version"]) != SCHEMA_VERSION:
        raise ExtensionSchemaError("extension registry schema_version mismatch")
    if not isinstance(mapping["installed"], list):
        raise ExtensionSchemaError("extension registry installed must be a list")
    handlers = _require_mapping(mapping["handlers"], "extension registry handlers")
    if set(handlers) != set(EXTENSION_KINDS):
        raise ExtensionSchemaError(
            "extension registry handlers must contain model, dataset and algorithm"
        )
    return mapping


def _handler_metadata(
    registry: Mapping[str, Any], kind: str, name: str
) -> dict[str, Any] | None:
    handlers = registry.get("handlers", {})
    by_kind = handlers.get(kind, {}) if isinstance(handlers, Mapping) else {}
    value = by_kind.get(name) if isinstance(by_kind, Mapping) else None
    return dict(value) if isinstance(value, Mapping) else None


def _metadata_allows(metadata: Mapping[str, Any], key: str, value: str) -> bool:
    allowed = metadata.get(key, [])
    return isinstance(allowed, list) and ("*" in allowed or value in allowed)


def _validate_handler_metadata(
    metadata: Mapping[str, Any], *, operation: str, model_family: str
) -> list[str]:
    errors: list[str] = []
    if not _metadata_allows(metadata, "operations", operation):
        errors.append(f"handler does not support operation={operation}")
    if not _metadata_allows(metadata, "model_families", model_family):
        errors.append(f"handler does not support model family {model_family}")
    return errors
