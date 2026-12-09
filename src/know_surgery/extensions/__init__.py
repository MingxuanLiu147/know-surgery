"""Typed, auditable extension registry."""

from ..core.operations import PUBLIC_OPERATIONS
from .catalog import (
    ExtensionRegistry,
    discover_extensions,
    validate_bundle,
    validate_installed,
)
from .records import CatalogRecord, ValidationResult
from .schema import (
    DATASET_ROLES,
    KNOWLEDGE_TYPES,
    SCHEMA_VERSION,
    VALID_STATUSES,
    ExtensionManifest,
    ExtensionRequirements,
    ExtensionSchemaError,
    ExtensionSupports,
)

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
