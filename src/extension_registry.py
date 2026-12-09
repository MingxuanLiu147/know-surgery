"""Compatibility imports for the text extension registry."""

import sys
from importlib.util import find_spec
from pathlib import Path

if __package__ == "src" and find_spec("know_surgery") is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from know_surgery.extensions import (  # noqa: F401
    CatalogRecord,
    DATASET_ROLES,
    ExtensionManifest,
    ExtensionRegistry,
    ExtensionRequirements,
    ExtensionSchemaError,
    ExtensionSupports,
    KNOWLEDGE_TYPES,
    PUBLIC_OPERATIONS,
    SCHEMA_VERSION,
    VALID_STATUSES,
    ValidationResult,
    discover_extensions,
    validate_bundle,
    validate_installed,
    __all__ as __all__,
)
from know_surgery.extensions.validator import (
    _validate_smoke_argv as _validate_smoke_argv,
)
