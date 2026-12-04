"""Safe, auditable registry for Know-Surgery text extensions.

The extension boundary is intentionally conservative:

* uploaded bundles are parsed as data and their Python is never imported;
* installed handlers must be named in ``configs/extensions/registry.yaml``;
* public operations remain ``unlearning``, ``inject`` and ``edit``;
* verification status is derived from checks/evidence, never from a manifest.

The module is importable both as ``src.extension_registry`` from the repository
root and as ``extension_registry`` when ``src`` is on ``PYTHONPATH``.
"""

if __package__:
    from .extension_validation import bundles, registry, schema, validation
else:
    from extension_validation import bundles, registry, schema, validation

SCHEMA_VERSION = schema.SCHEMA_VERSION
PUBLIC_OPERATIONS = schema.PUBLIC_OPERATIONS
EXTENSION_KINDS = schema.EXTENSION_KINDS
TEXT_MODALITY = schema.TEXT_MODALITY
VALID_STATUSES = schema.VALID_STATUSES
KNOWLEDGE_TYPES = schema.KNOWLEDGE_TYPES
DATASET_ROLES = schema.DATASET_ROLES
DATA_FORMATS = schema.DATA_FORMATS
EDIT_MODES = schema.EDIT_MODES
REQUIRED_ROLES = schema.REQUIRED_ROLES
CatalogRecord = schema.CatalogRecord
ExtensionManifest = schema.ExtensionManifest
ExtensionRequirements = schema.ExtensionRequirements
ExtensionSchemaError = schema.ExtensionSchemaError
ExtensionSupports = schema.ExtensionSupports
ExtensionRecipe = schema.ExtensionRecipe
SmokeRecipe = schema.SmokeRecipe
ValidationResult = schema.ValidationResult

MAX_BUNDLE_BYTES = bundles.MAX_BUNDLE_BYTES
MAX_BUNDLE_FILES = bundles.MAX_BUNDLE_FILES
ALLOWED_BUNDLE_ROOTS = bundles.ALLOWED_BUNDLE_ROOTS

ExtensionRegistry = registry.ExtensionRegistry
discover_extensions = registry.discover_extensions
validate_installed = registry.validate_installed
validate_bundle = registry.validate_bundle

_validate_smoke_argv = validation._validate_smoke_argv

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
