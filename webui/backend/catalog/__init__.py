"""Public repository catalog."""

from __future__ import annotations

from know_surgery.core.operations import DATASET_ROLES as DATASET_ROLES
from know_surgery.core.operations import OPERATION_DIR as OPERATION_DIR

from .argv import OVERRIDE_KEY as OVERRIDE_KEY
from .argv import CommandArguments
from .argv import display_command as display_command
from .inventory import EVALUATION_SUPPORT as EVALUATION_SUPPORT
from .inventory import ROOT as ROOT
from .inventory import CatalogError as CatalogError
from .inventory import CatalogInventory
from .sources import LocalSources
from .validation import RequestValidation


class RepositoryCatalog(
    CatalogInventory, RequestValidation, LocalSources, CommandArguments
):
    """Repository-backed capability catalog and command composition."""
