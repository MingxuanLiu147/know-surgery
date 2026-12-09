"""Serializable validation and catalog records."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .schema import TEXT_MODALITY, ExtensionManifest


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
