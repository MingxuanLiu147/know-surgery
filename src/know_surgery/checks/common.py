"""Shared input identities and ordered issue collection for an offline review."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from know_surgery.edit_data import file_sha256

LAYER_KEYS = ("layers", "edit_layers", "layer", "layer_id")
LAYERLESS_EDITORS = {"IKEEditor", "SERACEditor"}
AUXILIARY_MODEL_KEYS = (
    "sentence_model_name",
    "scope_model_name_or_path",
    "counterfactual_model_name_or_path",
)
MODULE_KEYS = (
    "rewrite_module_tmp",
    "layer_module_tmp",
    "mlp_module_tmp",
    "inner_params",
    "ln_f_module",
    "lm_head_module",
)
ASSET_KEYS = (
    "archive",
    "demonstration_path",
    "memory_path",
    "projection_path",
    "scope_training_path",
    "edit_network_path",
    "preservation_data_path",
    "mom2_data_path",
)
FILE_KEYS = {
    "data_path",
    "data_files",
    "edit_data_path",
    "eval_data_path",
    "benchmark_data_path",
    "train_path",
    "retain_path",
    "forget_path",
    *ASSET_KEYS,
}


class PreflightError(ValueError):
    """The configuration or its user review cannot be used for execution."""


@dataclass
class Review:
    root: Path
    config: dict
    inputs: dict = field(default_factory=dict)
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)

    @property
    def trainer(self):
        return self.config.get("trainer") or {}

    @property
    def method(self):
        return self.trainer.get("handler", "")

    @property
    def params(self):
        return self.trainer.get("method_args") or {}

    @property
    def uses_layers(self):
        return self.method not in LAYERLESS_EDITORS

    @property
    def intermediate_loss(self):
        return self.params.get("v_loss_mode") == "intermediate_logits" or (
            self.method == "AnyEditEditor"
            and self.params.get("implementation_variant") == "official_reference"
        )

    @property
    def archive_auxiliaries(self):
        return self.method == "SERACEditor" and bool(self.params.get("archive"))

    def issue(self, code, key, en, zh, *, warning=False):
        destination = self.warnings if warning else self.errors
        destination.append({"code": code, "key": key, "en": en, "zh": zh})


def _path(value: str, root: Path) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else root / path).resolve()


def _identity(path: Path) -> dict:
    stat = path.stat()
    result = {
        "path": str(path),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "ctime_ns": stat.st_ctime_ns,
    }
    if stat.st_size <= 64 * 1024 * 1024:
        result["sha256"] = file_sha256(path)
    else:
        result["identity_method"] = (
            "size_mtime_ctime; full asset compatibility checked by loader"
        )
    return result
