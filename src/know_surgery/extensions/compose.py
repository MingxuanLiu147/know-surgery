"""Compose extension overlays without mutating the project configuration."""

from __future__ import annotations

import shutil
import tempfile
import threading
from pathlib import Path
from typing import Mapping

from ..core.operations import OPERATION_DIR
from .bundle import _BundleView, _load_yaml_ref, _ref_exists, _safe_yaml
from .references import _handler_names, _primary_handler
from .schema import ExtensionManifest, ExtensionSchemaError
from .validator import _compose_overrides, _validate_smoke_argv

_COMPOSE_LOCK = threading.RLock()


def _materialize_config_overlay(
    project_root: Path, bundle: _BundleView | None, destination: Path
) -> None:
    source = project_root / "configs"
    if not source.is_dir():
        raise ExtensionSchemaError(f"missing project configs directory: {source}")
    shutil.copytree(source, destination)
    if bundle is None:
        return
    for relative, payload in bundle.files.items():
        if not relative.startswith("configs/"):
            continue
        # Every YAML file is parsed before Hydra sees it; this rejects Python tags.
        if relative.endswith((".yaml", ".yml")):
            _safe_yaml(payload, relative)
        target = destination / relative.removeprefix("configs/")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)


def _compose_recipe(
    manifest: ExtensionManifest,
    *,
    project_root: Path,
    bundle: _BundleView | None,
    bounded: bool = True,
) -> list[str]:
    errors: list[str] = []
    experiment = _validate_smoke_argv(
        manifest.recipe.smoke.argv, manifest.operation, bounded=bounded
    )
    experiment_ref = f"configs/experiment/{experiment}.yaml"
    if not _ref_exists(experiment_ref, project_root=project_root, bundle=bundle):
        return [f"smoke experiment does not exist: {experiment_ref}"]
    base_name = f"{OPERATION_DIR[manifest.operation]}.yaml"
    try:
        from hydra import compose, initialize_config_dir
        from hydra.core.global_hydra import GlobalHydra
        from omegaconf import OmegaConf

        with tempfile.TemporaryDirectory(prefix="know-surgery-extension-") as temp:
            config_dir = Path(temp) / "configs"
            _materialize_config_overlay(project_root, bundle, config_dir)
            with _COMPOSE_LOCK:
                GlobalHydra.instance().clear()
                try:
                    with initialize_config_dir(
                        config_dir=str(config_dir),
                        job_name="validate_extension",
                        version_base=None,
                    ):
                        cfg = compose(
                            config_name=base_name,
                            overrides=_compose_overrides(manifest.recipe.smoke.argv),
                        )
                finally:
                    GlobalHydra.instance().clear()
            trainer_handler = str(cfg.trainer.get("handler", ""))
            method_config = _load_yaml_ref(
                manifest.recipe.method, project_root=project_root, bundle=bundle
            )
            expected_handler = _primary_handler("algorithm", method_config)
            if expected_handler and trainer_handler != expected_handler:
                errors.append(
                    "composed trainer handler does not match recipe.method "
                    f"({trainer_handler} != {expected_handler})"
                )
            data = OmegaConf.to_container(cfg.data, resolve=False)
            if isinstance(data, Mapping):
                for role, relative in manifest.recipe.datasets.items():
                    role_node = data.get(role)
                    if (
                        isinstance(role_node, Mapping)
                        and len(role_node) == 1
                        and role in role_node
                    ):
                        role_node = role_node[role]
                    actual = _handler_names(role_node)
                    expected = _handler_names(
                        _load_yaml_ref(
                            relative, project_root=project_root, bundle=bundle
                        )
                    )
                    if expected and not expected.issubset(actual):
                        errors.append(
                            f"composed data role {role} does not match recipe dataset"
                        )
            else:
                errors.append("composed data config is not a mapping")
    except Exception as error:  # Hydra exposes several configuration exception types.
        errors.append(f"Hydra compose failed: {type(error).__name__}: {error}")
    return errors
