"""Validate handler contracts, command arguments and composed Hydra recipes."""

from __future__ import annotations

import importlib.util
import shutil
import tempfile
import threading
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Sequence

from hydra.errors import HydraException
from omegaconf.errors import OmegaConfBaseException

from ..core import OPERATION_DIR
from .bundle import (
    _BundleView,
    _handler_metadata,
    _handler_names,
    _load_yaml_ref,
    _metadata_allows,
    _primary_handler,
    _ref_exists,
    _safe_yaml,
    _validate_handler_metadata,
)
from .schema import (
    _EXPERIMENT_RE,
    _OVERRIDE_KEY_RE,
    TEXT_MODALITY,
    ExtensionManifest,
    ExtensionSchemaError,
)


def _experiment_from_argv(argv: Sequence[str]) -> str:
    experiments = [
        token.split("=", 1)[1]
        for token in argv
        if token.lstrip("+").startswith("experiment=")
    ]
    if len(experiments) != 1:
        raise ExtensionSchemaError(
            "recipe.smoke.argv must contain exactly one experiment=<group/name> override"
        )
    experiment = experiments[0]
    if (
        not _EXPERIMENT_RE.fullmatch(experiment)
        or ".." in PurePosixPath(experiment).parts
    ):
        raise ExtensionSchemaError("recipe smoke experiment is not a safe Hydra group")
    return experiment


def _validate_smoke_argv(
    argv: Sequence[str], operation: str, *, bounded: bool = True
) -> str:
    if len(argv) < 5 or tuple(argv[:4]) != (
        "python",
        "src/surgery.py",
        "--config-name=surgery.yaml",
        f"operation={operation}",
    ):
        raise ExtensionSchemaError(
            "recipe.smoke.argv must start with: python src/surgery.py "
            f"--config-name=surgery.yaml operation={operation}"
        )
    for token in argv[4:]:
        if token == "--preflight" and not bounded:
            continue
        if token.startswith("-"):
            raise ExtensionSchemaError(
                f"unsupported command option in recipe.smoke.argv: {token}"
            )
        if "=" not in token:
            raise ExtensionSchemaError(
                f"recipe.smoke.argv accepts only Hydra key=value overrides: {token}"
            )
        key, value = token.split("=", 1)
        if not _OVERRIDE_KEY_RE.fullmatch(key):
            raise ExtensionSchemaError(f"unsafe Hydra override key: {key}")
        if "${" in value or "\x00" in value or "\n" in value or "\r" in value:
            raise ExtensionSchemaError(f"unsafe Hydra override value for {key}")
        if key.lstrip("+") == "operation" and value != operation:
            raise ExtensionSchemaError(
                "smoke operation override conflicts with manifest"
            )
        if key.lstrip("+") == "modality" and value != TEXT_MODALITY:
            raise ExtensionSchemaError("extension smoke must use modality=text")
        if key.startswith("hydra.") or key.startswith("paths.root_dir"):
            raise ExtensionSchemaError(f"smoke may not override {key}")
    if bounded and operation == "edit" and "max_edits=1" not in argv:
        raise ExtensionSchemaError("edit smoke must include max_edits=1")
    if (
        bounded
        and operation in {"inject", "unlearning"}
        and not any(
            token in {"trainer.args.max_steps=1", "+trainer.args.max_steps=1"}
            for token in argv
        )
    ):
        raise ExtensionSchemaError(
            f"{operation} smoke must include trainer.args.max_steps=1"
        )
    return _experiment_from_argv(argv)


def _validate_refs_and_compatibility(
    manifest: ExtensionManifest,
    *,
    project_root: Path,
    bundle: _BundleView | None,
    registry: Mapping[str, Any],
    curated: bool = False,
) -> tuple[list[str], bool]:
    """Return (errors, unknown_algorithm_scaffold)."""

    errors: list[str] = []
    unknown_scaffold = False
    refs = {
        "config_path": manifest.config_path,
        "recipe.model": manifest.recipe.model,
        "recipe.method": manifest.recipe.method,
        "recipe.evaluation": manifest.recipe.evaluation,
        **{
            f"recipe.datasets.{role}": path
            for role, path in manifest.recipe.datasets.items()
        },
    }
    if isinstance(manifest.recipe.model_hparams, str):
        refs["recipe.model_hparams"] = manifest.recipe.model_hparams
    loaded: dict[str, Any] = {}
    for label, relative in refs.items():
        try:
            loaded[label] = _load_yaml_ref(
                relative, project_root=project_root, bundle=bundle
            )
        except ExtensionSchemaError as error:
            errors.append(str(error))

    if "config_path" in loaded:
        primary = _primary_handler(manifest.kind, loaded["config_path"])
        if primary is None:
            errors.append(
                f"{manifest.config_path} does not expose one unambiguous {manifest.kind} handler"
            )
        elif primary != manifest.handler:
            errors.append(
                f"manifest handler {manifest.handler} does not match config handler {primary}"
            )
        if manifest.kind == "model":
            config = loaded["config_path"]
            if not isinstance(config, Mapping) or not isinstance(
                config.get("model_args"), Mapping
            ):
                errors.append("model config must contain model_args")
            elif not config["model_args"].get("pretrained_model_name_or_path"):
                errors.append(
                    "model config must set model_args.pretrained_model_name_or_path"
                )
            if not isinstance(config, Mapping) or not isinstance(
                config.get("tokenizer_args"), Mapping
            ):
                errors.append("model config must contain tokenizer_args")

    manifest_metadata = _handler_metadata(registry, manifest.kind, manifest.handler)
    if manifest_metadata is None:
        if (
            manifest.kind == "algorithm"
            and bundle is not None
            and bundle.has_tree("src")
            and bundle.has_tree("tests")
        ):
            unknown_scaffold = True
        else:
            errors.append(
                f"unknown {manifest.kind} handler {manifest.handler}; "
                "install and add it to configs/extensions/registry.yaml"
            )
    else:
        errors.extend(
            _validate_handler_metadata(
                manifest_metadata,
                operation=manifest.operation,
                model_family=manifest.recipe.model_family,
            )
        )

    model_config = loaded.get("recipe.model")
    model_handler = _primary_handler("model", model_config)
    if model_handler:
        metadata = _handler_metadata(registry, "model", model_handler)
        if metadata is None:
            errors.append(f"recipe references unknown model handler {model_handler}")
        else:
            errors.extend(
                _validate_handler_metadata(
                    metadata,
                    operation=manifest.operation,
                    model_family=manifest.recipe.model_family,
                )
            )

    method_config = loaded.get("recipe.method")
    method_handler = _primary_handler("algorithm", method_config)
    method_metadata = None
    if method_handler:
        method_metadata = _handler_metadata(registry, "algorithm", method_handler)
        if method_metadata is None:
            if not (unknown_scaffold and method_handler == manifest.handler):
                errors.append(
                    f"recipe references unknown algorithm handler {method_handler}"
                )
        else:
            errors.extend(
                _validate_handler_metadata(
                    method_metadata,
                    operation=manifest.operation,
                    model_family=manifest.recipe.model_family,
                )
            )

    architecture_specific = manifest.supports.architecture_specific or bool(
        method_metadata and method_metadata.get("architecture_specific", False)
    )
    # Built-in experiments contain their own mappings. Their runtime assets are
    # checked by surgery preflight; uploaded bundles must declare these assets.
    if not curated and architecture_specific and manifest.recipe.model_hparams is None:
        errors.append("architecture-specific methods require recipe.model_hparams")
    hparams = manifest.recipe.model_hparams
    if isinstance(hparams, str):
        hparams = loaded.get("recipe.model_hparams")
    if hparams is not None:
        if not isinstance(hparams, Mapping):
            errors.append("recipe.model_hparams must contain a mapping")
        else:
            family = hparams.get("model_family")
            if family != manifest.recipe.model_family:
                errors.append(
                    "model hparams model_family does not match recipe.model_family"
                )
            if (
                method_handler
                and hparams.get("handler", method_handler) != method_handler
            ):
                errors.append("model hparams handler does not match recipe method")
    if (
        not curated
        and method_metadata
        and method_metadata.get("requires_checkpoints", False)
    ):
        if not manifest.requires.checkpoints:
            errors.append(
                f"algorithm handler {method_handler} requires requires.checkpoints"
            )
    if (
        not curated
        and method_metadata
        and method_metadata.get("requires_statistics", False)
    ):
        if not manifest.requires.statistics:
            errors.append(
                f"algorithm handler {method_handler} requires requires.statistics"
            )

    for role, relative in manifest.recipe.datasets.items():
        config = loaded.get(f"recipe.datasets.{role}")
        if config is None:
            continue
        handlers = _handler_names(config)
        if not handlers:
            errors.append(f"dataset config {relative} has no handler")
            continue
        for handler in handlers:
            metadata = _handler_metadata(registry, "dataset", handler)
            if metadata is None:
                if not (
                    manifest.kind == "dataset"
                    and handler == manifest.handler
                    and bundle is not None
                ):
                    errors.append(
                        f"recipe references unknown dataset handler {handler}"
                    )
                continue
            if not _metadata_allows(metadata, "operations", manifest.operation):
                errors.append(
                    f"dataset handler {handler} does not support {manifest.operation}"
                )
            if not _metadata_allows(metadata, "dataset_roles", role):
                errors.append(f"dataset handler {handler} cannot fill role {role}")
            supported_knowledge = metadata.get("knowledge_types", [])
            if (
                not isinstance(supported_knowledge, list)
                or "*" not in supported_knowledge
                and not set(manifest.recipe.knowledge_types).issubset(
                    supported_knowledge
                )
            ):
                errors.append(
                    f"dataset handler {handler} does not support recipe knowledge types"
                )

    for requirement_type in ("files", "checkpoints", "statistics"):
        for relative in getattr(manifest.requires, requirement_type):
            if not _ref_exists(relative, project_root=project_root, bundle=bundle):
                errors.append(f"missing required {requirement_type[:-1]}: {relative}")
    for package in manifest.requires.python_packages:
        module_name = package.replace("-", "_")
        try:
            available = importlib.util.find_spec(module_name) is not None
        except (ImportError, AttributeError, ValueError):
            available = False
        if not available:
            errors.append(f"missing required Python package: {package}")

    return errors, unknown_scaffold


def _bundle_structure_errors(
    bundle: _BundleView, manifest: ExtensionManifest
) -> list[str]:
    errors: list[str] = []
    if not bundle.has_file("README.md"):
        errors.append("bundle is missing README.md")
    if not bundle.has_tree("configs"):
        errors.append("bundle is missing configs/")
    if not bundle.has_tree("data/sample"):
        errors.append("bundle is missing data/sample/")
    if not bundle.has_file(manifest.config_path):
        errors.append(
            f"bundle must include its primary config_path: {manifest.config_path}"
        )
    return errors


def _compose_overrides(argv: Sequence[str]) -> list[str]:
    overrides: list[str] = []
    for token in argv[4:]:
        if token == "--preflight":
            continue
        key = token.lstrip("+").split("=", 1)[0]
        if key in {"operation", "modality"}:
            continue
        overrides.append(token)
    return overrides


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
    except (HydraException, OmegaConfBaseException, OSError, ValueError) as error:
        errors.append(f"Hydra compose failed: {type(error).__name__}: {error}")
    return errors
