"""Static component compatibility and Hydra composition for extension recipes."""

from __future__ import annotations

import importlib
import importlib.util
import os
import re
import shutil
import sys
import tempfile
import threading
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Sequence

from .schema import (
    EXTENSION_KINDS,
    SCHEMA_VERSION,
    TEXT_MODALITY,
    ExtensionManifest,
    ExtensionSchemaError,
    _require_mapping,
    _safe_relative_path,
    _strict_keys,
)
from .bundles import (
    _BundleView,
    _load_yaml_ref,
    _ref_exists,
    _safe_project_path,
    _safe_yaml,
)

_EXPERIMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_./-]*$")
_OVERRIDE_KEY_RE = re.compile(r"^[+~]?[A-Za-z_][A-Za-z0-9_.@/+-]*$")
_COMPOSE_LOCK = threading.RLock()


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
    if manifest.recipe.model_hparams:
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
    if manifest.recipe.model_hparams and "recipe.model_hparams" in loaded:
        hparams = loaded["recipe.model_hparams"]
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
    base_name = {
        "unlearning": "unlearn.yaml",
        "inject": "inject.yaml",
        "edit": "edit.yaml",
    }[manifest.operation]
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


def _installed_manifest_paths(
    project_root: Path, registry: Mapping[str, Any]
) -> tuple[list[tuple[Path, ExtensionManifest]], list[str]]:
    manifests: list[tuple[Path, ExtensionManifest]] = []
    errors: list[str] = []
    for index, raw in enumerate(registry.get("installed", [])):
        try:
            relative = _safe_relative_path(raw, f"installed[{index}]")
            path = _safe_project_path(project_root, relative)
            if not path.is_file():
                raise ExtensionSchemaError(
                    f"installed manifest does not exist: {relative}"
                )
            manifest = ExtensionManifest.from_mapping(
                _safe_yaml(path.read_bytes(), relative)
            )
            manifests.append((path, manifest))
        except ExtensionSchemaError as error:
            errors.append(str(error))
    counts: dict[str, int] = {}
    for _, manifest in manifests:
        counts[manifest.id] = counts.get(manifest.id, 0) + 1
    duplicates = sorted(
        extension_id for extension_id, count in counts.items() if count > 1
    )
    if duplicates:
        errors.append(f"duplicate installed extension ids: {duplicates}")
    return manifests, errors


def _import_registered_handler(
    project_root: Path,
    metadata: Mapping[str, Any],
    handler: str,
) -> str | None:
    module_name = metadata.get("registry_module")
    attribute = metadata.get("registry_attribute")
    if not isinstance(module_name, str) or not isinstance(attribute, str):
        return (
            f"static handler registration for {handler} lacks registry import metadata"
        )
    if module_name not in {"model", "data", "trainer"}:
        return f"static handler registry module is not allowlisted: {module_name}"
    src_path = str(project_root / "src")
    inserted = src_path not in sys.path
    if "TRITON_CACHE_DIR" not in os.environ:
        safe_cache = Path(tempfile.gettempdir()) / "know-surgery-triton-cache"
        safe_cache.mkdir(parents=True, exist_ok=True)
        os.environ["TRITON_CACHE_DIR"] = str(safe_cache)
    if inserted:
        sys.path.insert(0, src_path)
    try:
        module = importlib.import_module(module_name)
        module_file = getattr(module, "__file__", None)
        expected_source = (project_root / "src").resolve()
        if not isinstance(module_file, str):
            return f"registered module {module_name} has no auditable source file"
        try:
            Path(module_file).resolve().relative_to(expected_source)
        except ValueError:
            return (
                f"registered module {module_name} was imported outside "
                f"{expected_source}"
            )
        registered = getattr(module, attribute, None)
        if not isinstance(registered, Mapping) or handler not in registered:
            return f"handler {handler} is not present in {module_name}.{attribute}"
    except Exception as error:
        return f"failed to import registered handler {handler}: {type(error).__name__}: {error}"
    finally:
        if inserted:
            try:
                sys.path.remove(src_path)
            except ValueError:
                pass
    return None


def _installed_import_errors(
    manifest: ExtensionManifest,
    *,
    project_root: Path,
    registry: Mapping[str, Any],
) -> list[str]:
    checks: set[tuple[str, str]] = {(manifest.kind, manifest.handler)}
    for kind, ref in (
        ("model", manifest.recipe.model),
        ("algorithm", manifest.recipe.method),
    ):
        config = _load_yaml_ref(ref, project_root=project_root, bundle=None)
        handler = _primary_handler(kind, config)
        if handler:
            checks.add((kind, handler))
    for ref in manifest.recipe.datasets.values():
        config = _load_yaml_ref(ref, project_root=project_root, bundle=None)
        checks.update(("dataset", handler) for handler in _handler_names(config))

    errors: list[str] = []
    for kind, handler in sorted(checks):
        metadata = _handler_metadata(registry, kind, handler)
        if metadata is None:
            errors.append(f"handler {handler} is not statically registered")
            continue
        error = _import_registered_handler(project_root, metadata, handler)
        if error:
            errors.append(error)
    return errors
