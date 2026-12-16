"""Validate installed imports, smoke results and bound verification receipts."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from .bundle import (
    _handler_metadata,
    _handler_names,
    _load_yaml_ref,
    _primary_handler,
    _safe_project_path,
)
from .schema import SCHEMA_VERSION, ExtensionManifest, ExtensionSchemaError
from .validator import _validate_smoke_argv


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
    except (ImportError, OSError, RuntimeError) as error:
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


def _evidence_dir(project_root: Path, extension_id: str) -> Path:
    return project_root / "saves" / "extension_validation" / extension_id


def _read_evidence(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return dict(value) if isinstance(value, Mapping) else None


def _computed_evidence_status(
    manifest: ExtensionManifest, project_root: Path
) -> tuple[str, str | None, list[str]]:
    evidence_dir = _evidence_dir(project_root, manifest.id)
    benchmark_path = evidence_dir / "benchmark.json"
    benchmark = _read_evidence(benchmark_path)
    if benchmark:
        summary = benchmark.get("summary_path")
        valid_summary = False
        if isinstance(summary, str):
            try:
                summary_path = _safe_project_path(project_root, summary)
                valid_summary = _read_evidence(summary_path) is not None
            except ExtensionSchemaError:
                valid_summary = False
        runs = benchmark.get("runs")
        valid_runs = isinstance(runs, list) and bool(runs)
        if valid_runs:
            for run in runs:
                if not isinstance(run, Mapping) or not isinstance(run.get("seed"), int):
                    valid_runs = False
                    break
                for key in (
                    "summary_path",
                    "resolved_config_path",
                    "command_path",
                    "input_manifest_path",
                    "run_trace_path",
                ):
                    relative = run.get(key)
                    if not isinstance(relative, str):
                        valid_runs = False
                        break
                    try:
                        artifact = _safe_project_path(project_root, relative)
                    except ExtensionSchemaError:
                        valid_runs = False
                        break
                    if not artifact.is_file():
                        valid_runs = False
                        break
                    if key in {"summary_path", "input_manifest_path", "run_trace_path"}:
                        payload = _read_evidence(artifact)
                        if payload is None:
                            valid_runs = False
                            break
                        if (
                            key == "run_trace_path"
                            and payload.get("status") != "success"
                        ):
                            valid_runs = False
                            break
                if not valid_runs:
                    break
        if (
            benchmark.get("schema_version") == SCHEMA_VERSION
            and benchmark.get("extension_id") == manifest.id
            and benchmark.get("manifest_sha256") == manifest.digest
            and benchmark.get("status") == "success"
            and isinstance(benchmark.get("run_count"), int)
            and benchmark["run_count"] > 0
            and benchmark["run_count"] == (len(runs) if isinstance(runs, list) else -1)
            and valid_summary
            and valid_runs
        ):
            return "benchmark_verified", str(benchmark_path), []
    smoke_path = evidence_dir / "validation.json"
    smoke = _read_evidence(smoke_path)
    if smoke:
        try:
            expected_command, run_dir = _smoke_command(manifest, project_root)
        except ExtensionSchemaError:
            expected_command, run_dir = (), evidence_dir / "run"
        expected_artifacts = list(manifest.recipe.smoke.expected_artifacts)
        artifacts_exist = all(
            (run_dir / relative).is_file() for relative in expected_artifacts
        )
        if (
            smoke.get("schema_version") == SCHEMA_VERSION
            and smoke.get("extension_id") == manifest.id
            and smoke.get("manifest_sha256") == manifest.digest
            and smoke.get("status") == "success"
            and smoke.get("command") == list(expected_command)
            and smoke.get("returncode") == 0
            and smoke.get("expected_artifacts") == expected_artifacts
            and smoke.get("missing_artifacts") == []
            and artifacts_exist
        ):
            return "smoke_verified", str(smoke_path), []
    reasons: list[str] = []
    if benchmark_path.exists():
        reasons.append("benchmark evidence is invalid or stale")
    if smoke_path.exists():
        reasons.append("smoke evidence is invalid, failed, or stale")
    return "configured", None, reasons


def _smoke_command(
    manifest: ExtensionManifest, project_root: Path
) -> tuple[tuple[str, ...], Path]:
    _validate_smoke_argv(manifest.recipe.smoke.argv, manifest.operation)
    run_dir = _evidence_dir(project_root, manifest.id) / "run"
    argv = list(manifest.recipe.smoke.argv)
    forbidden_output_keys = {
        "trainer.args.output_dir",
        "paths.output_dir",
        "hydra.run.dir",
    }
    for token in argv:
        key = token.lstrip("+").split("=", 1)[0]
        if key in forbidden_output_keys:
            raise ExtensionSchemaError(
                "smoke output directories are controlled by the validator"
            )
    argv[0] = sys.executable
    argv.append(f"trainer.args.output_dir={run_dir.as_posix()}")
    save_key = "save_edited_model" if manifest.operation == "edit" else "save_model"
    save_overrides = [
        token for token in argv if token.lstrip("+").split("=", 1)[0] == save_key
    ]
    if save_overrides:
        if any(token.split("=", 1)[1].lower() != "false" for token in save_overrides):
            raise ExtensionSchemaError(f"installed smoke requires {save_key}=false")
    else:
        argv.append(
            "save_edited_model=false"
            if manifest.operation == "edit"
            else "+save_model=false"
        )
    return tuple(argv), run_dir


def _run_installed_smoke(
    manifest: ExtensionManifest, project_root: Path
) -> tuple[bool, tuple[str, ...], Path, list[str]]:
    command, run_dir = _smoke_command(manifest, project_root)
    evidence_dir = _evidence_dir(project_root, manifest.id)
    evidence_dir.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.update(
        {
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_OFFLINE": "1",
            "PYTHONUNBUFFERED": "1",
        }
    )
    started = datetime.now(timezone.utc)
    completed = subprocess.run(
        list(command),
        cwd=project_root,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60 * 60,
        check=False,
    )
    missing: list[str] = []
    for relative in manifest.recipe.smoke.expected_artifacts:
        artifact = (run_dir / relative).resolve()
        try:
            artifact.relative_to(run_dir.resolve())
        except ValueError:
            missing.append(relative)
            continue
        if not artifact.is_file():
            missing.append(relative)
    success = completed.returncode == 0 and not missing
    evidence = {
        "schema_version": SCHEMA_VERSION,
        "extension_id": manifest.id,
        "manifest_sha256": manifest.digest,
        "status": "success" if success else "failed",
        "started_at_utc": started.isoformat(),
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": list(command),
        "returncode": completed.returncode,
        "expected_artifacts": list(manifest.recipe.smoke.expected_artifacts),
        "missing_artifacts": missing,
        "stdout_tail": completed.stdout[-8_000:],
        "stderr_tail": completed.stderr[-8_000:],
    }
    evidence_path = evidence_dir / "validation.json"
    evidence_path.write_text(
        json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    reasons: list[str] = []
    if completed.returncode != 0:
        reasons.append(f"smoke command exited with code {completed.returncode}")
    if missing:
        reasons.append(f"smoke is missing expected artifacts: {missing}")
    return success, command, evidence_path, reasons
