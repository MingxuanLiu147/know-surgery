"""Recover model, data, protocol and environment provenance."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .discovery import _history_link, _read_json, _read_yaml


def _section(mapping: dict, key: str) -> dict:
    """File sections may be missing, null or scalar Hydra selections."""
    value = mapping.get(key)
    return value if isinstance(value, dict) else {}


def _resolved_metadata(run_dir: Path) -> dict[str, Any]:
    history_link = _history_link(run_dir)
    sources = [run_dir, history_link[0]] if history_link else [run_dir]
    for source_dir in sources:
        config_name = "resolved_config.yaml"
        config = _read_yaml(source_dir / config_name)
        if not config:
            config_name = ".hydra/config.yaml"
            config = _read_yaml(source_dir / config_name)
        if config:
            break
    model = _section(config, "model")
    model_args = _section(model, "model_args")
    trainer = _section(config, "trainer")
    args = _section(trainer, "args")
    data = _section(config, "data")
    comparison = _comparison_metadata(
        source_dir, config, model, model_args, trainer, args, data
    )
    if history_link:
        history = history_link[1]
        comparison.update(
            {
                "scope": {
                    key: history[key]
                    for key in (
                        "step",
                        "reference",
                        "evaluation_scope",
                        "evaluated_request_indices",
                    )
                },
                "request_count": len(history["evaluated_request_indices"]),
                "budget": {
                    "edits_applied": history["step"],
                    **(comparison.get("budget") or {}),
                },
                # A completed parent does not turn a prefix into its final benchmark.
                "complete_benchmark": _read_json(run_dir / "input_manifest.json").get(
                    "complete_benchmark"
                ),
            }
        )
    return {
        "modality": config.get("modality"),
        "model": model_args.get("pretrained_model_name_or_path")
        or model.get("model_path"),
        "trainer": trainer.get("handler") or trainer.get("_target_"),
        "dataset": sorted(
            f"{role}/{name}"
            for role, datasets in data.items()
            if isinstance(datasets, dict)
            for name in datasets
        )
        or None,
        "task_name": run_dir.name
        if history_link
        else config.get("task_name") or run_dir.name,
        "seed": args.get("seed"),
        "comparison": comparison,
        **(
            {
                "history": history_link[1],
                "metadata_source": (
                    ("../../" if source_dir != run_dir else "") + config_name
                )
                if config
                else None,
            }
            if history_link
            else {}
        ),
    }


def _fingerprint(value: Any) -> str | None:
    if not value:
        return None
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    # An unresolved configuration cannot identify the inputs actually used.
    if "${" in encoded or "???" in encoded:
        return None
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _configured_files(value: Any) -> list[str]:
    """Local data inputs explicitly named in a data or evaluator configuration."""
    if isinstance(value, dict):
        paths = []
        for key, item in value.items():
            if key in {
                "data_path",
                "edit_data_path",
                "eval_data_path",
                "benchmark_data_path",
            }:
                if isinstance(item, str) and item:
                    paths.append(item)
            elif key == "data_files":
                entries = (
                    item.values()
                    if isinstance(item, dict)
                    else item
                    if isinstance(item, list)
                    else [item]
                )
                paths.extend(
                    entry for entry in entries if isinstance(entry, str) and entry
                )
            else:
                paths.extend(_configured_files(item))
        return paths
    if isinstance(value, list):
        return [path for item in value for path in _configured_files(item)]
    return []


def _data_identity(
    manifest: dict[str, Any], data: dict[str, Any], evaluation: Any
) -> dict[str, Any] | None:
    """Use recorded input hashes, never the current contents of a mutable source."""
    files: list[dict[str, Any]] = []
    for group in ("data_files", "image_files", "evaluation_files"):
        records = manifest.get(group, []) or []
        if not isinstance(records, list):
            return None
        for item in records:
            if not isinstance(item, dict):
                return None
            files.append(
                {"role": group, "path": item.get("path"), "sha256": item.get("sha256")}
            )
    datasets = manifest.get("datasets", []) or []
    if not isinstance(datasets, list):
        return None
    for dataset in datasets:
        if not isinstance(dataset, dict):
            return None
        role = dataset.get("split") or dataset.get("handler") or dataset.get("dataset")
        items = dataset.get("files")
        if items is None:
            items = [
                {"path": dataset.get("data_path"), "sha256": dataset.get("sha256")}
            ]
        # A source with no recorded hash must not disappear from the check.
        if not isinstance(items, list) or not items:
            return None
        for item in items:
            if not isinstance(item, dict):
                return None
            files.append(
                {"role": role, "path": item.get("path"), "sha256": item.get("sha256")}
            )
    if (
        not files
        or not (manifest.get("data_files") or manifest.get("datasets"))
        or not _fingerprint(data)
    ):
        return None
    for item in files:
        digest = item["sha256"]
        if (
            not item["role"]
            or not item["path"]
            or not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdefABCDEF" for character in digest)
        ):
            return None
        item["sha256"] = digest.lower()
    recorded_paths = {Path(item["path"]).as_posix() for item in files}
    for raw in _configured_files(data) + _configured_files(evaluation):
        path = Path(raw).as_posix()
        if not any(
            recorded == path
            or (not Path(path).is_absolute() and recorded.endswith("/" + path))
            for recorded in recorded_paths
        ):
            return None
    identity = {
        "configuration_sha256": _fingerprint(data),
        "files": sorted(files, key=lambda item: json.dumps(item, sort_keys=True)),
    }
    if "request_preview_sha256" in manifest:
        digest = manifest["request_preview_sha256"]
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdefABCDEF" for character in digest)
        ):
            return None
        identity["request_preview_sha256"] = digest.lower()
    return identity


def _evaluation_settings(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _evaluation_settings(item)
            for key, item in value.items()
            if key not in {"output_dir", "overwrite"}
        }
    if isinstance(value, list):
        return [_evaluation_settings(item) for item in value]
    return value


def _recorded_sha256(value: Any) -> str | None:
    if (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdefABCDEF" for character in value)
    ):
        return value.lower()
    return None


def _unlearning_settings(payload: dict[str, Any]) -> dict[str, Any] | None:
    """Recover explicit settings from the saved target-NLL evaluator format."""
    boundary = payload.get("boundary_contract")
    if not isinstance(boundary, dict) or not all(
        isinstance(boundary.get(key), str) and boundary[key]
        for key in (
            "version",
            "prompt_encoding",
            "target_encoding",
            "concatenation",
            "labels",
            "truncation",
        )
    ):
        return None
    if type(payload.get("max_length")) is not int or payload["max_length"] <= 0:
        return None
    data = payload.get("data")
    if not isinstance(data, dict):
        return None
    recorded = {}
    for role in ("forget", "retain"):
        item = data.get(role)
        if not isinstance(item, dict):
            return None
        digest = _recorded_sha256(item.get("sha256"))
        count = item.get("records")
        if digest is None or type(count) is not int or count <= 0:
            return None
        recorded[role] = {"sha256": digest, "records": count}
    return {
        "boundary_contract": boundary,
        "max_length": payload["max_length"],
        "data": recorded,
    }


def _comparison_metadata(
    run_dir: Path,
    config: dict,
    model: dict,
    model_args: dict,
    trainer: dict,
    args: dict,
    data: dict,
) -> dict[str, Any]:
    """Align with Skill comparison fields, adding data-role, evaluator and budget checks.

    These are checks of recorded conditions, not proof of method fidelity or of
    benchmark validity. Older runs without these records remain exploratory.
    """
    trace = _read_json(run_dir / "run_trace.json")
    manifest = _read_json(run_dir / "input_manifest.json")
    environment = _read_json(run_dir / "environment.json")
    unlearning = _read_json(run_dir / "unlearning_metrics.json")
    saved_evaluation = _unlearning_settings(unlearning)
    model_identity = _section(unlearning, "base_model_identity")
    boundary = _section(unlearning, "boundary_contract")
    method_args = _section(trainer, "method_args")
    budget = _section(trace, "budget")
    if not budget:
        limits = {
            key: args[key]
            for key in ("max_steps", "num_train_epochs")
            if type(args.get(key)) in (int, float) and args[key] > 0
        }
        if (
            type(method_args.get("num_steps")) in (int, float)
            and method_args["num_steps"] > 0
        ):
            limits["method_num_steps"] = method_args["num_steps"]
        budget = (
            {
                **limits,
                **{
                    key: args[key]
                    for key in (
                        "per_device_train_batch_size",
                        "gradient_accumulation_steps",
                    )
                    if key in args
                },
            }
            if limits
            else None
        )
    scope = trace.get("scope") or manifest.get("used_samples")
    count = manifest.get("request_count")
    if count is None:
        count = _section(manifest, "used_samples").get("train")
    if not scope and type(count) is int and count > 0:
        scope = {"request_count": count}
    gpu = environment.get("gpu_name") or environment.get("cuda_devices")
    if not gpu and environment.get("cuda_available") is False:
        gpu = "cpu"
    return {
        "model": trace.get("model_id")
        or model_args.get("pretrained_model_name_or_path")
        or model.get("model_path"),
        "model_revision": trace.get("model_revision")
        or environment.get("model_revision")
        or model_args.get("revision")
        or _recorded_sha256(model_identity.get("identity_sha256")),
        "dataset": _data_identity(manifest, data, config.get("eval")),
        "scope": scope,
        "request_count": count if type(count) is int and count > 0 else None,
        "protocol": trace.get("protocol") or boundary.get("version"),
        "evaluation": _fingerprint(
            {
                "configured": _evaluation_settings(config.get("eval")),
                "saved": saved_evaluation,
            }
            if saved_evaluation
            else _evaluation_settings(config.get("eval"))
        ),
        "budget": budget,
        "seed": args.get("seed"),
        "environment": {
            "device": gpu,
            "torch": environment.get("torch"),
            "transformers": environment.get("transformers"),
        },
        "complete_benchmark": manifest.get("complete_benchmark"),
    }
