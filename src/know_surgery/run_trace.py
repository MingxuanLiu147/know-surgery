"""Persist effective inputs, training scope, environment and per-rank run traces."""

import hashlib
import json
import os
import sys
import time
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import transformers
from omegaconf import DictConfig, OmegaConf

from know_surgery.edit_data import file_sha256


def _edit_output_dir(cfg: DictConfig) -> Path:
    return Path(str(cfg.trainer.args.output_dir)).expanduser()


def _start_edit_run_trace(cfg: DictConfig) -> float:
    """Persist the resolved invocation/config before a surgery run starts."""
    output_dir = _edit_output_dir(cfg)
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        resolved_yaml = OmegaConf.to_yaml(cfg, resolve=True)
    except Exception:
        resolved_yaml = OmegaConf.to_yaml(cfg, resolve=False)
    rank = int(os.environ.get("RANK", "0"))
    if rank == 0:
        (output_dir / "resolved_config.yaml").write_text(
            resolved_yaml, encoding="utf-8"
        )
    command = str(cfg.get("invocation_command", "python src/train.py"))
    if rank == 0:
        (output_dir / "command.txt").write_text(f"{command}\n", encoding="utf-8")

    cuda_available = torch.cuda.is_available()
    cuda_device_count = torch.cuda.device_count() if cuda_available else 0
    environment = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_available": cuda_available,
        "cuda_device_count": cuda_device_count,
        "cuda_devices": [
            torch.cuda.get_device_name(index) for index in range(cuda_device_count)
        ],
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "seed": int(cfg.trainer.args.seed),
        "task_name": str(cfg.get("task_name", "")),
        "operation": str(cfg.get("operation", "edit")),
        "mode": str(cfg.get("mode", "")),
        "edit_type": str(cfg.get("edit_type", "single")),
        "rank": rank,
        "world_size": int(os.environ.get("WORLD_SIZE", "1")),
        "local_rank": int(os.environ.get("LOCAL_RANK", "0")),
    }
    environment_name = (
        "environment.json" if rank == 0 else f"environment.rank{rank}.json"
    )
    (output_dir / environment_name).write_text(
        json.dumps(environment, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if cuda_available:
        for index in range(cuda_device_count):
            torch.cuda.reset_peak_memory_stats(index)
    return time.perf_counter()


def _record_model_placement(output_dir: Path, model) -> None:
    """Record actual model allocation, including each DDP rank's local replica."""
    rank = int(os.environ.get("RANK", "0"))
    name = "environment.json" if rank == 0 else f"environment.rank{rank}.json"
    path = output_dir / name
    environment = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    parameter_numel_by_device = {}
    for parameter in model.parameters():
        device = str(parameter.device)
        parameter_numel_by_device[device] = (
            parameter_numel_by_device.get(device, 0) + parameter.numel()
        )
    environment["model_hf_device_map"] = {
        str(key): str(value)
        for key, value in getattr(model, "hf_device_map", {}).items()
    }
    environment["parameter_numel_by_device"] = parameter_numel_by_device
    path.write_text(
        json.dumps(environment, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _record_training_scope(output_dir: Path, data) -> None:
    """Record lengths after case limits, separately from original source sizes."""
    if int(os.environ.get("RANK", "0")) != 0:
        return
    dataset = data.get("train")
    if dataset is None:
        return

    def sample_count(value):
        if isinstance(value, Mapping):
            return sum(sample_count(item) for item in value.values())
        return len(value)

    used_samples = {"train": sample_count(dataset)}
    for split in ("eval", "test"):
        if data.get(split) is not None:
            used_samples[split] = sample_count(data[split])
    for split in ("forget", "retain"):
        scoped = getattr(dataset, split, None)
        if scoped is not None:
            used_samples[split] = sample_count(scoped)
    path = output_dir / "input_manifest.json"
    manifest = json.loads(path.read_text()) if path.exists() else {}
    manifest["used_samples"] = used_samples
    path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _write_edit_input_manifest(
    output_dir: Path,
    edit_data: Any,
    method_args: Mapping[str, Any] | None = None,
) -> None:
    datasets = edit_data.values() if isinstance(edit_data, Mapping) else [edit_data]
    records = []
    for dataset in datasets:
        data_path = getattr(dataset, "data_path", None)
        path = Path(data_path) if data_path is not None else None
        record = {
            "handler": dataset.__class__.__name__,
            "normalized_samples": len(dataset),
            "data_path": str(path) if path is not None else None,
            "sha256": None,
            "provenance_path": None,
        }
        if path is not None and path.is_file():
            record["sha256"] = file_sha256(path)
            provenance = path.parent / "provenance.json"
            if provenance.is_file():
                record["provenance_path"] = str(provenance)
        scope_path = getattr(dataset, "scope_training_path", None)
        if scope_path:
            record["scope_training"] = {
                "path": str(scope_path),
                "sha256": file_sha256(Path(scope_path)),
            }
        records.append(record)
    method_inputs = []
    for key in (
        "archive",
        "edit_network_path",
        "projection_path",
        "demonstration_path",
        "memory_path",
    ):
        raw_path = (method_args or {}).get(key)
        if not raw_path:
            continue
        path = Path(str(raw_path)).expanduser()
        entry = {
            "key": key,
            "path": str(path),
            "exists": path.is_file(),
            "size_bytes": None,
            "sha256": None,
        }
        if path.is_file():
            payload = path.read_bytes()
            entry["size_bytes"] = len(payload)
            entry["sha256"] = hashlib.sha256(payload).hexdigest()
        method_inputs.append(entry)

    (output_dir / "input_manifest.json").write_text(
        json.dumps(
            {"datasets": records, "method_inputs": method_inputs},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def _dataset_file_record(raw_path, *, count_jsonl=False):
    path = Path(str(raw_path)).expanduser().resolve()
    record = {
        "path": str(path),
        "records": None,
        "sha256": None,
        "provenance_path": None,
    }
    if not path.is_file():
        return record
    payload = path.read_bytes()
    record["sha256"] = hashlib.sha256(payload).hexdigest()
    try:
        if count_jsonl and path.suffix.lower() == ".jsonl":
            record["records"] = sum(
                bool(line.strip()) for line in payload.decode("utf-8").splitlines()
            )
        else:
            decoded = json.loads(payload)
            if isinstance(decoded, list):
                record["records"] = len(decoded)
    except (UnicodeDecodeError, json.JSONDecodeError):
        pass
    provenance = path.parent / "provenance.json"
    if provenance.is_file():
        record["provenance_path"] = str(provenance.resolve())
    return record


def _save_dataset_manifest(output_dir, cfg, default_operation, records):
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "input_manifest.json").write_text(
        json.dumps(
            {
                "operation": str(cfg.get("operation", default_operation)),
                "task_name": str(cfg.get("task_name", "")),
                "datasets": records,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def _write_unlearning_input_manifest(output_dir: Path, cfg: DictConfig) -> None:
    """Record the concrete local forget/retain inputs used by an unlearning run."""
    data_cfg = OmegaConf.to_container(cfg.data, resolve=True)
    records: list[dict[str, Any]] = []

    for split, datasets_cfg in data_cfg.items():
        if split == "anchor" or not isinstance(datasets_cfg, Mapping):
            continue
        for dataset_name, dataset_cfg in datasets_cfg.items():
            if not isinstance(dataset_cfg, Mapping):
                continue
            hf_args = dataset_cfg.get("args", {}).get("hf_args", {})
            data_files = hf_args.get("data_files")
            if isinstance(data_files, Mapping):
                paths = list(data_files.values())
            elif isinstance(data_files, (list, tuple)):
                paths = list(data_files)
            elif data_files is None:
                paths = []
            else:
                paths = [data_files]

            record = {
                "split": split,
                "dataset": dataset_name,
                "handler": dataset_cfg.get("handler"),
                "source": hf_args.get("path"),
                "source_config": hf_args.get("name"),
                "source_split": hf_args.get("split"),
                "files": [_dataset_file_record(raw) for raw in paths],
            }
            records.append(record)
    _save_dataset_manifest(output_dir, cfg, "unlearning", records)


def _write_injection_input_manifest(output_dir: Path, cfg: DictConfig) -> None:
    """Record concrete train inputs used by a knowledge injection run."""
    data_cfg = OmegaConf.to_container(cfg.data, resolve=True)
    datasets_cfg = data_cfg.get("train", {}) if isinstance(data_cfg, Mapping) else {}
    records: list[dict[str, Any]] = []

    if isinstance(datasets_cfg, Mapping):
        for dataset_name, dataset_cfg in datasets_cfg.items():
            if not isinstance(dataset_cfg, Mapping):
                continue
            args = dataset_cfg.get("args", {})
            args = args if isinstance(args, Mapping) else {}
            hf_args = args.get("hf_args", {})
            hf_args = hf_args if isinstance(hf_args, Mapping) else {}
            raw_paths: list[Any] = []
            data_path = args.get("data_path")
            if data_path:
                raw_paths.append(data_path)
            data_files = hf_args.get("data_files")
            if isinstance(data_files, Mapping):
                raw_paths.extend(data_files.values())
            elif isinstance(data_files, (list, tuple)):
                raw_paths.extend(data_files)
            elif data_files:
                raw_paths.append(data_files)

            records.append(
                {
                    "split": "train",
                    "dataset": dataset_name,
                    "handler": dataset_cfg.get("handler"),
                    "source": hf_args.get("path") or ("local" if data_path else None),
                    "source_config": hf_args.get("name"),
                    "source_split": hf_args.get("split"),
                    "format_type": args.get("format_type"),
                    "files": [
                        _dataset_file_record(raw, count_jsonl=True) for raw in raw_paths
                    ],
                }
            )
    _save_dataset_manifest(output_dir, cfg, "inject", records)


def _finish_edit_run_trace(
    output_dir: Path, started_at: float, *, status: str = "success"
) -> None:
    peak_by_device = {}
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            peak_by_device[str(index)] = {
                "name": torch.cuda.get_device_name(index),
                "max_memory_allocated_bytes": torch.cuda.max_memory_allocated(index),
                "max_memory_reserved_bytes": torch.cuda.max_memory_reserved(index),
            }
    trace = {
        "status": status,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": time.perf_counter() - started_at,
        "peak_cuda_memory": peak_by_device,
        "artifacts": sorted(
            path.name for path in output_dir.iterdir() if path.is_file()
        ),
    }
    rank = int(os.environ.get("RANK", "0"))
    trace["rank"] = rank
    trace["world_size"] = int(os.environ.get("WORLD_SIZE", "1"))
    trace_name = "run_trace.json" if rank == 0 else f"run_trace.rank{rank}.json"
    (output_dir / trace_name).write_text(
        json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _record_evaluation_inputs(output_dir: Path, eval_cfgs) -> None:
    """Record explicit local evaluation files beside the training input hashes."""
    if int(os.environ.get("RANK", "0")) != 0 or not eval_cfgs:
        return
    config = OmegaConf.to_container(eval_cfgs, resolve=True)
    paths = set()

    def collect(value):
        if isinstance(value, Mapping):
            for key, item in value.items():
                if key in {
                    "edit_data_path",
                    "eval_data_path",
                    "benchmark_data_path",
                    "data_path",
                    "data_files",
                }:
                    collect_paths(item)
                else:
                    collect(item)
        elif isinstance(value, list):
            for item in value:
                collect(item)

    def collect_paths(value):
        if isinstance(value, str) and value:
            paths.add(value)
        elif isinstance(value, Mapping):
            for item in value.values():
                collect_paths(item)
        elif isinstance(value, list):
            for item in value:
                collect_paths(item)

    collect(config)
    manifest_path = output_dir / "input_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    records = []
    for raw in sorted(paths):
        path = Path(raw).expanduser().resolve()
        records.append(
            {
                "path": str(path),
                "sha256": file_sha256(path) if path.is_file() else None,
            }
        )
    manifest["evaluation_files"] = records
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _require_successful_edit_execution(
    summary: Mapping[str, Any], output_dir: Path, started_at: float
) -> None:
    """Reject an update failure before model saving or evaluation.

    Editor ``success`` means that update execution completed; it is distinct
    from evaluator efficacy. A failed update must never produce a successful
    run trace or an apparently valid edited checkpoint.
    """

    if summary.get("success") is True:
        return
    _finish_edit_run_trace(output_dir, started_at, status="failed")
    raise RuntimeError(
        "Knowledge edit execution failed; diagnostic artifacts were preserved "
        "and run_trace.status was set to failed. The edited model was not saved "
        "or evaluated."
    )
