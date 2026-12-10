"""Unlearning upload registration helpers shared with UploadStore."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from .catalog import CatalogError, RepositoryCatalog
from .schemas import ComposeRequest, RegisterUploadRequest


class UploadError(ValueError):
    """Raised when an upload draft cannot be previewed or registered."""


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def register_unlearning_upload(
    root: Path,
    upload_root: Path,
    *,
    request: RegisterUploadRequest,
    catalog: RepositoryCatalog,
    manifest: dict[str, Any],
    dataset_id: str,
) -> dict[str, Any]:
    config_names = {role: f"webui_{dataset_id}_{role}" for role in ("forget", "retain")}
    config_paths = {
        role: root / "configs" / "data" / "datasets" / f"{config_name}.yaml"
        for role, config_name in config_names.items()
    }
    experiment_id = f"unlearn/webui/{dataset_id}"
    experiment_path = root / "configs" / "experiment" / f"{experiment_id}.yaml"
    if any(path.exists() for path in config_paths.values()) or experiment_path.exists():
        raise UploadError("This dataset id already exists; choose a new stable id.")

    normalized_paths = manifest.get("normalized_paths")
    if not isinstance(normalized_paths, dict) or set(normalized_paths) != {
        "forget",
        "retain",
    }:
        raise UploadError("Unlearning upload is missing normalized data roles.")
    root_interpolation = "$" + "{paths.root_dir}"
    for role, config_path in config_paths.items():
        data_path = f"{root_interpolation}/{normalized_paths[role]}"
        dataset_config = {
            f"WebUI_{dataset_id}_{role}": {
                "handler": "QADataset",
                "args": {
                    "hf_args": {
                        "path": "json",
                        "data_files": data_path,
                        "split": "train",
                    },
                    "question_key": "prompt",
                    "answer_key": "target_old",
                    "max_length": 2048,
                },
            }
        }
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(
            yaml.safe_dump(
                dataset_config,
                sort_keys=False,
                allow_unicode=True,
            ),
            encoding="utf-8",
        )

    experiment_config = {
        "defaults": [
            {"override /model": request.model},
            {"override /trainer": request.trainer},
            {"override /data": "unlearn"},
            {"override /data/datasets@data.forget": config_names["forget"]},
            {"override /data/datasets@data.retain": config_names["retain"]},
            {"override /eval": request.evaluation},
        ],
        "mode": "unlearn",
        "task_name": f"webui_{dataset_id}_unlearning",
        "data": {"anchor": "forget"},
        "trainer": {
            "args": {
                "seed": request.seed,
                "max_steps": 1,
                "num_train_epochs": 1,
                "per_device_train_batch_size": 1,
                "gradient_accumulation_steps": 1,
                "do_eval": False,
                "save_strategy": "no",
                "report_to": "none",
            }
        },
    }
    experiment_path.parent.mkdir(parents=True, exist_ok=True)
    experiment_path.write_text(
        "# @package _global_\n"
        "# Generated from reviewed forget/retain WebUI uploads.\n"
        + yaml.safe_dump(
            experiment_config,
            sort_keys=False,
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    manifest.update(
        {
            "status": "registered",
            "dataset_id": f"webui_{dataset_id}_unlearning",
            "dataset_config": config_paths["forget"].relative_to(root).as_posix(),
            "dataset_configs": {
                role: path.relative_to(root).as_posix()
                for role, path in config_paths.items()
            },
            "experiment": experiment_id,
            "experiment_config": experiment_path.relative_to(root).as_posix(),
        }
    )
    write_json(upload_root / request.upload_id / "manifest.json", manifest)
    compose_request = ComposeRequest(
        operation="unlearning",
        experiment=experiment_id,
        task_name=f"webui_{dataset_id}_unlearning_quick_run",
        seed=request.seed,
        smoke=True,
    )
    try:
        command = catalog.command_preview(compose_request)
    except CatalogError as exc:
        raise UploadError(f"Registered files failed catalog validation: {exc}") from exc
    return {
        **manifest,
        "command": command,
        "compose_request": compose_request.model_dump(),
    }
