"""Offline dataset, local file and forget/retain checks."""

from __future__ import annotations

import glob
from pathlib import Path

from know_surgery.edit_data import file_sha256, read_records, validate_scope_sidecar
from know_surgery.zsre_audit import audit_dataset

from .common import FILE_KEYS, Review, _identity, _path


def inspect_inputs(review: Review):
    """Fingerprint referenced inputs and identify missing local files."""
    config, root, params = review.config, review.root, review.params

    def inspect_files(value, location=(), selected=False, remote=False):
        if isinstance(value, dict):
            for key, item in value.items():
                item_remote = remote
                if key == "hf_args" and isinstance(item, dict):
                    source = str(item.get("path") or "")
                    item_remote = (
                        bool(source)
                        and source
                        not in {
                            "json",
                            "csv",
                            "parquet",
                            "text",
                            "arrow",
                            "imagefolder",
                            "audiofolder",
                            "webdataset",
                        }
                        and not source.startswith(("/", ".", "~"))
                        and not _path(source, root).exists()
                    )
                inspect_files(
                    item,
                    (*location, str(key)),
                    selected or key in FILE_KEYS,
                    item_remote,
                )
        elif isinstance(value, list):
            for index, item in enumerate(value):
                inspect_files(item, (*location, str(index)), selected, remote)
        elif selected and isinstance(value, str) and value and "://" not in value:
            if remote:
                review.issue(
                    "remote_input",
                    ".".join(location),
                    "Remote dataset files are identified by configuration only; pin a revision or use a local snapshot for a reproducible benchmark.",
                    "远程数据文件仅按配置识别，正式基准请固定版本或选择本地快照。",
                    warning=True,
                )
                return
            path = _path(value, root)
            key = ".".join(location)
            if glob.has_magic(str(path)):
                matches = [
                    Path(match)
                    for match in sorted(glob.glob(str(path)))
                    if Path(match).is_file()
                ]
                if not matches:
                    review.issue(
                        "input_missing",
                        key,
                        f"No files match {path}",
                        f"没有文件匹配：{path}",
                    )
                for match in matches:
                    review.inputs[str(match)] = _identity(match)
                return
            if not path.exists():
                if location[-1] == "projection_path":
                    review.issue(
                        "projection_to_build",
                        key,
                        "Projection will be computed from the reviewed statistics corpus; budget this work before execution.",
                        "投影矩阵将由已检查的统计语料计算，请将这部分计入运行预算。",
                        warning=True,
                    )
                else:
                    review.issue(
                        "input_missing",
                        key,
                        f"Local input is missing: {path}. Select an existing file.",
                        f"本地输入不存在：{path}。请指定已有文件。",
                    )
            elif path.is_file():
                review.inputs[str(path)] = _identity(path)
            else:
                for child in sorted(path.rglob("*")):
                    if child.is_file() and child.suffix in {
                        ".json",
                        ".pt",
                        ".bin",
                        ".safetensors",
                        ".model",
                        ".arrow",
                        ".parquet",
                        ".jsonl",
                    }:
                        review.inputs[str(child)] = _identity(child)

    inspect_files(config.get("data", {}), ("data",))
    inspect_files(config.get("eval", {}), ("eval",))
    inspect_files(params, ("trainer", "method_args"))


def inspect_datasets(review: Review):
    """Read local records and audit the case contract used by each dataset."""
    config, root, method = review.config, review.root, review.method
    datasets = []
    for role, group in config.get("data", {}).items():
        if not isinstance(group, dict):
            continue
        for name, node in group.items():
            if not isinstance(node, dict) or not node.get("handler"):
                continue
            args = node.get("args") or {}
            value = args.get("data_path")
            if not value or not _path(value, root).is_file():
                continue
            key = f"data.{role}.{name}.args.data_path"
            path = _path(value, root)
            if path.suffix not in {".json", ".jsonl"}:
                continue
            try:
                if node["handler"] == "ZSREDataset":
                    audit = audit_dataset(
                        path,
                        args.get("expected_num_samples"),
                        args.get("expected_sha256"),
                    )
                    for message in audit["errors"]:
                        review.issue(
                            "dataset_contract",
                            key,
                            message,
                            "数据不符合当前实验约定：" + message,
                        )
                    for message in audit["warnings"]:
                        review.issue(
                            "dataset_coverage",
                            key,
                            message,
                            "请核对数据覆盖情况：" + message,
                            warning=True,
                        )
                    datasets.append(
                        {
                            k: v
                            for k, v in audit.items()
                            if k not in {"case_identities", "errors", "warnings"}
                        }
                        | {
                            "key": key,
                            "split": args.get("split"),
                            "count_kind": "edit_cases",
                        }
                    )
                    if (
                        method == "WISEMergeEditor"
                        and not all(
                            row.get("scope_training_negatives")
                            for row in read_records(path)
                        )
                        and not args.get("scope_training_path")
                    ):
                        review.issue(
                            "wise_negatives_missing",
                            key,
                            "WISE needs disjoint scope-training negatives. Supply a reviewed scope_training_path sidecar.",
                            "WISE 缺少独立训练负例，请提供并检查 scope_training_path 辅助文件。",
                        )
                    if args.get("scope_training_path"):
                        validate_scope_sidecar(
                            read_records(path),
                            read_records(_path(args["scope_training_path"], root)),
                        )
                else:
                    datasets.append(
                        {
                            "key": key,
                            "path": str(path),
                            "count": len(read_records(path)),
                            "count_kind": "source_records",
                            "sha256": file_sha256(path),
                            "split": args.get("split"),
                        }
                    )
            except (OSError, ValueError, TypeError) as exc:
                review.issue(
                    "dataset_unreadable", key, str(exc), "数据解析失败：" + str(exc)
                )
    return datasets


def inspect_roles(review: Review):
    """Check forget and retain question overlap for local unlearning inputs."""
    config, root = review.config, review.root
    role_audit = None
    if config.get("operation", config.get("mode")) in {"unlearning", "unlearn"}:
        from know_surgery.unlearning_roles import inspect_local_roles

        try:
            role_audit = inspect_local_roles(config.get("data") or {}, root)
            if role_audit and role_audit["disjoint"] is False:
                review.issue(
                    "role_conflict",
                    "data",
                    "Forget and retain inputs share questions. Review the listed source rows before updating.",
                    "遗忘与保持数据包含相同问题，请在更新前核对所列源记录。",
                )
        except (ValueError, KeyError, OSError, TypeError) as exc:
            review.issue(
                "role_audit_failed", "data", str(exc), "无法核对角色数据：" + str(exc)
            )
    return role_audit
