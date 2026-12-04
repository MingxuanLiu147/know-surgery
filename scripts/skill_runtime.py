#!/usr/bin/env python3
"""Deterministic thin runtime shared by the repository Agent Skills."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any
from urllib.parse import quote

import yaml


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from know_surgery.skills import planning  # noqa: E402
from know_surgery.skills.io import (  # noqa: E402
    _records,
    _read_json,
    _utc,
    _write_json,
    config_path,
    input_path,
)
from know_surgery.skills.planning import (  # noqa: E402
    OPERATIONS,
    _task_name,
    KNOWN_METHODS as KNOWN_METHODS,
    LONG_TEXT_MARKERS as LONG_TEXT_MARKERS,
    _operation_from_intent as _operation_from_intent,
    _model_from_intent as _model_from_intent,
    _is_long_text as _is_long_text,
    _dataset_from_intent as _dataset_from_intent,
    _methods_from_intent as _methods_from_intent,
    _num_cases as _num_cases,
    _experiments as _experiments,
    _bind_plan_cases as _bind_plan_cases,
)
from know_surgery.skills.evidence import (  # noqa: E402
    _has_smoke_evidence,
    _summary_payload,
    unique_run_inputs,
    EVIDENCE_LEVELS as EVIDENCE_LEVELS,
    _summary_paths as _summary_paths,
    _edit_metric_observations as _edit_metric_observations,
)


def _path(raw):
    return input_path(raw, ROOT)


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    """Build an operation plan against this skill runtime's source workbench."""
    return planning.build_plan(args, root=ROOT)


def _run(
    argv: list[str], *, timeout: int, env: dict[str, str] | None = None
) -> dict[str, Any]:
    started = _utc()
    try:
        proc = subprocess.run(
            argv,
            cwd=ROOT,
            env={**os.environ, **(env or {})},
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            check=False,
        )
    except OSError as exc:
        proc = subprocess.CompletedProcess(argv, 127, stdout="", stderr=str(exc))
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout or ""
        stderr = exc.stderr or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode(errors="replace")
        if isinstance(stderr, bytes):
            stderr = stderr.decode(errors="replace")
        proc = subprocess.CompletedProcess(
            argv, 124, stdout=stdout, stderr=f"{stderr}\nTimed out after {timeout}s."
        )
    return {
        "started_at": started,
        "finished_at": _utc(),
        "argv": argv,
        "command": shlex.join(argv),
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "status": "passed" if proc.returncode == 0 else "failed",
    }


def cmd_plan(args: argparse.Namespace) -> int:
    output = _write_json(_path(args.output), build_plan(args))
    print(output)
    return 0


def cmd_environment(args: argparse.Namespace) -> int:
    packages = {}
    for name in (
        "torch",
        "transformers",
        "accelerate",
        "hydra",
        "peft",
        "fastapi",
    ):
        try:
            module = __import__(name)
            packages[name] = getattr(module, "__version__", "installed")
        except Exception as exc:  # pragma: no cover - environment dependent
            packages[name] = f"unavailable: {exc}"
    gpu = _run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,memory.used,memory.free",
            "--format=csv,noheader",
        ],
        timeout=20,
    )
    cache_paths = getattr(args, "model_cache", [])
    if not cache_paths:
        cache_home = Path(os.getenv("XDG_CACHE_HOME", str(Path.home() / ".cache")))
        hf_home = Path(os.getenv("HF_HOME", str(cache_home / "huggingface")))
        cache_paths = [os.getenv("HF_HUB_CACHE", str(hf_home / "hub"))]
    payload = {
        "generated_at": _utc(),
        "python": sys.version,
        "python_executable": sys.executable,
        "packages": packages,
        "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
        "gpu_query": {k: gpu[k] for k in ("status", "returncode", "stdout", "stderr")},
        "model_caches": [
            {"path": str(path), "exists": path.is_dir()}
            for path in (Path(raw).expanduser() for raw in cache_paths)
        ],
        "evidence_level": "local_validation",
    }
    output = _write_json(_path(args.output), payload)
    print(output)
    return 0


def _yaml_count(path: Path) -> int:
    return (
        sum(1 for item in path.rglob("*.yaml") if item.is_file())
        if path.exists()
        else 0
    )


def cmd_inspect(args: argparse.Namespace) -> int:
    recipes_file = ROOT / "configs/extensions/recipes.yaml"
    recipes = (
        yaml.safe_load(recipes_file.read_text(encoding="utf-8"))
        if recipes_file.exists()
        else {"recipes": []}
    )
    inventory = {
        "generated_at": _utc(),
        "entrypoint": "src/surgery.py",
        "operations": sorted(OPERATIONS),
        "counts": {
            "models": _yaml_count(ROOT / "configs/model"),
            "trainers": _yaml_count(ROOT / "configs/trainer"),
            "datasets": _yaml_count(ROOT / "configs/data/datasets"),
            "evaluations": _yaml_count(ROOT / "configs/eval"),
            "recipes": len(recipes.get("recipes", [])),
            "skills": len(
                [
                    p
                    for p in (ROOT / ".claude/skills").iterdir()
                    if (p / "SKILL.md").is_file()
                ]
            ),
        },
        "recipes": [
            {
                k: item.get(k)
                for k in (
                    "id",
                    "operation",
                    "experiment",
                    "model",
                    "method",
                    "datasets",
                    "evaluation",
                    "knowledge_types",
                )
            }
            for item in recipes.get("recipes", [])
        ],
        "registry": {
            area: sorted(
                path.relative_to(ROOT / "configs" / folder).with_suffix("").as_posix()
                for path in (ROOT / "configs" / folder).rglob("*.yaml")
            )
            for area, folder in {
                "model_ids": "model",
                "dataset_ids": "data/datasets",
                "trainer_ids": "trainer",
            }.items()
        },
        "evidence_level": "configured",
        "limitations": ["Inventory lists configurations and registered components."],
    }
    output = _write_json(_path(args.output), inventory)
    print(output)
    return 0


def cmd_normalize(args: argparse.Namespace) -> int:
    from know_surgery.data_contract import normalize_record

    operation = args.operation
    source = _path(args.input)
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    accepted, rejected = [], []
    first_row_by_id = {}
    duplicate_id_rows = {}
    for index, record in enumerate(_records(source)):
        try:
            normalized = normalize_record(
                record,
                operation,
                knowledge_type=args.knowledge_type,
                index=index,
                role=getattr(args, "role", None),
            )
            normalized["import_provenance"] = {
                "filename": source.name,
                "sha256": source_hash,
                "row": index,
            }
            record_id = normalized["id"]
            if record_id in first_row_by_id:
                if record_id not in duplicate_id_rows:
                    duplicate_id_rows[record_id] = [first_row_by_id[record_id]]
                duplicate_id_rows[record_id].append(index)
            else:
                first_row_by_id[record_id] = index
            accepted.append(normalized)
        except (ValueError, TypeError) as exc:
            rejected.append({"index": index, "error": str(exc), "record": record})
    output = _path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in accepted),
        encoding="utf-8",
    )
    _write_json(output.with_suffix(".rejected.json"), rejected)
    _write_json(
        output.with_suffix(".manifest.json"),
        {
            "operation": operation,
            "accepted": len(accepted),
            "unique_id_count": len(first_row_by_id),
            "duplicate_id_rows": duplicate_id_rows,
            "rejected": len(rejected),
            "source": source.name,
            "source_sha256": source_hash,
            "semantic_chunking": False,
        },
    )
    print(output)
    return 0 if accepted and not rejected else 2


def cmd_build_cases(args: argparse.Namespace) -> int:
    from know_surgery.data_contract import build_cases

    source = _path(args.input)
    cases, manifest = build_cases(_records(source), args.operation)
    output = _path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in cases),
        encoding="utf-8",
    )
    manifest.update(
        operation=args.operation,
        source=source.name,
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        created_at=_utc(),
    )
    if args.operation == "unlearning":
        for role in ("forget", "retain"):
            path = output.with_name(output.stem + f".{role}.jsonl")
            path.write_text(
                "".join(
                    json.dumps(item, ensure_ascii=False) + "\n"
                    for item in cases
                    if item["dataset_role"] == role
                ),
                encoding="utf-8",
            )
    _write_json(output.with_suffix(".manifest.json"), manifest)
    print(output)
    return 0


def _encode_hydra_override(value: Any, *, nested: bool = False) -> str:
    """Serialize typed plan values using Hydra's unquoted mapping-key syntax."""
    if isinstance(value, dict):
        entries = []
        for key, item in value.items():
            if not isinstance(key, str) or not re.fullmatch(
                r"[A-Za-z_][A-Za-z0-9_./@-]*", key
            ):
                raise ValueError(f"Invalid nested override key: {key}")
            entries.append(f"{key}: {_encode_hydra_override(item, nested=True)}")
        return "{" + ", ".join(entries) + "}"
    if isinstance(value, list):
        return (
            "["
            + ", ".join(_encode_hydra_override(item, nested=True) for item in value)
            + "]"
        )
    if isinstance(value, str):
        if "${" in value or any(ord(char) < 32 for char in value):
            raise ValueError("Unsafe override value")
        # Top-level strings may intentionally contain Hydra list/group syntax.
        if nested:
            from hydra.core.override_parser.types import Quote, QuotedString

            return QuotedString(value, Quote.double).with_quotes()
        return value
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _plan_command(plan: dict[str, Any], method: str, *, preview: bool) -> list[str]:
    from know_surgery.resources import reference_trainer_for_experiment

    operation = plan["operation"]
    modality = plan.get("modality", "text")
    if modality not in {"text", "multimodal"}:
        raise ValueError("Unsupported plan modality.")
    if operation not in OPERATIONS or method not in plan["methods"]:
        raise ValueError("Operation/method is outside the reviewed plan.")
    trainer = (
        "inject/" if operation == "inject" else "edit/" if operation == "edit" else ""
    ) + method
    trainer = reference_trainer_for_experiment(
        plan.get("experiments", {}).get(method), trainer
    )
    for kind, value in (
        ("model", plan["model_id"]),
        ("trainer", trainer),
        ("data/datasets", plan["dataset_id"]),
    ):
        config_path(ROOT, kind, value)
    command = [
        sys.executable,
        "src/surgery.py",
        "--config-name=surgery.yaml",
        f"operation={operation}",
        f"modality={modality}",
    ]
    experiment = plan.get("experiments", {}).get(method)
    if experiment:
        command.append(f"experiment={experiment}")
    command.extend([f"model={plan['model_id']}", f"trainer={trainer}"])
    inputs = plan.get("inputs")
    if inputs:
        if experiment:
            from surgery import _compose_config

            recipe, _ = _compose_config(
                [
                    f"operation={operation}",
                    f"modality={modality}",
                    f"experiment={experiment}",
                ]
            )
            edit_datasets = recipe.get("data", {}).get("edit", {})
            if any(
                dataset.get("args", {}).get("expected_sha256")
                for dataset in edit_datasets.values()
            ):
                raise ValueError(
                    "This experiment pins a benchmark snapshot and cannot be combined "
                    "with bound custom cases. Use the benchmark data_path override or "
                    "select a custom-data experiment. / 固定基准配置不能混入自定义样本。"
                )
        roles = (
            {"forget", "retain"}
            if operation == "unlearning"
            else {"edit"}
            if operation == "edit"
            else {"train"}
        )
        if set(inputs) != roles:
            raise ValueError("Bound input roles do not match the operation.")
        for role, binding in inputs.items():
            path = _path(binding["path"])
            if (
                not path.is_file()
                or hashlib.sha256(path.read_bytes()).hexdigest() != binding["sha256"]
            ):
                raise ValueError(f"Bound {role} cases changed since planning.")
            if (
                len(_records(path)) != binding["records"]
                or binding["records"] < plan["num_cases"]
            ):
                raise ValueError(f"Bound {role} sample count does not match the plan.")
            if modality == "multimodal":
                if operation != "inject":
                    raise ValueError(
                        "Custom multimodal cases currently support injection only."
                    )
                command.extend(
                    [
                        "data/datasets@data=Canonical_MM_inject",
                        f"data.train_path={json.dumps(str(path), ensure_ascii=False)}",
                    ]
                )
            else:
                dataset = "Canonical_inject" if role == "train" else f"Canonical_{role}"
                command.append(f"data/datasets@data.{role}={dataset}")
                field = "data_path" if role == "edit" else "hf_args.data_files"
                command.append(
                    f"data.{role}.{dataset}.args.{field}={json.dumps(str(path), ensure_ascii=False)}"
                )
    elif operation in {"edit", "inject"}:
        role = "edit" if operation == "edit" else "train"
        package = (
            "data"
            if modality == "multimodal" and operation == "inject"
            else f"data.{role}"
        )
        command.append(f"data/datasets@{package}={plan['dataset_id']}")
    elif not experiment:
        if not plan.get("overrides", {}).get("data/datasets@data.retain"):
            raise ValueError(
                "Unlearning without an exact recipe requires an explicit retain dataset override."
            )
        command.append(f"data/datasets@data.forget={plan['dataset_id']}")
    task_prefix = "++" if modality == "multimodal" and operation == "unlearning" else ""
    command.append(f"{task_prefix}task_name={_task_name(plan, method)}")
    if operation == "edit":
        command.append(f"max_edits={plan['num_cases']}")
    elif modality == "multimodal":
        command.append(f"data.max_samples={plan['num_cases']}")
        if operation == "unlearning":
            command.append(f"++output_dir=saves/unlearning/{_task_name(plan, method)}")
    else:
        command.append(f"++max_train_samples={plan['num_cases']}")
    for key, value in plan.get("overrides", {}).items():
        if key == "task_name":
            continue
        if inputs and key.lstrip("+").startswith("data"):
            if (
                modality == "multimodal"
                and operation == "inject"
                and key.lstrip("+") == "data.retain_path"
            ):
                if value is not None:
                    retain_path = _path(value)
                    if not retain_path.is_file():
                        raise ValueError("Retain probe file does not exist.")
                    value = json.dumps(str(retain_path.resolve()), ensure_ascii=False)
            else:
                raise ValueError("Data overrides conflict with bound input cases.")
        if not re.fullmatch(r"[+]{0,2}[A-Za-z_][A-Za-z0-9_./@-]*", key):
            raise ValueError(f"Invalid override key: {key}")
        if key.lstrip("+") in {
            "operation",
            "modality",
            "model",
            "trainer",
            "experiment",
            "max_edits",
            "max_train_samples",
        }:
            raise ValueError(f"Override conflicts with typed plan: {key}")
        if isinstance(value, str) and (
            "${" in value or any(ord(c) < 32 for c in value)
        ):
            raise ValueError(f"Unsafe override value for {key}")
        encoded = _encode_hydra_override(value)
        command.append(f"{key}={encoded}")
    if inputs and modality == "text":
        from surgery import _compose_config

        # A recipe may customize its original dataset outside the defaults list.
        # Switching the dataset group leaves those fields behind. Bound custom
        # inputs must load only their canonical adapter, while retaining the
        # recipe's model, method and evaluation settings.
        bound_config, _ = _compose_config(command[2:])
        for role in inputs:
            selected = "Canonical_inject" if role == "train" else f"Canonical_{role}"
            for dataset_name in bound_config.get("data", {}).get(role, {}):
                if dataset_name != selected:
                    command.append(f"~data.{role}.{dataset_name}")
    if preview:
        command.extend(["--cfg", "job"])
    return command


def _reviewed_plan_command(plan, method, args, *, smoke=False):
    """Forward only an explicitly supplied review; previews never grant consent."""
    preflight = getattr(args, "preflight", False)
    if preflight and args.execute:
        raise ValueError("Choose either --preflight or --execute.")
    command = _plan_command(plan, method, preview=not (args.execute or preflight))
    if smoke and plan["operation"] in {"unlearning", "inject"}:
        smoke_settings = {"max_steps": 1, "warmup_steps": 0, "warmup_ratio": 0.0}
        keys = {f"trainer.args.{name}" for name in smoke_settings}
        command = [
            arg for arg in command if arg.partition("=")[0].lstrip("+") not in keys
        ]
        command.extend(
            f"++trainer.args.{name}={value}" for name, value in smoke_settings.items()
        )
    if preflight:
        command.append("--preflight")
    reviews = {}
    for item in getattr(args, "reviewed_config", None) or []:
        name, separator, digest = item.partition("=")
        if (
            not separator
            or name not in plan["methods"]
            or not re.fullmatch(r"[0-9a-f]{64}", digest)
        ):
            raise ValueError(
                "Use --reviewed-config METHOD=HASH for a method in this plan."
            )
        if name in reviews:
            raise ValueError(f"Duplicate configuration review for {name}")
        reviews[name] = digest
    if args.execute:
        if method not in reviews:
            raise ValueError(
                "Review --preflight output, then supply --reviewed-config METHOD=HASH. / 请先检查并确认层数、参数和数据。"
            )
        command.extend(["--reviewed-config", reviews[method]])
    return command


def cmd_run_operation(args: argparse.Namespace) -> int:
    plan = _read_json(_path(args.plan))
    if plan.get("operation") != args.operation:
        raise ValueError(
            f"Plan operation {plan.get('operation')} does not match {args.operation}"
        )
    methods = [args.method] if args.method else list(plan["methods"])
    results = []
    for method in methods:
        command = _reviewed_plan_command(plan, method, args)
        result = _run(
            command,
            timeout=args.timeout,
            env={"CUDA_VISIBLE_DEVICES": args.cuda} if args.cuda else None,
        )
        result["method"] = method
        result["evidence_level"] = (
            "local_validation"
            if args.execute and result["returncode"] == 0
            else "configured"
            if result["returncode"] == 0
            else "planned"
        )
        results.append(result)
    output = _write_json(
        _path(args.output),
        {
            "operation": args.operation,
            "execute": args.execute,
            "results": results,
            "created_at": _utc(),
        },
    )
    print(output)
    return 0 if all(item["returncode"] == 0 for item in results) else 1


def _run_artifact_candidates(
    operation: str, task_name: str, *, output_dir: str | None = None
) -> list[Path]:
    if output_dir is not None:
        explicit = _path(output_dir)
        return [explicit] if explicit.is_dir() else []
    roots = [ROOT / "saves" / operation]
    if operation == "unlearning":
        roots.append(ROOT / "saves" / "unlearn")
    candidates: list[Path] = []
    for root in roots:
        if root.exists():
            candidates.extend(path for path in root.rglob(task_name) if path.is_dir())
    return sorted(set(candidates))


def _evaluate_unlearning_smoke(
    run_dir: Path, *, num_cases: int, timeout: int, cuda: str | None
) -> dict[str, Any]:
    """Evaluate real bounded forget/retain NLL when a training-only recipe is used."""
    from omegaconf import OmegaConf
    from know_surgery.data_contract import normalize_record

    # Resolve only the nodes used below. Hydra's runtime resolver is no longer
    # registered in this standalone process; unrelated paths.work_dir must not
    # make an otherwise reproducible local evaluation fail.
    cfg = OmegaConf.load(run_dir / "resolved_config.yaml")
    inputs = {}
    for role in ("forget", "retain"):
        datasets = cfg["data"][role]
        if len(datasets) != 1:
            raise ValueError(
                "Evaluation requires one explicit dataset for each forget/retain role."
            )
        dataset_args = next(iter(datasets.values()))["args"]
        files = dataset_args.get("hf_args", {}).get("data_files")
        if not isinstance(files, str) or not _path(files).is_file():
            raise ValueError(
                "Bounded unlearning evaluation requires local forget/retain files; supply --cases."
            )
        rows = _records(_path(files))[:num_cases]
        normalized = []
        for index, row in enumerate(rows):
            adapted = {
                **row,
                "prompt": row[dataset_args.get("question_key", "question")],
                "target_old": row[dataset_args.get("answer_key", "answer")],
            }
            case = normalize_record(adapted, "unlearning", index=index, role=role)
            normalized.append(
                {**case, "question": case["prompt"], "answer": case["target_old"]}
            )
        inputs[role] = _write_json(run_dir / f"smoke_{role}_inputs.json", normalized)
    model_ref = str(cfg["model"]["model_args"]["pretrained_model_name_or_path"])
    if not Path(model_ref).is_dir():
        from huggingface_hub import snapshot_download

        model_ref = snapshot_download(repo_id=model_ref, local_files_only=True)
    command = [
        sys.executable,
        "scripts/evaluate_unlearning_local.py",
        "--base-model",
        model_ref,
        "--edited-model",
        str(run_dir),
        "--forget-data",
        str(inputs["forget"]),
        "--retain-data",
        str(inputs["retain"]),
        "--output",
        str(run_dir / "unlearning_metrics.json"),
        "--max-length",
        "128",
    ]
    return _run(
        command, timeout=timeout, env={"CUDA_VISIBLE_DEVICES": cuda} if cuda else None
    )


def cmd_smoke(args: argparse.Namespace) -> int:
    source = _read_json(_path(args.plan))
    plan = dict(source)
    plan["num_cases"] = min(2, int(source["num_cases"]))
    methods = [args.method] if args.method else list(plan["methods"])
    results = []
    for method in methods:
        command = _reviewed_plan_command(plan, method, args, smoke=True)
        result = _run(
            command,
            timeout=args.timeout,
            env={"CUDA_VISIBLE_DEVICES": args.cuda} if args.cuda else None,
        )
        overrides = {
            key.lstrip("+"): value for key, value in plan.get("overrides", {}).items()
        }
        output_keys = (
            ("output_dir", "trainer.args.output_dir", "paths.output_dir")
            if plan.get("modality") == "multimodal"
            else ("trainer.args.output_dir", "paths.output_dir", "output_dir")
        )
        output_dir = next(
            (overrides[key] for key in output_keys if key in overrides),
            None,
        )
        run_dirs = _run_artifact_candidates(
            plan["operation"], _task_name(plan, method), output_dir=output_dir
        )
        if (
            args.execute
            and result["returncode"] == 0
            and plan["operation"] == "unlearning"
            and plan.get("modality", "text") == "text"
        ):
            for run_dir in run_dirs:
                if (
                    not list(run_dir.glob("*_SUMMARY.json"))
                    and not (run_dir / "unlearning_metrics.json").is_file()
                ):
                    try:
                        evaluation = _evaluate_unlearning_smoke(
                            run_dir,
                            num_cases=plan["num_cases"],
                            timeout=args.timeout,
                            cuda=args.cuda,
                        )
                    except Exception as exc:
                        evaluation = {
                            "returncode": 2,
                            "status": "failed",
                            "error": str(exc),
                        }
                    result["evaluation"] = evaluation
                    if evaluation["returncode"] != 0:
                        result.update(
                            returncode=evaluation["returncode"], status="failed"
                        )
        verified = result["returncode"] == 0 and any(
            _has_smoke_evidence(
                path,
                started_at=result["started_at"],
                expected_count=plan["num_cases"]
                if plan["operation"] == "edit"
                else None,
            )
            for path in run_dirs
        )
        result.update(
            {
                "method": method,
                "num_cases": plan["num_cases"],
                "run_dirs": [str(path) for path in run_dirs],
                "evidence_level": (
                    "verified_smoke"
                    if args.execute and verified
                    else "local_validation"
                    if args.execute and result["returncode"] == 0
                    else "configured"
                    if result["returncode"] == 0
                    else "planned"
                ),
            }
        )
        results.append(result)
    output = _write_json(
        _path(args.output),
        {
            "operation": plan["operation"],
            "execute": args.execute,
            "bounded_num_cases": plan["num_cases"],
            "results": results,
            "created_at": _utc(),
        },
    )
    print(output)
    return 0 if all(item["returncode"] == 0 for item in results) else 1


def _run_inputs(paths: list[str]) -> list[Path]:
    return unique_run_inputs(_path(raw) for raw in paths)


def _load_run_summaries(paths):
    return [_summary_payload(path) for path in _run_inputs(paths)]


def cmd_aggregate(args: argparse.Namespace) -> int:
    runs = _load_run_summaries(args.run_dirs)
    output = _write_json(
        _path(args.output),
        {"generated_at": _utc(), "runs": runs, "missing_metrics_are_null": True},
    )
    print(output)
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    runs = _load_run_summaries(args.run_dirs)
    keys = sorted(set().union(*(run["metrics"].keys() for run in runs)))
    rows = [
        {
            "run_dir": run["run_dir"],
            "method": run["trace"].get("method"),
            "evidence_level": run["evidence_level"],
            "metric_details": run["metric_details"],
            **{key: run["metrics"].get(key) for key in keys},
        }
        for run in runs
    ]
    fairness_fields = (
        "operation",
        "model_id",
        "model_revision",
        "dataset_id",
        "dataset_revision",
        "data_hashes",
        "scope",
        "protocol",
        "evidence_level",
        "complete_benchmark",
        "request_count",
        "seed",
        "gpu_name",
    )
    fairness: dict[str, dict[str, Any]] = {}
    for field in fairness_fields:
        values = [run["fairness"].get(field) for run in runs]
        fairness[field] = {
            "values": values,
            "known": all(value not in (None, "", [], {}) for value in values),
            "equal": len({json.dumps(value, sort_keys=True) for value in values}) == 1,
        }
    common = set.intersection(*(set(run["metrics"]) for run in runs)) if runs else set()
    common.discard("runtime_seconds")
    fairness_ok = all(item["known"] and item["equal"] for item in fairness.values())
    runs_ok = len(runs) >= 2 and all(
        run["trace"].get("status") in {"success", "completed"}
        and run["update_evidence"]
        for run in runs
    )
    alignment = {}
    comparable_metrics = []
    for key in sorted(common):
        contexts = [
            {
                field: run["metric_details"].get(key, {}).get(field)
                for field in (
                    "protocol_version",
                    "scoring",
                    "measurement_kind",
                    "unit",
                    "denominator",
                    "phase",
                    "per_example_count",
                    "evaluated_cases",
                )
            }
            for run in runs
        ]
        protocol_known = all(
            row["protocol_version"] not in (None, "")
            and row["scoring"] not in (None, "")
            for row in contexts
        )
        denominators_known = all(
            type(row["denominator"]) in (int, float)
            and math.isfinite(row["denominator"])
            and row["denominator"] > 0
            for row in contexts
        )
        finite = all(
            type(run["metrics"].get(key)) in (int, float)
            and math.isfinite(run["metrics"][key])
            for run in runs
        )
        post = all(
            str(row["phase"]).lower()
            in {
                "post",
                "post_edit",
                "post_update",
                "post_train",
                "after_update",
                "after_edit",
            }
            for row in contexts
        )
        equal = len({json.dumps(row, sort_keys=True) for row in contexts}) == 1
        metric_name = runs[0]["metric_details"].get(key, {}).get("metric_name", "")
        is_count = bool(
            re.search(
                r"(?:^|_)(?:count|counts|samples|examples|cases|edits|tokens|records|steps|numerator|denominator)$|^(?:num|n|total)_",
                metric_name,
            )
        )
        eligible = (
            protocol_known
            and denominators_known
            and finite
            and post
            and equal
            and not is_count
        )
        alignment[key] = {
            "values": contexts,
            "known": protocol_known,
            "equal": equal,
            "denominators_known": denominators_known,
            "finite": finite,
            "post_update": post,
            "is_count": is_count,
            "comparable": bool(eligible and fairness_ok and runs_ok),
        }
        if alignment[key]["comparable"]:
            comparable_metrics.append(key)
    result_metrics = [key for key, item in alignment.items() if not item["is_count"]]
    comparable = bool(result_metrics) and all(
        alignment[key]["comparable"] for key in result_metrics
    )
    partially_comparable = bool(comparable_metrics) and not comparable
    output = _write_json(
        _path(args.output),
        {
            "generated_at": _utc(),
            "comparable": comparable,
            "partially_comparable": partially_comparable,
            "fairness": fairness,
            "metric_alignment": alignment,
            "comparable_metrics": comparable_metrics,
            "metric_keys": keys,
            "rows": rows,
            "limitations": (
                []
                if comparable
                else [
                    (
                        "Only metrics listed in comparable_metrics passed; the full table is not comparable."
                        if partially_comparable
                        else "Runs are not ranked: verified updates, finite post-update metrics, known matching identities, denominators and scoring protocols are required."
                    )
                ]
            ),
        },
    )
    print(output)
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    payload = _read_json(_path(args.input))
    json_output = _write_json(_path(args.json_output), payload)
    lines = [
        "# Know-Surgery Auditable Report",
        "",
        f"Generated: {_utc()}",
        "",
        "## Evidence",
        "",
        "```json",
        json.dumps(payload, ensure_ascii=False, indent=2),
        "```",
        "",
        "## Limitations",
        "",
        "- This report preserves the evidence level of its inputs.",
        "- Missing metrics are not replaced with zero.",
    ]
    md = _path(args.markdown_output)
    md.parent.mkdir(parents=True, exist_ok=True)
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(md)
    print(json_output)
    return 0


def cmd_reproduce(args: argparse.Namespace) -> int:
    run_dir = _path(args.run_dir)
    command_file = run_dir / "command.txt"
    if not command_file.exists():
        raise FileNotFoundError(command_file)
    command = command_file.read_text(encoding="utf-8").strip()
    if not command:
        raise ValueError("The run's command.txt is empty")
    payload = {
        "run_dir": str(run_dir),
        "command": command,
        "resolved_config": str(run_dir / "resolved_config.yaml")
        if (run_dir / "resolved_config.yaml").exists()
        else None,
        "environment": str(run_dir / "environment.json")
        if (run_dir / "environment.json").exists()
        else None,
        "checked_at": _utc(),
    }
    output = _write_json(_path(args.output), payload)
    print(output)
    return 0


def cmd_validate_config(args: argparse.Namespace) -> int:
    path = _path(args.path)
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Config must be a mapping")
    output = _write_json(
        _path(args.output),
        {
            "path": str(path),
            "kind": args.kind,
            "keys": sorted(payload),
            "status": "configured",
            "checked_at": _utc(),
        },
    )
    print(output)
    return 0


def cmd_validate_mm(args: argparse.Namespace) -> int:
    from PIL import Image

    source = _path(args.input)
    records = _records(source)
    errors = []
    if not records:
        errors.append({"error": "no records"})
    for index, item in enumerate(records):
        if not isinstance(item, dict):
            errors.append({"index": index, "error": "record must be an object"})
            continue
        images = item.get("images") or (
            [item.get("image")] if item.get("image") else []
        )
        if isinstance(images, str):
            images = [images]
        if not isinstance(images, list):
            errors.append({"index": index, "error": "images must be a path or list"})
            continue
        if not images:
            errors.append({"index": index, "error": "missing image"})
        for raw in images:
            if not isinstance(raw, str) or not raw.strip():
                errors.append(
                    {"index": index, "error": "image path must be nonempty text"}
                )
                continue
            path = Path(raw).expanduser()
            if not path.is_absolute():
                path = source.parent / path
            if not path.is_file():
                errors.append({"index": index, "error": f"image not found: {raw}"})
                continue
            try:
                with Image.open(path) as image:
                    image.verify()
            except (OSError, ValueError) as exc:
                errors.append(
                    {
                        "index": index,
                        "error": f"unreadable image: {raw} ({type(exc).__name__})",
                    }
                )
    output = _write_json(
        _path(args.output),
        {
            "records": len(records),
            "errors": errors,
            "status": "configured" if not errors else "blocked",
        },
    )
    print(output)
    return 0 if not errors else 1


def _sweep_budget(plan, method):
    """Map a shared budget to a method's actual configured iteration limit."""
    if plan["operation"] != "edit":
        return "trainer.args.max_steps", "optimizer_steps_per_run"
    keys = {
        "FT": "num_steps",
        "GRACE": "n_iter",
        "WISE": "n_iter",
        "ROME": "v_num_grad_steps",
        "MEMIT": "v_num_grad_steps",
        "AlphaEdit": "v_num_grad_steps",
    }
    if method in keys:
        return "trainer.method_args." + keys[method], "inner_iterations_per_case"
    if method == "IKE":
        return None, "retrieval_only"
    return None, "method_specific_budget_unmapped"


def _sweep_plan(args, output):
    if args.plan:
        if any(
            [
                args.cases,
                args.operation,
                args.methods,
                args.model_id,
                args.dataset_id,
                args.num_cases,
            ]
        ):
            raise ValueError("Choose a saved --plan or provide direct sweep inputs.")
        plan_path = _path(args.plan)
        plan = _read_json(plan_path)
    else:
        if not all(
            [
                args.operation,
                args.model_id,
                args.dataset_id,
                args.methods,
                args.num_cases,
            ]
        ):
            raise ValueError(
                "Supply --plan or --operation, --model-id, --dataset-id, --methods and --num-cases."
            )
        plan_path = output.with_name(output.stem + ".plan.json")
        plan = build_plan(
            argparse.Namespace(
                **{
                    **vars(args),
                    "intent": f"Prepare a {args.operation} sweep",
                    "output": str(plan_path),
                }
            )
        )
    if args.model_path:
        model_path = _path(args.model_path).resolve(strict=True)
        if not (model_path / "config.json").is_file():
            raise ValueError(
                "--model-path requires a local model snapshot with config.json"
            )
        for component in ("model_args", "tokenizer_args"):
            plan["overrides"][f"model.{component}.pretrained_model_name_or_path"] = (
                json.dumps(str(model_path))
            )
    if not args.plan or args.model_path:
        plan_path = output.with_name(output.stem + ".plan.json")
        _write_json(plan_path, plan)
    return plan, plan_path


def _seeded_commands(plan, seeds):
    methods = list(dict.fromkeys(plan["methods"]))
    overrides = plan.get("overrides", {})
    for method in methods:
        for seed in seeds:
            command = _plan_command(plan, method, preview=False)
            command = [
                arg
                for arg in command
                if arg.partition("=")[0].lstrip("+") != "trainer.args.seed"
            ]
            command.append(f"++trainer.args.seed={seed}")
            for index, argument in enumerate(command):
                key, separator, value = argument.partition("=")
                normalized = key.lstrip("+")
                if separator and (
                    normalized == "task_name" or normalized.endswith("output_dir")
                ):
                    # Includes ++task_name/++output_dir on multimodal routes and
                    # explicit output overrides. Preserve quoted Hydra strings.
                    try:
                        decoded = json.loads(value)
                    except json.JSONDecodeError:
                        decoded = value
                    # Generated task names already contain the method. An explicit
                    # output override can instead be shared by every method.
                    suffix = f"_seed{seed}"
                    if (
                        len(methods) > 1
                        and normalized in {k.lstrip("+") for k in overrides}
                        and key != "task_name"
                    ):
                        suffix = f"_{quote(method, safe='')}{suffix}"
                    command[index] = f"{key}={json.dumps(f'{decoded}{suffix}')}"
            yield method, seed, command


def cmd_sweep(args: argparse.Namespace) -> int:
    from know_surgery.preflight import (
        _plain_config,
        inspect_configuration,
        prepare_config,
    )
    from surgery import _compose_config

    output = _path(args.output)
    seeds = list(dict.fromkeys(int(value) for value in args.seeds.split(",")))
    if getattr(args, "plan", None) and getattr(args, "update_steps", None) is None:
        if any(
            getattr(args, key, None)
            for key in (
                "model_path",
                "cases",
                "operation",
                "methods",
                "num_cases",
                "dataset_id",
                "model_id",
            )
        ):
            raise ValueError(
                "Use explicit --update-steps when verifying an existing plan with --model-path; direct input options require a new plan."
            )
        plan = _read_json(_path(args.plan))
        runs = []
        for method, seed, command in _seeded_commands(plan, seeds):
            command_text = shlex.join(command)
            runs.append(
                {
                    "method": method,
                    "seed": seed,
                    "argv": command,
                    "command": command_text,
                    "run_hash": hashlib.sha256(command_text.encode()).hexdigest()[:16],
                    "status": "pending",
                }
            )
        _write_json(output, {"generated_at": _utc(), "runs": runs})
        print(output)
        return 0
    plan, plan_path = _sweep_plan(args, output)
    if args.update_steps is None or args.update_steps < 1:
        raise ValueError("--update-steps must be positive")
    runs = []
    check_dir = output.with_name(output.stem + ".checks")
    check_dir.mkdir(parents=True, exist_ok=True)
    destinations, tasks = {}, set()
    for method, seed, command in _seeded_commands(plan, seeds):
        key, unit = _sweep_budget(plan, method)
        if key:
            command = [
                arg for arg in command if arg.partition("=")[0].lstrip("+") != key
            ]
            command.append(f"++{key}={args.update_steps}")
        if plan["operation"] == "edit" and plan["num_cases"] > 1:
            # One independent edit per case gives every case its own iteration allowance.
            command = [
                arg
                for arg in command
                if arg.partition("=")[0].lstrip("+") != "edit_type"
            ]
            command.append("edit_type=independent")
        cfg, _ = _compose_config(command[2:])
        prepare_config(cfg, root=ROOT)
        resolved = _plain_config(cfg, ROOT)
        config_path = check_dir / f"{method}_{seed}.yaml"
        config_path.write_text(
            yaml.safe_dump(resolved, sort_keys=False, allow_unicode=True)
        )
        preflight = inspect_configuration(cfg, root=ROOT)
        review_path = _write_json(
            check_dir / f"{method}_{seed}.preflight.json", preflight
        )
        trainer = resolved.get("trainer") or {}
        actual = (
            (
                trainer.get("method_args", {})
                if plan["operation"] == "edit"
                else trainer.get("args", {})
            ).get(key.split(".")[-1])
            if key
            else None
        )
        task = resolved["task_name"]
        paths = {
            str(_path(path).resolve())
            for path in (
                (trainer.get("args") or {}).get("output_dir"),
                resolved.get("output_dir"),
                (resolved.get("paths") or {}).get("output_dir"),
            )
            if path
        }
        count = (
            resolved.get("max_edits")
            if plan["operation"] == "edit"
            else resolved.get(
                "max_train_samples", resolved.get("data", {}).get("max_samples")
            )
        )
        if task in tasks or not paths or paths & destinations.keys():
            raise ValueError(
                f"Resolved output or task-name collision for {method}, seed {seed}: {paths}"
            )
        tasks.add(task)
        destinations.update(dict.fromkeys(paths, (method, seed)))
        if (
            count != plan["num_cases"]
            or (key and actual != args.update_steps)
            or trainer.get("args", {}).get("seed") != seed
        ):
            raise ValueError(
                f"Resolved budget or seed does not match the requested sweep: {method} seed {seed}"
            )
        if plan.get("inputs"):
            for role, binding in plan["inputs"].items():
                bound = str(_path(binding["path"]).resolve())
                if (
                    bound not in preflight["inputs"]
                    or preflight["inputs"][bound].get("sha256", binding["sha256"])
                    != binding["sha256"]
                ):
                    raise ValueError(
                        f"Resolved config did not retain the bound {role} input"
                    )
        command_text = shlex.join(command)
        runs.append(
            {
                "method": method,
                "seed": seed,
                "argv": command,
                "command": command_text,
                "run_hash": hashlib.sha256(command_text.encode()).hexdigest()[:16],
                "status": "pending",
                "task_name": task,
                "output_paths": sorted(paths),
                "case_budget": count,
                "update_budget": {"unit": unit, "config_key": key, "limit": actual},
                "composed_config": str(config_path),
                "compose_argv": [*command, "--cfg", "job"],
                "preflight": str(review_path),
                "preflight_valid": preflight["valid"],
                "review_hash": preflight["review_hash"],
                "errors": preflight["errors"],
                "warnings": preflight["warnings"],
            }
        )
    known = all(
        row["update_budget"]["unit"] != "method_specific_budget_unmapped"
        for row in runs
    )
    valid = known and all(row["preflight_valid"] for row in runs)
    result = {
        "generated_at": _utc(),
        "plan": str(plan_path),
        "shared_inputs": plan.get("inputs", {}),
        "budget": {
            "cases_per_run": plan["num_cases"],
            "requested_update_limit": args.update_steps,
            "unit_by_method": {r["method"]: r["update_budget"]["unit"] for r in runs},
            "interpretation": "A shared iteration limit does not equate FLOPs or elapsed time. Retrieval has no optimizer iteration budget.",
        },
        "checks": {
            "verified": valid,
            "all_composed": True,
            "distinct_resolved_outputs": True,
            "distinct_tasks": True,
            "all_budget_mappings_known": known,
            "models_executed": 0,
        },
        "runs": runs,
    }
    _write_json(output, result)
    print(output)
    return 0 if valid else 2


def cmd_debug_ui(args: argparse.Namespace) -> int:
    import urllib.request

    try:
        with urllib.request.urlopen(
            args.url.rstrip("/") + "/api/v1/health", timeout=args.timeout
        ) as response:
            body = response.read().decode("utf-8")
            status = "passed" if response.status == 200 else "failed"
    except Exception as exc:
        body = str(exc)
        status = "failed"
    output = _write_json(
        _path(args.output),
        {"url": args.url, "status": status, "response": body, "checked_at": _utc()},
    )
    print(output)
    return 0 if status == "passed" else 1


def _release_materials(args: argparse.Namespace) -> dict[str, Any]:
    """Inventory handoff evidence locally. Keep paths portable in public reports."""
    from itertools import islice

    def display(path):
        if path.is_relative_to(ROOT):
            return path.relative_to(ROOT).as_posix()
        return f"<external>/{path.name}"

    def evidence_file(path):
        try:
            if not path.is_file():
                return False
            with path.open("rb") as stream:
                return bool(stream.read(1))
        except OSError:
            return False

    def entries(directory):
        try:
            with os.scandir(directory) as listing:
                return [directory / entry.name for entry in islice(listing, 128)]
        except OSError:
            return []

    def document(kind, directories, extensions, names):
        supplied = getattr(args, kind, None)
        if supplied:
            candidates = [_path(supplied).resolve()]
        else:
            candidates = [ROOT / name for name in names]
            for directory in directories:
                candidates.extend(
                    p
                    for p in entries(ROOT / directory)
                    if kind != "paper"
                    or p.stem.lower() in {"main", "paper", "manuscript", "submission"}
                )
        paths = sorted(
            {
                display(p)
                for p in candidates
                if p.suffix.lower() in extensions and evidence_file(p)
            }
        )
        return {
            "status": "present" if paths else "pending",
            "paths": paths,
            "next_check": f"Review the {kind} content and public access."
            if paths
            else f"Supply a nonempty local {kind} file with --{kind}.",
        }

    paper = document(
        "paper",
        ("paper", "papers", "manuscript", "docs/paper"),
        {".pdf", ".tex"},
        ("paper.pdf", "manuscript.pdf", "paper.tex"),
    )
    video = document(
        "video",
        ("video", "videos", "demos", "docs/video", "assets/video"),
        {".mp4", ".webm", ".mov", ".m4v"},
        ("demo.mp4", "demo.webm"),
    )
    required = (
        "command.txt",
        "resolved_config.yaml",
        "input_manifest.json",
        "environment.json",
        "run_trace.json",
    )
    supplied_run = getattr(args, "run_dir", None)
    if supplied_run:
        directories = [_path(supplied_run).resolve()]
    else:
        directories = []
        for operation in ("edit", "inject", "unlearn", "unlearning"):
            directories.extend(entries(ROOT / "saves" / operation))
    records = []
    for directory in directories:
        present = [name for name in required if evidence_file(directory / name)]
        if not present and not supplied_run:
            continue
        records.append(
            {
                "directory": display(directory),
                "present_files": present,
                "missing_files": [name for name in required if name not in present],
            }
        )
    complete = any(not record["missing_files"] for record in records)
    reproduction = {
        "status": "present" if complete else "pending",
        "candidates": records,
        "required_files": list(required),
        "rerun": "unverified",
        "next_check": "Reproduce the recorded run."
        if complete
        else "Supply the missing run records or select --run-dir.",
    }
    licenses = [
        name
        for name in ("LICENSE", "THIRD_PARTY_NOTICES.md")
        if (ROOT / name).is_file()
    ]
    return {
        "paper": paper,
        "video": video,
        "reproduction": reproduction,
        "license_files": licenses,
        "public_release_status": "unverified",
        "redistribution_permissions": "unverified",
        "public_download": "unverified",
        "live_demo": "unverified",
        "discovery_scope": "Explicit paths or conventional checkout locations, up to 128 entries per directory; local file presence only.",
    }


def cmd_release(args: argparse.Namespace) -> int:
    """Check a usable source checkout without requiring private validation records."""
    skill_root = ROOT / ".claude/skills"
    skills = (
        sorted(
            path.name for path in skill_root.iterdir() if (path / "SKILL.md").is_file()
        )
        if skill_root.is_dir()
        else []
    )
    dependencies = {
        name: importlib.util.find_spec(name) is not None
        for name in (
            "yaml",
            "hydra",
            "torch",
            "transformers",
            "datasets",
            "accelerate",
            "peft",
        )
    }
    checks = {
        "python_311_or_newer": sys.version_info >= (3, 11),
        "runtime_dependencies": all(dependencies.values()),
        "skill_count_19": len(skills) == 19,
        "skill_wrappers": bool(skills)
        and all((skill_root / name / "scripts/run.py").is_file() for name in skills),
        "skill_runtime": (ROOT / "scripts/skill_runtime.py").is_file(),
        "plan_schema": (
            skill_root / "_shared/references/surgery-plan.schema.json"
        ).is_file(),
        "unified_entrypoint": (ROOT / "src/surgery.py").is_file(),
        "surgery_config": (ROOT / "configs/surgery.yaml").is_file(),
        "model_configs": bool(_yaml_count(ROOT / "configs/model")),
        "dataset_configs": bool(_yaml_count(ROOT / "configs/data/datasets")),
        "trainer_configs": bool(_yaml_count(ROOT / "configs/trainer")),
        "license": (ROOT / "LICENSE").is_file(),
        "third_party_notices": (ROOT / "THIRD_PARTY_NOTICES.md").is_file(),
    }
    ready = all(checks.values())
    output = _write_json(
        _path(args.output),
        {
            "checked_at": _utc(),
            "checks": checks,
            "dependencies": dependencies,
            "release_materials": _release_materials(args),
            "skills": skills,
            "optional_components": {
                "codex_skill_discovery": (ROOT / ".agents/skills").is_dir(),
                "webui_backend": (ROOT / "webui/backend/app.py").is_file(),
                "webui_frontend": (ROOT / "webui/frontend/package.json").is_file(),
            },
            "status": "passed" if ready else "incomplete",
            "release_ready": ready,
            "scope": "source structure and installed dependency discovery",
            "evidence_level": "local_validation",
            "limitations": [
                "Dependency discovery does not prove import, device or model compatibility.",
                "This check does not execute models, certify licenses, or publish a package.",
                "Preview the intended job and run a bounded model check before full execution.",
            ],
        },
    )
    print(output)
    return 0 if ready else 1


def _add_execution_arguments(parser, *, timeout, output):
    parser.add_argument("--method")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--reviewed-config", action="append", metavar="METHOD=HASH")
    parser.add_argument("--cuda")
    parser.add_argument("--timeout", type=int, default=timeout)
    parser.add_argument("--output", default=output)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)

    env = subs.add_parser("environment")
    env.add_argument("--output", default="artifacts/setup-env/environment_report.json")
    env.add_argument(
        "--model-cache",
        action="append",
        default=[],
        help="Local model/cache path to inspect; repeat as needed.",
    )
    env.set_defaults(func=cmd_environment)

    inspect = subs.add_parser("inspect")
    inspect.add_argument(
        "--output", default="artifacts/inspect-repo/repo_inventory.json"
    )
    inspect.set_defaults(func=cmd_inspect)

    plan = subs.add_parser("plan")
    plan.add_argument("--intent", required=True)
    plan.add_argument("--operation", choices=sorted(OPERATIONS))
    plan.add_argument("--modality", choices=["text", "multimodal"])
    plan.add_argument("--model-id")
    plan.add_argument("--dataset-id")
    plan.add_argument("--methods")
    plan.add_argument("--num-cases", type=int)
    plan.add_argument(
        "--cases",
        help="Validated custom cases; bind explicit adapters and source hashes.",
    )
    plan.add_argument("--output", default="artifacts/plan-surgery/surgery_plan.json")
    plan.set_defaults(func=cmd_plan)

    normalize = subs.add_parser("normalize")
    normalize.add_argument("--input", required=True)
    normalize.add_argument("--operation", required=True, choices=sorted(OPERATIONS))
    normalize.add_argument("--knowledge-type", default=None)
    normalize.add_argument("--role", choices=("forget", "retain", "train", "edit"))
    normalize.add_argument(
        "--output", default="artifacts/normalize-knowledge/normalized.jsonl"
    )
    normalize.set_defaults(func=cmd_normalize)

    cases = subs.add_parser("build-cases")
    cases.add_argument("--input", required=True)
    cases.add_argument("--operation", required=True, choices=sorted(OPERATIONS))
    cases.add_argument("--output", default="artifacts/build-cases/cases.jsonl")
    cases.set_defaults(func=cmd_build_cases)

    validate = subs.add_parser("validate-config")
    validate.add_argument("--path", required=True)
    validate.add_argument("--kind", required=True, choices=["model", "dataset"])
    validate.add_argument("--output", default="artifacts/config_validation.json")
    validate.set_defaults(func=cmd_validate_config)

    mm = subs.add_parser("validate-mm")
    mm.add_argument("--input", required=True)
    mm.add_argument("--output", default="artifacts/add-multimodal-case/validation.json")
    mm.set_defaults(func=cmd_validate_mm)

    run = subs.add_parser("run-operation")
    run.add_argument("--plan", required=True)
    run.add_argument("--operation", required=True, choices=sorted(OPERATIONS))
    _add_execution_arguments(run, timeout=120, output="artifacts/run/trace.json")
    run.set_defaults(func=cmd_run_operation)

    smoke = subs.add_parser("smoke")
    smoke.add_argument("--plan", required=True)
    _add_execution_arguments(
        smoke, timeout=300, output="artifacts/smoke-test/trace.json"
    )
    smoke.set_defaults(func=cmd_smoke)

    sweep = subs.add_parser("sweep")
    sweep.add_argument("--plan")
    sweep.add_argument("--operation", choices=sorted(OPERATIONS))
    sweep.add_argument("--methods", help="Comma-separated registered methods")
    sweep.add_argument("--model-id")
    sweep.add_argument("--model-path", help="Local model and tokenizer snapshot")
    sweep.add_argument("--dataset-id")
    sweep.add_argument("--num-cases", type=int)
    sweep.add_argument("--cases", help="Local JSON or JSONL custom cases")
    sweep.add_argument(
        "--update-steps",
        type=int,
        help="Iteration cap per edited case or optimizer steps per training run",
    )
    sweep.add_argument("--seeds", default="42")
    sweep.add_argument("--output", default="artifacts/batch-sweep/sweep_manifest.json")
    sweep.set_defaults(func=cmd_sweep)

    aggregate = subs.add_parser("aggregate")
    aggregate.add_argument("run_dirs", nargs="+")
    aggregate.add_argument(
        "--output", default="artifacts/aggregate-results/aggregate.json"
    )
    aggregate.set_defaults(func=cmd_aggregate)

    compare = subs.add_parser("compare")
    compare.add_argument("run_dirs", nargs="+")
    compare.add_argument(
        "--output", default="artifacts/compare-methods/comparison.json"
    )
    compare.set_defaults(func=cmd_compare)

    report = subs.add_parser("report")
    report.add_argument("--input", required=True)
    report.add_argument(
        "--markdown-output", default="artifacts/generate-report/report.md"
    )
    report.add_argument(
        "--json-output", default="artifacts/generate-report/report.json"
    )
    report.set_defaults(func=cmd_report)

    reproduce = subs.add_parser("reproduce")
    reproduce.add_argument("--run-dir", required=True)
    reproduce.add_argument(
        "--output", default="artifacts/reproduce-run/reproduction.json"
    )
    reproduce.set_defaults(func=cmd_reproduce)

    debug = subs.add_parser("debug-ui")
    debug.add_argument("--url", default="http://127.0.0.1:7860")
    debug.add_argument("--timeout", type=int, default=10)
    debug.add_argument("--output", default="artifacts/debug-ui/health.json")
    debug.set_defaults(func=cmd_debug_ui)

    release = subs.add_parser("release")
    release.add_argument(
        "--output", default="artifacts/release-checklist/checklist.json"
    )
    release.add_argument("--paper", help="Local manuscript PDF or TeX file")
    release.add_argument("--video", help="Local demonstration video file")
    release.add_argument(
        "--run-dir", help="Local run directory containing reproduction records"
    )
    release.set_defaults(func=cmd_release)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
