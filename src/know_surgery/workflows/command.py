"""Build and review executable commands for a typed plan."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from typing import Any

from ..core.hydra_args import encode_hydra_override, surgery_argv
from ..core.operations import MODALITIES, REQUIRED_ROLES
from ..core.operations import PUBLIC_OPERATIONS as OPERATIONS
from .cases import _records
from .hooks import checkout_root, resolve_hook
from .intent import _task_name
from .io import _path, _utc, _write_json, read_json, run


def _plan_command(plan: dict[str, Any], method: str, *, preview: bool) -> list[str]:
    from know_surgery.resources import reference_trainer_for_experiment

    root = checkout_root()
    operation = plan["operation"]
    modality = plan.get("modality", "text")
    if modality not in MODALITIES:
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
        path = root / "configs" / kind / f"{value}.yaml"
        if not path.is_file() or not path.resolve().is_relative_to(
            (root / "configs").resolve()
        ):
            raise ValueError(f"Unregistered {kind}: {value}")
    command = surgery_argv(operation, modality)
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
        roles = REQUIRED_ROLES[operation]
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
        encoded = encode_hydra_override(value)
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
    command = plan_command(plan, method, preview=not (args.execute or preflight))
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
    plan = read_json(_path(args.plan))
    if plan.get("operation") != args.operation:
        raise ValueError(
            f"Plan operation {plan.get('operation')} does not match {args.operation}"
        )
    methods = [args.method] if args.method else list(plan["methods"])
    results = []
    for method in methods:
        command = _reviewed_plan_command(plan, method, args)
        result = run(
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


def plan_command(plan: dict[str, Any], method: str, *, preview: bool) -> list[str]:
    return resolve_hook(_plan_command)(plan, method, preview=preview)
