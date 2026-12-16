"""Plan method sweeps and compare completed runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shlex
from typing import Any
from urllib.parse import quote

import yaml

from ..resources import resource_root
from . import _path, _utc, _write_json, read_json
from .analysis import _run_inputs, _summary_payload
from .command import plan_command
from .plan import build_plan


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
        plan = read_json(plan_path)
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
            command = plan_command(plan, method, preview=False)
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

    root = resource_root()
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
        plan = read_json(_path(args.plan))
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
        prepare_config(cfg, root=root)
        resolved = _plain_config(cfg, root)
        config_path = check_dir / f"{method}_{seed}.yaml"
        config_path.write_text(
            yaml.safe_dump(resolved, sort_keys=False, allow_unicode=True)
        )
        preflight = inspect_configuration(cfg, root=root)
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


def cmd_compare(args: argparse.Namespace) -> int:
    runs = [_summary_payload(path) for path in _run_inputs(args.run_dirs)]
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
