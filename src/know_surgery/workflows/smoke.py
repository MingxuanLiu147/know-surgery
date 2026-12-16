"""Run bounded validation and verify its recorded evidence."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from ..resources import resource_root
from . import _path, _summary_paths, _utc, _write_json, read_json, run
from .command import _reviewed_plan_command
from .intent import _task_name
from .plan import _records


def _run_artifact_candidates(
    operation: str, task_name: str, *, output_dir: str | None = None
) -> list[Path]:
    project_root = resource_root()
    if output_dir is not None:
        explicit = _path(output_dir)
        return [explicit] if explicit.is_dir() else []
    roots = [project_root / "saves" / operation]
    if operation == "unlearning":
        roots.append(project_root / "saves" / "unlearn")
    candidates: list[Path] = []
    for root in roots:
        if root.exists():
            candidates.extend(path for path in root.rglob(task_name) if path.is_dir())
    return sorted(set(candidates))


def _has_smoke_evidence(
    run_dir: Path, *, started_at: str | None = None, expected_count: int | None = None
) -> bool:
    required = [
        run_dir / name
        for name in (
            "resolved_config.yaml",
            "run_trace.json",
            "command.txt",
            "environment.json",
            "input_manifest.json",
        )
    ]
    metrics = _summary_paths(run_dir)
    metrics.extend(
        path for path in (run_dir / "unlearning_metrics.json",) if path.is_file()
    )
    edit_result_path = next(
        (
            run_dir / name
            for name in ("edit_results.json", "independent_results.json")
            if (run_dir / name).is_file()
        ),
        None,
    )
    if edit_result_path is not None:
        required.append(edit_result_path)
    if not metrics or not all(
        path.is_file() and path.stat().st_size for path in required
    ):
        return False
    if started_at:
        started = datetime.fromisoformat(started_at).timestamp()
        if any(path.stat().st_mtime < started - 1 for path in [*required, *metrics]):
            return False
    try:
        trace = read_json(run_dir / "run_trace.json")
        manifest = read_json(run_dir / "input_manifest.json")
        count = manifest.get(
            "request_count", manifest.get("records", manifest.get("num_examples"))
        )
        if count is None:
            count = trace.get("scope", {}).get("edited_records")
        if count is None:
            count = manifest.get("consumed_records")
        if count is None:
            used = manifest.get("used_samples", {})
            count = (
                sum(value for value in used.values() if isinstance(value, int)) or None
            )
        if edit_result_path is not None:
            edit = read_json(edit_result_path)
            requested = edit.get("requested_count")
            if edit.get("success") is not True or type(requested) is not int:
                return False
            if "successful_cases" in edit:
                committed = edit["successful_cases"]
            else:
                steps = edit.get("step_results", [edit.get("result", {})])
                if not steps or any(
                    step.get("success") is not True
                    or type(step.get("edited_count")) is not int
                    for step in steps
                ):
                    return False
                committed = sum(step["edited_count"] for step in steps)
            if type(committed) is not int or committed != requested:
                return False
            if count is not None and count != committed:
                return False
            count = committed
        return (
            trace.get("status") in {"success", "completed"}
            and type(count) is int
            and count > 0
            and (expected_count is None or count == expected_count)
            and all(
                isinstance(read_json(path), dict) and read_json(path)
                for path in metrics
            )
        )
    except (ValueError, TypeError, AttributeError):
        return False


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
    return run(
        command, timeout=timeout, env={"CUDA_VISIBLE_DEVICES": cuda} if cuda else None
    )


def cmd_smoke(args: argparse.Namespace) -> int:
    source = read_json(_path(args.plan))
    plan = dict(source)
    plan["num_cases"] = min(2, int(source["num_cases"]))
    methods = [args.method] if args.method else list(plan["methods"])
    results = []
    for method in methods:
        command = _reviewed_plan_command(plan, method, args, smoke=True)
        result = run(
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
                    except (ValueError, OSError, RuntimeError) as exc:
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
