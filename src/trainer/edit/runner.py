"""Execute independent and sequential edits with their native evaluation protocol."""

import json
import logging
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from know_surgery.run_trace import (
    _edit_output_dir,
    _finish_edit_run_trace,
    _require_successful_edit_execution,
)
from trainer.edit.artifacts import save_edit_artifacts as save_edit_runtime_artifacts
from trainer.edit.evaluation import (
    _prepare_edit_evaluation_requests,
    _run_inline_edit_evaluation,
    _to_jsonable,
)
from trainer.edit.pipeline import (
    build_edit_requests,
    execute_edit_requests,
    save_edit_artifacts,
)
from trainer.edit.reference_model import (
    _materialize_original_model,
    _snapshot_original_model,
)

logger = logging.getLogger(__name__)


def _restore_independent_model(trainer, model, state_snapshot) -> None:
    """Restore both model weights and editor-installed module structure."""
    reset_layer = getattr(trainer, "reset_layer", None)
    if callable(reset_layer):
        reset_layer()
    model.load_state_dict(state_snapshot, strict=True)
    model.zero_grad(set_to_none=True)
    _reset_independent_editor_state(trainer, model)


def _edit_history_checkpoints(cfg, request_count: int) -> set[int]:
    """Validate explicit sequential evaluation steps before changing weights."""
    raw_steps = cfg.get("edit_history_eval_steps", [])
    if not raw_steps:
        return set()
    if str(cfg.get("edit_type", "single")).lower() != "sequential":
        raise ValueError("edit_history_eval_steps requires edit_type=sequential")
    if not cfg.trainer.args.get("do_eval", False) or not cfg.get("eval"):
        raise ValueError("edit_history_eval_steps requires configured evaluation")
    if any(
        isinstance(step, bool)
        or not isinstance(step, int)
        or step < 1
        or step > request_count
        for step in raw_steps
    ):
        raise ValueError(
            "edit_history_eval_steps must contain integer steps in [1, request_count]"
        )
    if len(set(raw_steps)) != len(raw_steps):
        raise ValueError("edit_history_eval_steps must not contain duplicate steps")
    return set(raw_steps)


def _make_edit_history_callback(
    *,
    checkpoints,
    trainer,
    tokenizer,
    template_args,
    eval_cfgs,
    output_dir,
    original_model,
    evaluate=_run_inline_edit_evaluation,
):
    """Evaluate successful prefixes and preserve their per-example artifacts.

    Checkpoints use the same suite as final evaluation and the pristine model
    for locality. Request indices identify stable cohorts across growing runs.
    """
    records = []
    history_dir = Path(output_dir) / "history"

    def evaluate_prefix(step, requests):
        if step not in checkpoints:
            return
        checkpoint_dir = history_dir / f"step_{step:06d}"
        training_modes = [
            (module, module.training) for module in trainer.model.modules()
        ]
        try:
            summary = evaluate(
                eval_cfgs=eval_cfgs,
                model=trainer.model,
                tokenizer=tokenizer,
                template_args=template_args,
                edit_requests=_prepare_edit_evaluation_requests(trainer, requests),
                output_dir=checkpoint_dir,
                original_model=original_model,
            )
        finally:
            for module, training in training_modes:
                module.training = training
        records.append(
            {
                "step": step,
                "evaluated_request_indices": list(range(len(requests))),
                "evaluation_scope": "all_successful_edits_so_far",
                "summary": summary,
                "artifacts_dir": checkpoint_dir.name,
            }
        )
        history_dir.mkdir(parents=True, exist_ok=True)
        (history_dir / "index.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "reference": "pristine_model",
                    "requested_checkpoints": sorted(checkpoints),
                    "checkpoints": records,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    return evaluate_prefix


def _reset_independent_editor_state(trainer, model) -> None:
    """Clear state that must not leak across independent benchmark cases."""
    if hasattr(model, "_edit_runtime"):
        delattr(model, "_edit_runtime")

    reset_independent_state = getattr(trainer, "reset_independent_state", None)
    if callable(reset_independent_state):
        reset_independent_state()
    else:
        # Backward-compatible public reset hooks used by existing editors.
        # These must run before the generic cache cleanup below: IKE and SERAC
        # keep several parallel collections whose lengths must stay aligned.
        for hook_name in (
            "clear_knowledge_store",
            "clear_edit_memory",
            "reset_edit_memory",
        ):
            hook = getattr(trainer, hook_name, None)
            if callable(hook):
                hook()

    history = getattr(trainer, "edit_history", None)
    if hasattr(history, "clear"):
        history.clear()
    for attribute in (
        "_sequential_key_cache",
        "memory",
        "edit_memory",
        "archive",
    ):
        value = getattr(trainer, attribute, None)
        if hasattr(value, "clear"):
            value.clear()


def _aggregate_independent_summaries(
    case_summaries: list[dict[str, Any]],
) -> dict[str, Any]:
    keys = sorted(
        {"reliability", "generalization", "locality", "portability"}
        | {key for summary in case_summaries for key in summary}
    )
    aggregate: dict[str, Any] = {
        "case_count": len(case_summaries),
        "metrics": {},
    }
    for key in keys:
        values = [
            float(summary[key])
            for summary in case_summaries
            if type(summary.get(key)) in (int, float) and math.isfinite(summary[key])
        ]
        aggregate["metrics"][key] = {
            "mean": sum(values) / len(values) if values else None,
            "available_cases": len(values),
            "missing_cases": len(case_summaries) - len(values),
        }
    return aggregate


def _run_independent_edit_benchmark(
    *,
    trainer,
    model,
    tokenizer,
    template_args,
    requests,
    eval_cfgs,
    output_dir,
    base_snapshot,
    reference_device="cpu",
    evaluate=_run_inline_edit_evaluation,
) -> dict[str, Any]:
    """Edit/evaluate/restore each case, matching benchmark paper semantics."""
    if not requests:
        raise ValueError("Independent editing requires at least one request.")
    output_path = Path(output_dir)
    cases_root = output_path / "independent_cases"
    cases_root.mkdir(parents=True, exist_ok=True)
    original_model = _materialize_original_model(model, base_snapshot, reference_device)
    grad_flags = {name: p.requires_grad for name, p in model.named_parameters()}
    training_modes = {name: module.training for name, module in model.named_modules()}
    case_records = []
    case_summaries = []
    run_error = None

    def restore_baseline():
        _restore_independent_model(trainer, model, base_snapshot)
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(grad_flags[name])
        for name, module in model.named_modules():
            module.training = training_modes[name]

    def save_progress():
        # Missing and unexecuted cases stay visible in every denominator.
        aggregate = _aggregate_independent_summaries(
            case_summaries + [{}] * (len(requests) - len(case_summaries))
        )
        payload = {
            "method": trainer.__class__.__name__,
            "edit_type": "independent",
            "requested_count": len(requests),
            "completed_cases": len(case_records),
            "successful_cases": sum(record["success"] for record in case_records),
            "cases": case_records,
            "aggregate": aggregate,
        }
        payload["success"] = (
            payload["successful_cases"] == len(requests) and run_error is None
        )
        if run_error is not None:
            payload["error"] = run_error
        for filename, value in (
            ("independent_results.json", payload),
            ("independent_SUMMARY.json", aggregate),
        ):
            destination = output_path / filename
            temporary = destination.with_suffix(".json.tmp")
            temporary.write_text(
                json.dumps(
                    _to_jsonable(value), ensure_ascii=False, indent=2, allow_nan=False
                )
                + "\n",
                encoding="utf-8",
            )
            temporary.replace(destination)
        return payload

    try:
        for index, request in enumerate(requests):
            phase = "restore"
            case_dir = cases_root / f"{index:05d}"
            restore_baseline()
            phase = "edit"
            edit_result = trainer.edit(request)
            phase = "save_edit_artifacts"
            save_edit_artifacts(
                case_dir,
                [request],
                {
                    "method": trainer.__class__.__name__,
                    "edit_type": "independent",
                    "requested_count": 1,
                    "result": edit_result,
                    "success": bool(
                        edit_result.get("success", True)
                        if isinstance(edit_result, Mapping)
                        else True
                    ),
                },
            )
            case_success = bool(
                edit_result.get("success", True)
                if isinstance(edit_result, Mapping)
                else True
            )
            summary = {}
            if case_success:
                phase = "evaluate"
                summary = evaluate(
                    eval_cfgs=eval_cfgs,
                    model=model,
                    tokenizer=tokenizer,
                    template_args=template_args,
                    edit_requests=_prepare_edit_evaluation_requests(trainer, [request]),
                    output_dir=case_dir,
                    original_model=original_model,
                )
            case_summaries.append(summary)
            case_records.append(
                {
                    "case_index": index,
                    "success": case_success,
                    "edit_result": _to_jsonable(edit_result),
                    "summary": summary,
                    "output_dir": str(case_dir),
                }
            )
            phase = "save_progress"
            save_progress()
    except Exception as exc:
        # Persist the failed case and finished cases before propagating the error.
        run_error = f"{type(exc).__name__}: {exc}"
        if len(case_records) <= index:
            failed_record = {
                "case_index": index,
                "success": False,
                "error": run_error,
                "failure_phase": phase,
                "summary": {},
                "output_dir": str(case_dir),
            }
            case_records.append(failed_record)
            case_summaries.append({})
            save_edit_artifacts(case_dir, [request], failed_record)
        save_progress()
        raise
    finally:
        try:
            restore_baseline()
        except Exception as exc:
            run_error = f"Baseline restoration failed: {type(exc).__name__}: {exc}"
            save_progress()
            raise
        finally:
            del original_model

    return save_progress()


def run_edit(
    cfg,
    trainer,
    trainer_args,
    model,
    tokenizer,
    data,
    original_model,
    started_at,
    *,
    evaluate=_run_inline_edit_evaluation,
):
    """Dispatch the native edit mode and persist its summary, model and final trace."""
    eval_cfgs = cfg.get("eval")
    template_args = cfg.model.template_args
    output_dir = _edit_output_dir(cfg)
    edit_type = cfg.get("edit_type", "single").lower()
    requests = build_edit_requests(data.get("edit"), max_edits=cfg.get("max_edits"))
    requests = requests[:1] if edit_type == "single" else requests
    checkpoints = _edit_history_checkpoints(cfg, len(requests))

    if edit_type == "independent":
        snapshot = _snapshot_original_model(model)
        logger.info("Captured pre-edit model snapshot for locality evaluation.")
        if not trainer_args.do_eval or not eval_cfgs:
            raise ValueError(
                "edit_type=independent requires do_eval=true and an edit evaluator"
            )
        try:
            summary = _run_independent_edit_benchmark(
                trainer=trainer,
                model=model,
                tokenizer=tokenizer,
                template_args=template_args,
                requests=requests,
                eval_cfgs=eval_cfgs,
                output_dir=trainer_args.output_dir,
                base_snapshot=snapshot,
                evaluate=evaluate,
                reference_device=str(cfg.get("edit_reference_device", "cpu")),
            )
        except Exception:
            _finish_edit_run_trace(output_dir, started_at, status="failed")
            raise
    else:
        callback = None
        if checkpoints:
            callback = _make_edit_history_callback(
                checkpoints=checkpoints,
                trainer=trainer,
                tokenizer=tokenizer,
                template_args=template_args,
                eval_cfgs=eval_cfgs,
                output_dir=trainer_args.output_dir,
                original_model=original_model,
                evaluate=evaluate,
            )
        try:
            summary = execute_edit_requests(
                trainer=trainer,
                requests=requests,
                edit_type=edit_type,
                on_step=callback,
            )
        except Exception:
            _finish_edit_run_trace(output_dir, started_at, status="failed")
            raise

    if cfg.get("save_edit_summary", True):
        save_edit_artifacts(trainer_args.output_dir, requests, summary)
    _require_successful_edit_execution(summary, output_dir, started_at)
    if edit_type == "independent":
        if cfg.get("save_edited_model", True):
            logger.warning(
                "edit_type=independent restores the base checkpoint after each case; no edited model is saved."
            )
    else:
        if cfg.get("save_edited_model", True):
            trainer.save_model(trainer_args.output_dir)
            if trainer.is_world_process_zero():
                save_edit_runtime_artifacts(
                    trainer,
                    trainer_args.output_dir,
                    method_args=OmegaConf.to_container(
                        cfg.trainer.get("method_args", {}), resolve=True
                    ),
                )
        if trainer_args.do_eval:
            evaluate(
                eval_cfgs=eval_cfgs,
                model=model,
                tokenizer=tokenizer,
                template_args=template_args,
                edit_requests=_prepare_edit_evaluation_requests(trainer, requests),
                output_dir=trainer_args.output_dir,
                original_model=original_model,
            )
    _finish_edit_run_trace(output_dir, started_at, status="success")
