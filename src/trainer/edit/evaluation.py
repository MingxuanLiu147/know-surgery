"""Compute inline edit evaluation and extract serializable case-level summaries."""

import json
import logging
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from evals import get_evaluators


logger = logging.getLogger(__name__)


def _to_jsonable(value: Any) -> Any:
    """Convert edit requests/results into JSON-safe structures."""
    if is_dataclass(value):
        return _to_jsonable(asdict(value))
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {key: _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    if hasattr(value, "item") and callable(value.item):
        try:
            return value.item()
        except (TypeError, ValueError):
            return str(value)
    try:
        from PIL.Image import Image as PILImage

        if isinstance(value, PILImage):
            return f"<PIL.Image mode={value.mode} size={value.size}>"
    except ImportError:
        pass
    return value


def _summarize_edit_eval(eval_results: Mapping[str, Any]) -> dict[str, Any]:
    """Extract compact metric values aligned with EditSuite SUMMARY fields."""
    primary_keys = (
        "reliability",
        "generalization",
        "locality",
        "portability",
        "sequence_success",
        "generation_exact_match",
        "overall_score",
        "mm_reliability",
        "mm_generalization",
        "mm_locality",
        "bleu4",
        "rouge1",
        "rouge2",
        "rouge_l",
        "token_f1",
        "semantic_similarity",
        "mmlu_pre_accuracy",
        "mmlu_post_accuracy",
        "mmlu_accuracy_delta",
    )
    summary: dict[str, Any] = {}

    # Prefer flattened suite metrics when present (single EditSuiteEvaluator call).
    suite_blob = eval_results.get("edit") or eval_results.get("EditSuiteEvaluator")
    if isinstance(suite_blob, Mapping):
        for key in primary_keys:
            if key in suite_blob:
                summary[key] = suite_blob[key]
        # Nested per-metric dicts from suite logs
        for metric_name, metric_result in suite_blob.items():
            if metric_name in summary:
                continue
            if isinstance(metric_result, Mapping):
                for key in primary_keys:
                    if key in metric_result:
                        summary[metric_name] = metric_result[key]
                        break
            elif metric_name in primary_keys:
                summary[metric_name] = metric_result
        if summary:
            return summary

    for evaluator_name, result in eval_results.items():
        if not isinstance(result, Mapping):
            summary[evaluator_name] = result
            continue
        for key in primary_keys:
            if key in result:
                summary[key if key in primary_keys else evaluator_name] = result[key]
                if key == evaluator_name or key in primary_keys:
                    summary.setdefault(key, result[key])
                break
        else:
            summary[evaluator_name] = result
    return summary


def _run_inline_edit_evaluation(
    *,
    eval_cfgs,
    model,
    tokenizer,
    template_args,
    edit_requests,
    output_dir,
    original_model=None,
) -> dict[str, Any]:
    """Run edit evaluation via EditSuiteEvaluator (single call) when configured.

    Matches ``eval.py`` behaviour: one suite handler orchestrates reliability /
    generalization / locality / portability. Locality requires ``original_model``.
    """
    if not eval_cfgs:
        logger.info("No edit evaluators configured; skipping inline edit evaluation.")
        return {}

    if original_model is None:
        logger.warning(
            "Inline edit evaluation running without original_model; "
            "locality will be marked unavailable (not defaulted to 1.0)."
        )

    edit_data = [_to_jsonable(request) for request in edit_requests]
    eval_results: dict[str, Any] = {}

    # Detect EditSuiteEvaluator as the default edit node (configs/eval/edit.yaml).
    edit_node = None
    if isinstance(eval_cfgs, Mapping) or OmegaConf.is_config(eval_cfgs):
        edit_node = eval_cfgs.get("edit", None)
        if edit_node is None and eval_cfgs.get("handler", None) == "EditSuiteEvaluator":
            edit_node = eval_cfgs

    suite_handler = None
    if edit_node is not None:
        suite_handler = edit_node.get("handler", None)

    if suite_handler == "EditSuiteEvaluator":
        from evals.edit import EditSuiteEvaluator

        suite = EditSuiteEvaluator(edit_node)
        suite_logs = suite.evaluate(
            model=model,
            tokenizer=tokenizer,
            edit_data=edit_data,
            original_model=original_model,
            output_dir=output_dir,
            overwrite=True,
        )
        # Persist both raw suite logs and a compact summarized view.
        eval_results["edit"] = suite_logs
        summarized = suite.summarize(suite_logs)
        eval_results["edit"].update(
            {k: v for k, v in summarized.items() if k not in suite_logs}
        )
        # Also attach top-level primary keys for SUMMARY convenience
        for key, value in summarized.items():
            eval_results["edit"].setdefault(key, value)
    else:
        evaluators = get_evaluators(
            eval_cfgs=eval_cfgs,
            template_args=template_args,
            model=model,
            tokenizer=tokenizer,
        )
        for evaluator_name, evaluator in evaluators.items():
            eval_results[evaluator_name] = evaluator.evaluate(
                model=model,
                tokenizer=tokenizer,
                edit_data=edit_data,
                original_model=original_model,
                output_dir=output_dir,
            )

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    with (output_path / "edit_inline_eval.json").open("w", encoding="utf-8") as f:
        json.dump(_to_jsonable(eval_results), f, ensure_ascii=False, indent=2)
    compact_summary = _summarize_edit_eval(eval_results)
    with (output_path / "edit_inline_SUMMARY.json").open("w", encoding="utf-8") as f:
        json.dump(compact_summary, f, ensure_ascii=False, indent=2)

    logger.info("Saved inline edit evaluation to %s", output_path)
    return compact_summary


def _prepare_edit_evaluation_requests(trainer, requests):
    """Apply an editor's public evaluation-preprocessing contract when present.

    Instruction-conditioned editors must evaluate the same wrapped prompts used
    for editing.  Most editors expose no hook and retain the canonical requests.
    """

    prepare = getattr(trainer, "prepare_evaluation_requests", None)
    if not callable(prepare):
        return list(requests)
    prepared = list(prepare(list(requests)))
    if len(prepared) != len(requests):
        raise ValueError(
            "Editor evaluation preprocessing changed the number of edit cases"
        )
    return prepared
