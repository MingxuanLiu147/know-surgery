"""Small synchronous Python interface to the existing surgery CLI."""

from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path
import subprocess
import sys
from typing import Any


def _preset(operation, model, dataset, method):
    import yaml

    from know_surgery.resources import config_dir

    registry = yaml.safe_load(
        (config_dir() / "api/presets.yaml").read_text(encoding="utf-8")
    )

    def resolve(value, aliases):
        return next(
            (
                dest
                for name, dest in aliases.items()
                if str(value).casefold() == name.casefold()
            ),
            value,
        )

    selectors = {
        "operation": operation,
        "model": resolve(model, registry["model_aliases"]),
        "dataset": resolve(dataset, registry["dataset_aliases"]),
        "method": method,
    }
    for entry in registry["presets"]:
        if all(
            str(entry[key]).casefold() == str(value).casefold()
            for key, value in selectors.items()
        ):
            return entry
    raise ValueError(
        "No preset matches these selectors. Use operation + experiment and Hydra overrides for another registered configuration."
    )


def _check_context():
    from hydra.core.global_hydra import GlobalHydra

    if GlobalHydra.instance().is_initialized():
        raise RuntimeError(
            "Call run_surgery outside an active Hydra initialization context."
        )


def _arguments(config):
    from know_surgery.commands import update_arguments

    allowed = {
        "operation",
        "model",
        "dataset",
        "method",
        "experiment",
        "modality",
        "overrides",
        "output_dir",
    }
    if unknown := set(config) - allowed:
        raise ValueError(f"Unknown configuration fields: {sorted(unknown)}")
    operation = config.get("operation")
    if operation not in {"inject", "edit", "unlearning"}:
        raise ValueError("operation must be inject, edit, or unlearning.")
    overrides = config.get("overrides", [])
    if not isinstance(overrides, (list, tuple)) or any(
        not isinstance(item, str) or "=" not in item or item.startswith("--")
        for item in overrides
    ):
        raise TypeError("overrides must be a sequence of Hydra key=value strings.")
    experiment = config.get("experiment")
    modality = config.get("modality")
    if experiment:
        if any(k in config for k in ("model", "dataset", "method")):
            raise ValueError(
                "With experiment, select model/data/trainer through overrides; do not mix an explicit experiment with shorthand selectors."
            )
    else:
        preset = _preset(
            operation, config.get("model"), config.get("dataset"), config.get("method")
        )
        experiment = preset["experiment"]
        modality = modality or preset.get("modality")
        overrides = [*preset.get("overrides", []), *overrides]
    return update_arguments(
        operation,
        experiment=experiment,
        modality=modality,
        output=config.get("output_dir"),
        overrides=overrides,
    )


def _check_evaluation(cfg, evaluate: bool, *, check_files: bool) -> None:
    if not evaluate:
        if cfg.get("edit_type") == "independent":
            raise ValueError("Independent editing requires evaluate=True.")
        return
    if cfg.get("entrypoint") == "mm_train":
        if cfg.operation == "unlearning" and not cfg.get("save_model", True):
            raise ValueError(
                "Multimodal unlearning evaluation requires a saved updated checkpoint."
            )
        return
    if not cfg.get("eval"):
        raise ValueError("evaluate=True requires a configured evaluator.")
    if cfg.operation != "inject" or cfg.modality != "text":
        return
    for node in cfg.eval.get("inject_metrics", {}).values():
        field = {
            "InjectAccuracyEvaluator": "eval_data_path",
            "InjectRetentionEvaluator": "benchmark_data_path",
        }.get(node.get("handler"))
        if field is None:
            continue
        if node.get(field.removesuffix("_path")):
            continue
        value = node.get(field)
        if not value:
            raise ValueError(f"{node.handler} requires {field} before training.")
        if check_files and not Path(value).is_file():
            raise FileNotFoundError(f"Evaluation input is missing: {value}")


def _collect_metrics(output_dir: Path) -> tuple[dict[str, Any], list[str]]:
    """Preserve native summaries, including missing values and metric metadata."""
    paths = sorted(output_dir.glob("*_SUMMARY.json")) + sorted(
        (output_dir / "eval").glob("*_SUMMARY.json")
    )
    state_file = output_dir / "trainer_state.json"
    step = 0
    if state_file.is_file():
        step = json.loads(state_file.read_text(encoding="utf-8")).get("global_step")
        if type(step) is not int or step < 0:
            raise ValueError("trainer_state.json has an invalid global_step.")
    paths.extend(
        sorted((output_dir / f"checkpoint-{step}/evals").glob("*_SUMMARY.json"))
    )
    metrics, sources = {}, []
    for path in paths:
        if not path.resolve().is_relative_to(output_dir.resolve()):
            raise ValueError(f"Summary points outside the run directory: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"Expected a summary object: {path}")
        key = path.relative_to(output_dir).as_posix().removesuffix("_SUMMARY.json")
        metrics[key] = payload
        sources.append(str(path))
    return metrics, sources


def _run_arguments(
    args,
    *,
    evaluate,
    preview=False,
    preflight=False,
    reviewed_config=None,
    auto_confirm=False,
):
    from surgery import (
        _compose_config,
        _record_review,
        preview_config,
        review_configuration,
    )
    from know_surgery.preflight import require_review

    if any(type(value) is not bool for value in (preview, preflight, auto_confirm)) or (
        evaluate is not None and type(evaluate) is not bool
    ):
        raise TypeError(
            "evaluate, preview, preflight and auto_confirm must be bool values."
        )
    if (preview and preflight) or (auto_confirm and reviewed_config is not None):
        raise ValueError(
            "Choose one of preview, preflight, reviewed_config or auto_confirm."
        )
    prefix = [sys.executable, "-m", "know_surgery"]
    cfg, _ = _compose_config(args, command_prefix=prefix)
    mm_train = cfg.entrypoint == "mm_train"
    if evaluate is None:
        evaluate = (
            cfg.operation == "inject"
            if mm_train
            else bool(cfg.trainer.args.get("do_eval", False))
        )
    elif not mm_train:
        args.append(f"++trainer.args.do_eval={str(evaluate).lower()}")
        if not evaluate:
            args.extend(
                [
                    "++trainer.args.eval_on_start=false",
                    "++trainer.args.eval_strategy=no",
                ]
            )
        cfg, _ = _compose_config(args, command_prefix=prefix)
    inspected = review_configuration(cfg)
    output_dir = Path(cfg.output_dir if mm_train else cfg.paths.output_dir).resolve()
    if not mm_train and output_dir != Path(cfg.trainer.args.output_dir).resolve():
        raise ValueError(
            "Use config['output_dir'] to keep training and evaluation outputs together."
        )
    result = {
        "status": "preview" if preview else "preflight" if preflight else "running",
        "operation": cfg.operation,
        "output_dir": str(output_dir),
        "resolved_config": preview_config(cfg),
        "command": prefix + args,
        "metrics": {},
        "summary_files": [],
        "preflight": inspected,
    }
    if preflight:
        return result
    if preview:
        _check_evaluation(cfg, evaluate, check_files=False)
        return result
    checked_hash = inspected["review_hash"] if auto_confirm else reviewed_config
    require_review(inspected, checked_hash)
    _check_evaluation(cfg, evaluate, check_files=True)
    result["command"].extend(["--reviewed-config", checked_hash])
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise ValueError(
            "Output directory is not empty; choose a new output_dir for this run."
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    record = output_dir / "python_api.json"
    with record.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    try:
        _record_review(output_dir, inspected)
        # The child re-inspects the actual files against the digest immediately before updating.
        subprocess.run(result["command"], check=True)
        trace_file = output_dir / "run_trace.json"
        if trace_file.is_file():
            trace = json.loads(trace_file.read_text(encoding="utf-8"))
            if trace.get("status") in {"failed", "error", "incomplete", "partial"}:
                raise RuntimeError(f"Surgery failed; inspect {trace_file}.")
        if evaluate:
            if mm_train:
                _collect_multimodal(cfg, result, output_dir, prefix)
            else:
                result["metrics"], result["summary_files"] = _collect_metrics(
                    output_dir
                )
            if not result["metrics"]:
                raise RuntimeError(
                    "Evaluation produced no summary files; inspect the run output."
                )
        result["status"] = "completed"
    except BaseException:
        result["status"] = "failed"
        raise
    finally:
        record.write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    return result


def _collect_multimodal(cfg, result, output_dir, prefix):
    from know_surgery.selectors import value_arg

    if cfg.operation == "inject":
        path = output_dir / "run_summary.json"
        summary = json.loads(path.read_text(encoding="utf-8"))
        metrics = summary["train"]["evaluation"]
        name = "mm_inject"
    else:
        command = [
            *prefix,
            "eval",
            "--modality",
            "multimodal",
            "-e",
            str(cfg.data.benchmark),
            "-m",
            str(output_dir),
            "-o",
            str(output_dir / "eval"),
            "--",
            value_arg("eval.data_dir", str(cfg.data.data_dir)),
            f"eval.forget_split_ratio={cfg.data.forget_split_ratio}",
            value_arg("device", str(cfg.device)),
            value_arg("require_cuda", bool(cfg.require_cuda)),
        ]
        result["evaluation_command"] = command
        subprocess.run(command, check=True)
        path = output_dir / "eval/eval_summary.json"
        metrics = json.loads(path.read_text(encoding="utf-8"))["results"]
        name = str(cfg.data.benchmark)
    if metrics:
        result["metrics"][name] = metrics
        result["summary_files"].append(str(path))


def run_surgery(
    config: Mapping[str, Any],
    *,
    evaluate: bool = True,
    preview: bool = False,
    reviewed_config: str | None = None,
    auto_confirm: bool = False,
) -> dict[str, Any]:
    """Run a registered experiment or a model/dataset/method preset.

    Preview returns the resolved configuration, preflight and equivalent command.
    Execution requires a matching reviewed_config or auto_confirm=True and a valid
    fresh preflight. Native metrics and their source files are returned after evaluation.
    """
    if not isinstance(config, Mapping):
        raise TypeError("config must be a mapping.")
    if type(evaluate) is not bool:
        raise TypeError("evaluate must be a bool value.")
    _check_context()
    return _run_arguments(
        _arguments(config),
        evaluate=evaluate,
        preview=preview,
        reviewed_config=reviewed_config,
        auto_confirm=auto_confirm,
    )


def _update(
    operation,
    *,
    evaluate=None,
    preview=False,
    preflight=False,
    auto_confirm=False,
    reviewed_config=None,
    dataset=None,
    output_dir=None,
    **options,
):
    from know_surgery.commands import update_arguments

    _check_context()
    if dataset is not None:
        if options.get("experiment"):
            raise ValueError("Use dataset selectors or an explicit experiment.")
        preset = _preset(
            operation, options.pop("model", None), dataset, options.pop("method", None)
        )
        options["experiment"] = preset["experiment"]
        options["overrides"] = [
            *preset.get("overrides", []),
            *options.get("overrides", []),
        ]
        if "modality" in preset:
            options.setdefault("modality", preset["modality"])
    if output_dir is not None:
        if options.get("output") is not None:
            raise ValueError("Choose output or output_dir.")
        options["output"] = output_dir
    return _run_arguments(
        update_arguments(operation, **options),
        evaluate=evaluate,
        preview=preview,
        preflight=preflight,
        auto_confirm=auto_confirm,
        reviewed_config=reviewed_config,
    )


def edit(*, model=None, method=None, prompt=None, target=None, subject=None, **options):
    """Edit a fact inline or provide data/experiment and optional Hydra overrides.

    Use preview=True, preflight=True, reviewed_config=..., or auto_confirm=True.
    Additional selectors include max_edits, edit_type, output, rephrase, old_target,
    locality_prompt, locality_target, modality and offline.
    """
    return _update(
        "edit",
        model=model,
        method=method,
        prompt=prompt,
        target=target,
        subject=subject,
        **options,
    )


def inject(*, model=None, method=None, prompt=None, target=None, **options):
    """Inject an inline fact or train on a local data file or registered experiment.

    evaluate defaults to the recipe setting. Pass held-out evaluator inputs when enabling
    evaluation for a text injection recipe. Preview and review options match edit().
    """
    return _update(
        "inject", model=model, method=method, prompt=prompt, target=target, **options
    )


def unlearn(*, model=None, method=None, forget=None, retain=None, **options):
    """Unlearn a forget split or file using the selected retain split or file.

    Use experiment for a benchmark recipe and preview=True for a weight-free review.
    """
    return _update(
        "unlearning",
        model=model,
        method=method,
        forget=forget,
        retain=retain,
        **options,
    )
