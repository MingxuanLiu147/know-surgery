#!/usr/bin/env python
"""Create a local injection trainer or compare its update with the native parent."""

import argparse
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
import gc
import hashlib
import json
import keyword
import math
import os
from pathlib import Path
import shlex
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def write_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )


def identifier(value):
    if not value.isidentifier() or keyword.iskeyword(value):
        raise argparse.ArgumentTypeError("Use a Python identifier.")
    return value


def create(args):
    from surgery import _compose_config
    from trainer import resolve_trainer
    from trainer.inject.base import InjectTrainer

    cfg, _ = _compose_config(["operation=inject", f"trainer=inject/{args.parent}"])
    parent = resolve_trainer(cfg.trainer)
    if not issubclass(parent, InjectTrainer):
        raise ValueError("Choose a text injection parent.")
    module = args.name.lower()
    source = ROOT / "src/trainer/inject" / f"{module}.py"
    config = ROOT / "configs/trainer/inject" / f"{args.name}.yaml"
    if source.exists() or config.exists():
        raise FileExistsError(f"Choose a new name. Check {source} and {config}.")
    from trainer import TRAINER_REGISTRY

    if args.name in TRAINER_REGISTRY:
        raise ValueError(f"The trainer name {args.name} is already registered.")
    body = f'''"""User-defined injection objective for {args.name}."""

from {parent.__module__} import {parent.__name__}
from trainer.inject.extension import MultiSourceLossMixin


class {args.name}(MultiSourceLossMixin, {parent.__name__}):
    def objective(self, model, batches, counts, primary_loss, outputs):
        """Return the complete scalar loss for self.strength != 0.

        batches[role] contains independently padded model inputs and labels.
        self.source_loss(model, batches[role], counts.get(role)) returns the
        parent loss and outputs for another source. primary_loss and outputs
        were computed on the primary source already.
        """
        raise NotImplementedError("Supply your objective before comparing.")
'''
    with source.open("x") as handle:
        handle.write(body)
    try:
        with config.open("x") as handle:
            yaml.safe_dump(
                {
                    "defaults": [f"/trainer/inject/{args.parent}@_here_", "_self_"],
                    "handler": args.name,
                    "handler_module": f"trainer.inject.{module}",
                    "method_args": {"strength": 0.0},
                },
                handle,
                sort_keys=False,
            )
    except Exception:
        source.unlink()
        raise
    print(
        f"Implement objective in {source.relative_to(ROOT)}\nSelect trainer=inject/{args.name} using {config.relative_to(ROOT)}\n"
        "Substitute the requested settings below; --steps is the optimizer update count per arm. "
        "Run this once in the foreground and wait for the final comparison receipt.\n"
        f"python scripts/injection_extension.py compare --method {args.name} --model MODEL_CONFIG "
        '--checkpoint "$KS_MODEL" --primary PRIMARY.jsonl --auxiliary AUXILIARY.jsonl '
        "--strength VALUE --steps STEPS --seed SEED --max-length TOKENS --learning-rate LR --output FRESH_DIR"
    )


def checkpoint_files(folder):
    from safetensors import safe_open

    tensors = {}
    for path in sorted(folder.glob("*.safetensors")):
        with safe_open(path, framework="pt") as reader:
            for key in reader.keys():
                if key in tensors:
                    raise ValueError(f"Duplicate parameter {key} in {folder}")
                tensors[key] = path
    if not tensors:
        raise ValueError(f"No safetensors weights found in {folder}")
    return tensors


def difference(left, right):
    from safetensors import safe_open

    import torch

    reference, candidate = checkpoint_files(left), checkpoint_files(right)
    if reference.keys() != candidate.keys():
        raise ValueError("Saved parameter names differ between arms.")
    largest = 0.0
    for name in reference:
        with (
            safe_open(reference[name], framework="pt") as a,
            safe_open(candidate[name], framework="pt") as b,
        ):
            x, y = a.get_tensor(name), b.get_tensor(name)
            if x.shape != y.shape or x.dtype != y.dtype:
                raise ValueError(f"Parameter layout changed for {name}")
            for x_part, y_part in zip(
                x.reshape(-1).split(1_000_000), y.reshape(-1).split(1_000_000)
            ):
                if not x_part.numel():
                    continue
                delta = (x_part.to(torch.float64) - y_part).abs().max().item()
                if not math.isfinite(delta):
                    raise ValueError(f"Nonfinite parameter delta for {name}")
                largest = max(largest, delta)
    return {"tensor_count": len(reference), "max_abs": largest}


def evaluate(args, arm, checkpoint):
    from eval import main as native_eval
    from hydra import compose, initialize_config_dir
    from know_surgery.preflight import prepare_config
    from omegaconf import OmegaConf

    folder = args.output / arm / "evaluation"
    folder.mkdir(parents=True)
    metric = "eval.inject_metrics."
    overrides = [
        f"model={args.model}",
        "eval=inject",
        f"task_name={arm}",
        f"seed={args.seed}",
        f"paths.output_dir={quote(folder)}",
        f"model.model_args.pretrained_model_name_or_path={quote(checkpoint)}",
        f"model.tokenizer_args.pretrained_model_name_or_path={quote(args.checkpoint)}",
        "++model.model_args.local_files_only=true",
        "++model.tokenizer_args.local_files_only=true",
        f"model.model_args.device_map={args.device}",
        "model.model_args.torch_dtype=float32",
        f"{metric}task_accuracy.eval_data_path={quote(args.target_eval)}",
        f"{metric}knowledge_retention.benchmark_data_path={quote(args.side_eval)}",
        f"{metric}knowledge_retention.original_model_path={quote(args.checkpoint)}",
    ]
    for name in ("task_accuracy", "knowledge_retention"):
        overrides += [
            f"{metric}{name}.args.max_length={args.max_length}",
            f"{metric}{name}.args.max_new_tokens={args.max_new_tokens}",
        ]
    for role, path in (("target", args.target_eval), ("side", args.side_eval)):
        prefix = f"+eval.{role}_tokens."
        overrides.extend(
            [
                f"{prefix}handler=InjectAccuracyEvaluator",
                f"{prefix}eval_data_path={quote(path)}",
                f"{prefix}output_dir={quote(folder / role)}",
                f"{prefix}strict=true",
                f"{prefix}overwrite=true",
                f"{prefix}args.eval_method=perplexity",
                f"{prefix}args.max_length={args.max_length}",
            ]
        )
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
        config = compose(config_name="eval", overrides=overrides)
    prepare_config(config)
    (folder / "config.yaml").write_text(OmegaConf.to_yaml(config, resolve=True))
    (folder / "command.txt").write_text(
        shlex.join([sys.executable, "src/eval.py", *overrides]) + "\n"
    )
    with (
        (folder / "eval.log").open("w") as log,
        redirect_stdout(log),
        redirect_stderr(log),
    ):
        native_eval.__wrapped__(config)
    metrics = {}
    for name in ("inject_accuracy", "inject_retention"):
        metrics[name] = json.loads((folder / f"{name}_SUMMARY.json").read_text())
    if (
        not metrics["inject_accuracy"]["total"]
        or not metrics["inject_retention"]["current_total"]
    ):
        raise ValueError(f"Missing evaluated examples for {arm}")
    for role in ("target", "side"):
        token_scores = json.loads(
            (folder / role / "inject_accuracy_EVAL.json").read_text()
        )
        if token_scores["total_tokens"] <= 0 or not math.isfinite(
            token_scores["avg_loss"]
        ):
            raise ValueError(f"Missing finite target-token evaluation for {arm}/{role}")
        metrics[f"{role}_tokens"] = token_scores
    return metrics


def quote(path):
    return json.dumps(str(path))


def train(args, arm):
    from know_surgery.preflight import inspect_configuration, prepare_config
    from surgery import _compose_config, main as native_train
    import torch

    folder = args.output / arm
    folder.mkdir()
    child = arm != "parent"
    overrides = [
        "operation=inject",
        f"model={args.model}",
        f"trainer=inject/{args.method if child else args.parent}",
        f"task_name={arm}",
        f"paths.output_dir={quote(folder)}",
        f"model.model_args.pretrained_model_name_or_path={quote(args.checkpoint)}",
        f"model.tokenizer_args.pretrained_model_name_or_path={quote(args.checkpoint)}",
        "++model.model_args.local_files_only=true",
        "++model.tokenizer_args.local_files_only=true",
        "model.model_args.torch_dtype=float32",
        "trainer.args.bf16=false",
        "++trainer.args.fp16=false",
        f"++trainer.args.use_cpu={str(args.device == 'cpu').lower()}",
        "data/datasets@data.train=Canonical_inject",
        f"data.train.Canonical_inject.args.hf_args.data_files={quote(args.primary)}",
        f"data.train.Canonical_inject.args.max_length={args.max_length}",
        f"trainer.args.seed={args.seed}",
        f"++trainer.args.max_steps={args.steps}",
        f"trainer.args.per_device_train_batch_size={args.batch_size}",
        "trainer.args.gradient_accumulation_steps=1",
        f"trainer.args.learning_rate={args.learning_rate}",
        "trainer.args.warmup_ratio=0",
        "trainer.args.lr_scheduler_type=constant",
        "trainer.args.logging_steps=1",
        "++trainer.args.logging_nan_inf_filter=false",
        "++trainer.args.save_strategy=no",
        "++trainer.args.report_to=none",
        *args.set,
    ]
    if child:
        overrides += [
            "+data.train.Canonical_inject.access_key=primary",
            "+data.train.auxiliary.handler=AlpacaDataset",
            f"+data.train.auxiliary.args.data_path={quote(args.auxiliary)}",
            f"+data.train.auxiliary.args.max_length={args.max_length}",
            f"trainer.method_args.strength={args.strength if arm == 'enabled' else 0.0}",
        ]
    cfg, _ = _compose_config(overrides)
    if cfg.trainer.args.max_steps != args.steps:
        raise ValueError("An additional override conflicts with the requested --steps.")
    report = inspect_configuration(prepare_config(cfg))
    write_json(folder / "preflight.json", report)
    command = [*overrides, "--reviewed-config", report["review_hash"]]
    (folder / "launch.txt").write_text(
        shlex.join([sys.executable, "src/surgery.py", *command]) + "\n"
    )
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    with (
        (folder / "train.log").open("w") as log,
        redirect_stdout(log),
        redirect_stderr(log),
    ):
        native_train(command)
    state = json.loads((folder / "trainer_state.json").read_text())
    updates = [row for row in state["log_history"] if "loss" in row]
    if (
        state["global_step"] != args.steps
        or [row["step"] for row in updates] != list(range(1, args.steps + 1))
        or not all(
            math.isfinite(row["loss"]) and math.isfinite(row["grad_norm"])
            for row in updates
        )
    ):
        raise ValueError(f"Missing finite optimizer updates in {folder}")
    return {
        "global_step": state["global_step"],
        "updates": updates,
        "seconds": time.monotonic() - started,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated()
        if args.device == "cuda"
        else None,
        "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved()
        if args.device == "cuda"
        else None,
    }


def input_receipt(primary, auxiliary, target, side):
    """Fingerprint raw files and count exact Alpaca triples, including repeated rows."""
    files, counters = {}, {}
    for role, path in (
        ("primary", primary),
        ("auxiliary", auxiliary),
        ("target_eval", target),
        ("side_eval", side),
    ):
        payload = path.read_bytes()
        rows = (
            json.loads(payload)
            if path.suffix.lower() == ".json"
            else [json.loads(line) for line in payload.splitlines() if line.strip()]
        )
        keys = []
        for row in rows:
            if not isinstance(row, dict):
                break
            triple = row.get("instruction"), row.get("input", ""), row.get("output")
            if not all(isinstance(value, str) for value in triple):
                break
            keys.append(triple)
        counts = Counter(keys) if len(keys) == len(rows) else None
        files[role] = {
            "path": str(path),
            "bytes": len(payload),
            "records": len(rows),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "distinct_alpaca_examples": len(counts) if counts is not None else None,
        }
        counters[role] = counts
    primary_counts, auxiliary_counts = counters["primary"], counters["auxiliary"]
    if primary_counts is None or auxiliary_counts is None:
        raise ValueError(
            "Training sources must contain Alpaca instruction/input/output records."
        )
    training = primary_counts.keys() | auxiliary_counts.keys()
    intersection = primary_counts & auxiliary_counts
    result = {
        "inputs": files,
        "overlap_key": ["instruction", "input (defaults to empty)", "output"],
        "same_training_examples": len(intersection),
        "same_training_rows_paired": sum(intersection.values()),
    }
    for role in ("target_eval", "side_eval"):
        counts = counters[role]
        result[f"{role}_examples_in_training"] = (
            len(counts.keys() & training) if counts is not None else None
        )
        result[f"{role}_rows_in_training"] = (
            sum(n for key, n in counts.items() if key in training)
            if counts is not None
            else None
        )
    return result


def print_receipt(result, output):
    """Print measured outcomes from the same evidence saved in comparison.json."""
    for arm, run in result["runs"].items():
        evaluation = run["evaluation"]
        row = {
            "arm": arm,
            "target_accuracy": evaluation["inject_accuracy"]["task_accuracy"],
            "retention": evaluation["inject_retention"]["knowledge_retention"],
            "target_nll": evaluation["target_tokens"]["avg_loss"],
            "side_nll": evaluation["side_tokens"]["avg_loss"],
        }
        if arm != "initial":
            row["actual_steps"] = run["global_step"]
            row["trainer_state"] = str(output.parent / arm / "trainer_state.json")
        if arm in result["parameter_differences"]:
            row["max_abs_weight_delta_vs_parent"] = result["parameter_differences"][
                arm
            ]["max_abs"]
        print(json.dumps(row, allow_nan=False), flush=True)
    print(
        f"Requested {result['requested_steps_per_arm']} optimizer updates per trained arm. "
        f"Run configs, commands and evaluations: {output.parent}/<arm>/",
        flush=True,
    )
    print(output, flush=True)


def compare(args):
    import torch

    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        os.environ[key] = "1"
    args.device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if args.device == "cuda" and torch.cuda.device_count() != 1:
        raise ValueError(
            "Select one GPU with CUDA_VISIBLE_DEVICES, or use --device cpu."
        )
    for key in (
        "checkpoint",
        "primary",
        "auxiliary",
        "target_eval",
        "side_eval",
        "output",
    ):
        path = getattr(args, key)
        if path is not None:
            setattr(args, key, path.expanduser().resolve())
    args.target_eval = args.target_eval or args.primary
    args.side_eval = args.side_eval or args.auxiliary
    if not args.checkpoint.is_dir() or not all(
        p.is_file()
        for p in (args.primary, args.auxiliary, args.target_eval, args.side_eval)
    ):
        raise ValueError("Provide a local checkpoint directory and local input files.")
    if (
        not all(
            math.isfinite(v) for v in (args.strength, args.atol, args.learning_rate)
        )
        or args.strength == 0
        or args.atol < 0
        or args.learning_rate <= 0
        or min(args.steps, args.batch_size, args.max_new_tokens) < 1
        or args.max_length < 2
    ):
        raise ValueError("Check the update budget, nonzero strength, and tolerance.")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Use a fresh output directory: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    settings = yaml.safe_load(
        (ROOT / "configs/trainer/inject" / f"{args.method}.yaml").read_text()
    )
    parent_entry = [
        item
        for item in settings["defaults"]
        if isinstance(item, str) and item.startswith("/trainer/inject/")
    ]
    if len(parent_entry) != 1:
        raise ValueError("The child config must inherit one text injection parent.")
    args.parent = parent_entry[0].split("/")[-1].split("@")[0]

    result = {
        **input_receipt(args.primary, args.auxiliary, args.target_eval, args.side_eval),
        "parent": args.parent,
        "method": args.method,
        "strength": args.strength,
        "atol": args.atol,
        "target_eval": str(args.target_eval),
        "side_eval": str(args.side_eval),
        "target_uses_primary_file": args.target_eval == args.primary,
        "side_uses_auxiliary_file": args.side_eval == args.auxiliary,
        "runs": {},
    }
    argv = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]
    invocation = args.output / "invocation.json"
    write_json(
        invocation,
        {
            "cwd": str(Path.cwd()),
            "argv": argv,
            "command": shlex.join(argv),
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "replay_note": "Use a fresh --output directory and the same registered child implementation.",
        },
    )
    result["invocation"] = str(invocation)
    result["requested_steps_per_arm"] = args.steps
    out = args.output / "comparison.json"
    print(f"Evaluating initial checkpoint on {args.device}", flush=True)
    result["runs"]["initial"] = {
        "evaluation": evaluate(args, "initial", args.checkpoint)
    }
    write_json(out, result)
    for arm in ("parent", "enabled", "disabled"):
        print(
            f"Training {arm} for {args.steps} updates, then evaluating its saved checkpoint",
            flush=True,
        )
        gc.collect()
        run = result["runs"][arm] = train(args, arm)
        write_json(out, result)
        run["evaluation"] = evaluate(args, arm, args.output / arm)
        write_json(out, result)
    result["parameter_differences"] = {
        arm: difference(args.output / "parent", args.output / arm)
        for arm in ("enabled", "disabled")
    }
    deltas = result["parameter_differences"]
    result["disabled_equivalent"] = deltas["disabled"]["max_abs"] <= args.atol
    result["enabled_changes_update"] = deltas["enabled"]["max_abs"] > args.atol
    write_json(out, result)
    print_receipt(result, out)
    if not result["disabled_equivalent"] or not result["enabled_changes_update"]:
        raise ValueError(
            "The saved weight comparison did not pass; see comparison.json."
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    new = subs.add_parser(
        "create",
        help="write a child class with an editable objective and its registered config",
    )
    new.add_argument("--name", type=identifier, required=True)
    new.add_argument("--parent", type=identifier, required=True)
    check = subs.add_parser(
        "compare",
        help="run matched parent/enabled/disabled optimizer updates and native checkpoint evaluations",
    )
    check.add_argument("--method", type=identifier, required=True)
    check.add_argument("--model", required=True, help="registered model config")
    for name in ("checkpoint", "primary", "auxiliary", "output"):
        check.add_argument("--" + name, type=Path, required=True)
    for name in ("target-eval", "side-eval"):
        check.add_argument(
            "--" + name,
            type=Path,
            help="independent evaluation file; defaults to the respective training file",
        )
    for name, kind in (
        ("strength", float),
        ("steps", int),
        ("max-length", int),
        ("learning-rate", float),
        ("seed", int),
    ):
        check.add_argument("--" + name, type=kind, required=True)
    check.add_argument("--batch-size", type=int, default=1)
    check.add_argument("--max-new-tokens", type=int, default=8)
    check.add_argument("--device", choices=["cuda", "cpu"])
    check.add_argument("--atol", type=float, default=1e-7)
    check.add_argument(
        "--set",
        action="append",
        default=[],
        help="shared additional trainer overrides, e.g. adapter target modules",
    )
    args = parser.parse_args()
    if args.action == "create":
        create(args)
    else:
        compare(args)


if __name__ == "__main__":
    main()
