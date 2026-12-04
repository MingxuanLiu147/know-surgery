#!/usr/bin/env python3
"""Compose and preflight local text training, then optionally run and measure one native step."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import shlex
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def save(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def call(command, folder, stage):
    """Keep complete native output and a replayable argument vector, also on failure."""
    save(folder / f"{stage}.argv.json", command)
    with (
        (folder / f"{stage}.stdout").open("w") as out,
        (folder / f"{stage}.stderr").open("w") as err,
    ):
        code = subprocess.run(command, cwd=ROOT, stdout=out, stderr=err).returncode
    if code and stage != "preflight":
        raise RuntimeError(f"{stage} exited {code}. See {folder / (stage + '.stderr')}")
    return code


def prepare(args, folder):
    from know_surgery.data_contract import normalize_record
    from know_surgery.unlearning_roles import read_records

    sources = (
        {"train": args.input}
        if args.operation == "inject"
        else {"forget": args.forget, "retain": args.retain}
    )
    manifests, probes, datasets = {}, {}, {}
    for role, source in sources.items():
        if not source:
            raise ValueError(f"Missing input for {role}")
        rows, identity = read_records(source)
        cases = []
        for index, row in enumerate(rows):
            record = normalize_record(row, args.operation, index=index, role=role)
            answer = record["target_new" if role == "train" else "target_old"]
            cases.append(
                {
                    **record,
                    "question": record["prompt"],
                    "answer": answer,
                    "instruction": record["prompt"],
                    "output": answer,
                }
            )
        # Original QA files stay bound byte-for-byte where they already fit the native adapter.
        native = Path(source).resolve()
        if role == "train" or any(
            "question" not in row
            or "answer" not in row
            or row["question"] != case["question"]
            or row["answer"] != case["answer"]
            for row, case in zip(rows, cases)
        ):
            native = folder / f"{role}.jsonl"
            native.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in cases)
            )
        manifests[role] = {"source": identity, "bound": read_records(native)[1]}
        datasets[role] = native
        probes[role] = cases[: args.num_cases]
    if args.operation == "inject" and args.retain:
        rows, identity = read_records(args.retain)
        probes["retain"] = []
        for index, row in enumerate(rows[: args.num_cases]):
            # Held-out QA probes never enter the training dataset.
            case = normalize_record(row, "unlearning", index=index, role="retain")
            probes["retain"].append(
                {**case, "question": case["prompt"], "answer": case["target_old"]}
            )
        manifests["retain_probe"] = {"source": identity}
    save(folder / "sources.json", manifests)
    save(folder / "probes.json", probes)
    return datasets, probes


def native_command(args, folder, datasets, batch):
    method = args.method or ("FT" if args.operation == "inject" else "GradDiff")
    if (args.operation, method) not in {
        ("inject", "FT"),
        ("unlearning", "GradDiff"),
        ("unlearning", "GradAscent"),
    }:
        raise ValueError(
            "This one-step recipe supports FT injection and GradDiff or GradAscent unlearning."
        )
    cmd = [
        sys.executable,
        "src/surgery.py",
        f"operation={args.operation}",
        f"model={args.model_id}",
        "trainer=" + ("inject/" if args.operation == "inject" else "") + method,
        "~eval",
        f"task_name=bounded_{args.operation}",
        f"++max_train_samples={args.num_cases}",
    ]
    overrides = {
        "model.model_args.pretrained_model_name_or_path": str(args.model),
        "model.tokenizer_args.pretrained_model_name_or_path": str(args.model),
        "model.model_args.torch_dtype": "float32",
        "paths.output_dir": str(folder / "model"),
        "trainer.args.seed": args.seed,
        "trainer.args.per_device_train_batch_size": batch,
        "trainer.args.gradient_accumulation_steps": 1,
        "trainer.args.learning_rate": args.learning_rate,
        "trainer.args.optim": "adamw_torch",
        "trainer.args.warmup_ratio": 0.0,
        "trainer.args.warmup_steps": 0,
        "trainer.args.lr_scheduler_type": "constant",
        "trainer.args.max_steps": 1,
        "trainer.args.save_strategy": "steps",
        "trainer.args.save_steps": 1,
        "trainer.args.save_only_model": False,
        "trainer.args.do_eval": False,
        "trainer.args.eval_on_start": False,
        "trainer.args.gradient_checkpointing": False,
        "trainer.args.bf16": False,
        "trainer.args.bf16_full_eval": False,
        "trainer.args.report_to": "none",
        "trainer.args.logging_steps": 1,
        "trainer.args.use_cpu": args.device == "cpu",
        "trainer.args.dataloader_num_workers": 0,
    }
    for role, path in datasets.items():
        adapter = "Canonical_inject" if role == "train" else f"Canonical_{role}"
        cmd.append(f"data/datasets@data.{role}={adapter}")
        overrides[f"data.{role}.{adapter}.args.hf_args.data_files"] = str(path)
        overrides[f"data.{role}.{adapter}.args.max_length"] = args.max_length
    return cmd + [
        f"++{key}={json.dumps(val, ensure_ascii=False)}"
        for key, val in overrides.items()
    ]


def inspect_native(command, folder):
    call([*command, "--cfg", "job"], folder, "compose")
    code = call([*command, "--preflight"], folder, "preflight")
    report = json.loads((folder / "preflight.stdout").read_text())
    save(folder / "preflight.json", report)
    if (code == 0) != report["valid"]:
        raise RuntimeError("Native preflight status does not match its exit code")
    return report


def propose(args, folder, command_inputs, report, probes):
    """Record one possible resolution; keep the original scope and decision intact."""
    from know_surgery.unlearning_roles import read_records

    bad = {item["retain_index"] for item in report["role_audit"]["conflicts"]}
    rows, _ = read_records(command_inputs["retain"])
    proposed = [r for i, r in enumerate(rows) if i not in bad]
    proposal = folder / "proposed"
    proposal.mkdir()
    change = {
        "policy": "Review removing the conflicting rows from the retain input; confirm which role owns them.",
        "excluded_retain_indices": sorted(bad),
        "original_preserved": True,
        "executed": False,
    }
    if proposed:
        corrected = proposal / "retain.jsonl"
        corrected.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in proposed)
        )
        inputs = {**command_inputs, "retain": corrected}
        cfg = native_command(args, proposal, inputs, len(probes["forget"]))
        change["preflight_valid"] = inspect_native(cfg, proposal)["valid"]
        change["retain_source"] = read_records(corrected)[1]
    else:
        change["requires"] = (
            "Supply a reviewed, nonempty disjoint retain set and rerun preview."
        )
    save(proposal / "changes.json", change)


def measure(args, folder, probes):
    import torch
    from transformers import AutoTokenizer
    from evaluate_unlearning_local import (
        BOUNDARY_CONTRACT,
        _evaluate_split,
        _load_model,
    )

    device = torch.device(
        "cuda" if args.device != "cpu" and torch.cuda.is_available() else "cpu"
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    result = {
        "metric": "target-token NLL on fixed raw QA prompts, including EOS",
        "boundary": BOUNDARY_CONTRACT,
        "scope": "bounded supplied rows",
        "device": str(device),
    }
    hashes = {}
    for phase, model_path in (("before", args.model), ("after", folder / "model")):
        model = _load_model(str(model_path), device)
        hashes[phase] = {
            name: hashlib.sha256(
                param.detach().cpu().contiguous().numpy().data
            ).hexdigest()
            for name, param in model.named_parameters()
            if param.requires_grad
        }
        result[phase] = {}
        for role, rows in probes.items():
            scores = _evaluate_split(model, tokenizer, rows, args.max_length, device)
            for score, row in zip(scores["per_example"], rows):
                score["id"] = row["id"]
            result[phase][role] = scores
        del model
    result["change"] = {
        r: result["after"][r]["mean_target_nll"]
        - result["before"][r]["mean_target_nll"]
        for r in probes
    }
    save(folder / "metrics.json", result)
    return parameter_change(hashes["before"], hashes["after"])


def parameter_change(before, after):
    if not before or before.keys() != after.keys():
        raise ValueError(
            "The base and saved full model must have identical trainable parameter names"
        )
    changed = [name for name in before if before[name] != after[name]]
    if not changed:
        raise ValueError(
            "No trainable parameter changed after the reported optimizer step"
        )
    name = changed[0]
    return {
        "compared": len(before),
        "changed": len(changed),
        "example": name,
        "before_sha256": before[name],
        "after_sha256": after[name],
    }


def observed_update(trainer):
    for entry in trainer["log_history"]:
        if entry.get("step") == 1 and "grad_norm" in entry:
            lr, norm = entry["learning_rate"], entry["grad_norm"]
            if math.isfinite(lr) and lr > 0 and math.isfinite(norm) and norm > 0:
                return {"actual_learning_rate": lr, "grad_norm": norm}
    raise ValueError(
        "No positive finite learning rate and gradient norm were observed on step one"
    )


def run(args, folder):
    started = time.monotonic()
    bindings, probes = prepare(args, folder)
    batch = len(probes.get("train", probes.get("forget")))
    cmd = native_command(args, folder, bindings, batch)
    report = inspect_native(cmd, folder)
    status = {
        "status": "preflight" if report["valid"] else "blocked",
        "executed": False,
        "review_hash": report["review_hash"],
        "role_counts": {k: len(v) for k, v in probes.items()},
        "plan": {
            "seed": args.seed,
            "max_length": args.max_length,
            "max_steps": 1,
            "batch": batch,
            "gradient_accumulation_steps": 1,
            "learning_rate": args.learning_rate,
            "precision": "float32",
            "evaluation": "Fixed supplied QA by role, target-token NLL before/after (token-weighted, including EOS).",
        },
    }
    save(folder / "receipt.json", status)
    if not report["valid"]:
        if (report.get("role_audit") or {}).get("conflicts"):
            propose(args, folder, bindings, report, probes)
        return 2
    if not args.execute:
        return 0
    status.update(status="training", executed=True)
    save(folder / "receipt.json", status)
    call([*cmd, "--reviewed-config", report["review_hash"]], folder, "train")
    train_rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )
    model = folder / "model"
    trace = json.loads((model / "run_trace.json").read_text())
    checkpoint = model / "checkpoint-1"
    trainer = json.loads((checkpoint / "trainer_state.json").read_text())
    import torch

    optim = torch.load(
        checkpoint / "optimizer.pt", weights_only=True, map_location="cpu"
    )
    steps = sorted({int(v["step"]) for v in optim["state"].values()})
    if trace["status"] != "success" or trainer["global_step"] != 1 or steps != [1]:
        raise ValueError("Missing evidence of exactly one native optimizer update")
    optimizer_receipt = {
        "path": str(checkpoint / "optimizer.pt"),
        "bytes": (checkpoint / "optimizer.pt").stat().st_size,
        "parameter_states": len(optim["state"]),
        "observed_steps": steps,
    }
    del optim
    optimizer_receipt.update(observed_update(trainer))
    optimizer_receipt["parameters"] = measure(args, folder, probes)
    status.update(
        status="verified_smoke",
        executed=True,
        global_step=trainer["global_step"],
        optimizer=optimizer_receipt,
        resources={
            "train_seconds": trace["runtime_seconds"],
            "peak_cuda_memory": trace["peak_cuda_memory"],
            "max_child_rss_bytes_through_training": train_rss,
            "wall_seconds_including_evaluation": time.monotonic() - started,
        },
        metrics=str(folder / "metrics.json"),
    )
    save(folder / "receipt.json", status)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operation", choices=["inject", "unlearning"], required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--model-id", required=True, help="Registered local model configuration"
    )
    parser.add_argument("--input", type=Path, help="Injection QA data (JSON/JSONL)")
    parser.add_argument("--forget", type=Path)
    parser.add_argument(
        "--retain",
        type=Path,
        help="Required for unlearning; optional held-out injection probes",
    )
    parser.add_argument("--method")
    parser.add_argument("--device", choices=["auto", "cpu"], default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--num-cases", type=int, choices=[1, 2], default=2, help="Maximum rows per role"
    )
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="New directory for the full receipt",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Authorize exactly one native optimizer update after preflight",
    )
    args = parser.parse_args()
    if (
        not args.model.is_dir()
        or args.max_length < 3
        or not 0 < args.learning_rate < float("inf")
    ):
        parser.error(
            "Supply a local checkpoint directory, length >= 3 and a positive finite learning rate"
        )
    if (args.operation == "unlearning" and args.input) or (
        args.operation == "inject" and args.forget
    ):
        parser.error(
            "Choose --input for injection or --forget and --retain for unlearning"
        )
    args.model = args.model.resolve()
    os.environ.update(
        HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1"
    )
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    folder = args.output_dir.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    # Replay from the same input working directory into a fresh destination.
    argv = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]
    save(
        folder / "invocation.json",
        {
            "cwd": str(Path.cwd()),
            "argv": argv,
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
    )
    replay = list(argv[:2])
    it = iter(argv[2:])
    for token in it:
        if token == "--output-dir":
            next(it)
        elif not token.startswith("--output-dir="):
            replay.append(token)
    replay_file = folder / "replay.sh"
    replay_file.write_text(
        "#!/bin/sh\nset -eu\ncd "
        + shlex.quote(str(Path.cwd()))
        + "\nexec "
        + shlex.join(replay)
        + ' --output-dir "${1:?supply a fresh output directory}"\n'
    )
    replay_file.chmod(0o755)
    try:
        return run(args, folder)
    except Exception as exc:
        receipt = folder / "receipt.json"
        state = (
            json.loads(receipt.read_text()) if receipt.exists() else {"executed": False}
        )
        save(receipt, {**state, "status": "failed", "error": str(exc)})
        save(folder / "failure.json", {"error": str(exc), "type": type(exc).__name__})
        raise
    finally:
        print(folder, flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
