#!/usr/bin/env python3
"""Preview and preflight an independent native FT edit, and optionally execute it."""

import argparse
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[1]


def write_json(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def positive(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return result


def inspect_run(run, count, review_hash, dataset_name, binding, requested_steps):
    review = read_json(run / "configuration_review.json")
    trace = read_json(run / "run_trace.json")
    requests = read_json(run / "edit_requests_preview.json")
    results = read_json(run / "independent_results.json")
    summary = read_json(run / "independent_SUMMARY.json")
    if (
        review["review_hash"] != review_hash
        or trace["status"] != "success"
        or results["requested_count"] != count
        or results["completed_cases"] != count
        or results["successful_cases"] != count
        or summary["case_count"] != count
        or len(requests) != count
        or len(results["cases"]) != count
    ):
        raise ValueError(
            "Native review, trace or completed edit count does not match the request"
        )
    manifest_file = Path(binding["path"]).with_name("registration.json")
    source_records = None
    if manifest_file.is_file():
        manifest = read_json(manifest_file)
        if manifest.get("dataset") == dataset_name:
            if (
                manifest["cases_sha256"] != binding["sha256"]
                or len(manifest["source_records"]) != binding["count"]
            ):
                raise ValueError(
                    "Registered source record mapping differs from the reviewed data"
                )
            source_records = manifest["source_records"]
    paths = []
    for index, record in enumerate(results["cases"]):
        path = run / "independent_cases" / f"{index:05}" / "edit_EVAL.json"
        evaluation = read_json(path)
        if (
            record["case_index"] != index
            or record["success"] is not True
            or record["edit_result"]["edited_count"] != 1
            or not evaluation["reliability"]["per_example"]
        ):
            raise ValueError(f"Incomplete edit/evaluation for case {index}")
        native = read_json(path.with_name("edit_results.json"))
        metrics = native["result"]["metrics"]
        steps, loss = metrics.get("optimizer_steps"), metrics.get("last_step_loss")
        if (
            native["result"] != record["edit_result"]
            or type(steps) is not int
            or steps != requested_steps
            or type(loss) not in (float, int)
            or not math.isfinite(loss)
        ):
            raise ValueError(
                f"Invalid native optimizer step count or final-step loss for case {index}"
            )
        request = requests[index]
        target = evaluation["reliability"]["per_example"][0]
        if (target["prompt"], target["expected"]) != (
            request["prompt"],
            request["target_new"],
        ):
            raise ValueError(f"Target evaluation does not match edit {index}")
        for metric, field in (
            ("generalization", "rephrase_prompts"),
            ("locality", "locality_inputs"),
        ):
            items = request.get(field)
            if metric == "generalization":
                expected = [
                    (question, request["target_new"]) for question in items or []
                ]
            else:
                expected = [
                    (probe["prompt"], probe["ground_truth"])
                    for group in (items or {}).values()
                    for probe in group
                ]
            actual = [
                (row["prompt"], row["expected"])
                for row in evaluation[metric]["per_example"]
            ]
            if sorted(expected) != sorted(actual):
                raise ValueError(
                    f"{metric} probes differ from the reviewed edit at case {index}"
                )
        entry = {
            "case_index": index,
            "evaluation": str(path),
            "optimizer_steps": steps,
            "last_step_loss": loss,
        }
        if source_records is not None:
            entry.update(
                source_file=manifest["source"],
                source_sha256=manifest["source_sha256"],
                source_line=source_records[index]["line"],
                source_id=source_records[index]["id"],
            )
        paths.append(entry)
    return {
        "completed_cases": results["completed_cases"],
        "evaluations": paths,
        "summary": str(run / "independent_SUMMARY.json"),
        "metrics": summary["metrics"],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--dataset",
        required=True,
        help="Registered edit data selection with a bound local file",
    )
    p.add_argument("--model", required=True, help="Registered model configuration")
    p.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Local model and tokenizer directory",
    )
    p.add_argument(
        "--cases",
        type=positive,
        required=True,
        help="Number of independent cases, in source order",
    )
    p.add_argument(
        "--steps", type=positive, required=True, help="Native FT updates per case"
    )
    p.add_argument(
        "--max-length",
        type=positive,
        required=True,
        help="Adapter/FT token limit and generation cap",
    )
    p.add_argument("--seed", type=int, required=True)
    p.add_argument(
        "--layers", nargs="+", type=int, help="Optional model-specific layer indices"
    )
    p.add_argument(
        "--output-dir", type=Path, required=True, help="New directory for this attempt"
    )
    p.add_argument(
        "--timeout",
        type=positive,
        default=300,
        help="Overall foreground timeout in seconds",
    )
    p.add_argument(
        "--execute",
        action="store_true",
        help="Execute this authorized budget after valid preflight",
    )
    args = p.parse_args()
    if args.max_length < 2 or not args.checkpoint.is_dir():
        p.error(
            "Expected --max-length >= 2 and an existing local --checkpoint directory"
        )
    if not all(
        re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", x)
        for x in (args.dataset, args.model)
    ):
        p.error("Expected registered model and dataset names")
    config = ROOT / "configs/data/datasets" / f"{args.dataset}.yaml"
    selection = yaml.safe_load(config.read_text(encoding="utf-8"))
    if len(selection) != 1:
        p.error("Expected a selection with one edit adapter")
    adapter_key = next(iter(selection))
    out = args.output_dir.resolve()
    run = out / "run"
    checkpoint = json.dumps(str(args.checkpoint.resolve()), ensure_ascii=False)
    base = [
        sys.executable,
        "src/surgery.py",
        "operation=edit",
        f"model={args.model}",
        "trainer=edit/FT",
        f"data/datasets@data.edit={args.dataset}",
        f"++data.edit.{adapter_key}.args.max_length={args.max_length}",
        f"model.model_args.pretrained_model_name_or_path={checkpoint}",
        f"model.tokenizer_args.pretrained_model_name_or_path={checkpoint}",
        f"paths.output_dir={json.dumps(str(run), ensure_ascii=False)}",
        "task_name=local_edit",
        "edit_type=independent",
        f"max_edits={args.cases}",
        "save_edited_model=false",
        "trainer.args.bf16=false",
        f"trainer.args.seed={args.seed}",
        f"trainer.method_args.num_steps={args.steps}",
        f"++trainer.method_args.max_length={args.max_length}",
        f"eval.edit.metrics.long_form.args.max_new_tokens={args.max_length}",
    ]
    if args.layers is not None:
        base.append(f"trainer.method_args.layers={json.dumps(args.layers)}")
    try:
        out.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        p.error(f"Choose a fresh --output-dir for this attempt: {out}")
    deadline = time.monotonic() + args.timeout
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    report = {
        "status": "started",
        "stages": [],
        "steps_per_case_requested": args.steps,
        "cases_requested": args.cases,
        "seed": args.seed,
        "max_length": args.max_length,
        "cuda_visible_devices": env.get("CUDA_VISIBLE_DEVICES"),
    }

    def invoke(stage, flags, filename):
        cmd = [*base, *flags]
        entry = {"stage": stage, "argv": cmd}
        report["stages"].append(entry)
        start = time.monotonic()
        try:
            with (
                (out / filename).open("w") as stdout,
                (out / f"{stage}.stderr").open("w") as stderr,
            ):
                result = subprocess.run(
                    cmd,
                    cwd=ROOT,
                    env=env,
                    stdout=stdout,
                    stderr=stderr,
                    timeout=max(0, deadline - start),
                )
            entry["exit_code"] = result.returncode
            if result.returncode:
                raise ValueError(
                    f"{stage} failed; inspect {out / (stage + '.stderr')} and {out / filename}"
                )
        except subprocess.TimeoutExpired:
            entry["timed_out"] = True
            raise
        finally:
            entry["seconds"] = time.monotonic() - start

    try:
        invoke("preview", ["--cfg", "job"], "preview.yaml")
        invoke("preflight", ["--preflight"], "preflight.json")
        pre = read_json(out / "preflight.json")
        digest = pre["review_hash"]
        data = [
            item
            for item in pre["datasets"]
            if item["key"] == f"data.edit.{adapter_key}.args.data_path"
        ]
        if (
            pre["valid"] is not True
            or not re.fullmatch(r"[0-9a-f]{64}", digest)
            or pre["method"] != "FTEditor"
            or len(data) != 1
            or data[0]["count"] < args.cases
        ):
            raise ValueError(
                "Invalid review, data binding, or insufficient source records"
            )
        report["review_hash"] = digest
        flags = ["--reviewed-config", digest]
        replay = [
            "#!/bin/sh",
            "set -eu",
            "cd " + shlex.quote(str(ROOT)),
            "export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1",
        ]
        if "CUDA_VISIBLE_DEVICES" in env:
            replay.append(
                "export CUDA_VISIBLE_DEVICES="
                + shlex.quote(env["CUDA_VISIBLE_DEVICES"])
            )
        (out / "reproduce.sh").write_text(
            "\n".join([*replay, shlex.join([*base, *flags])]) + "\n"
        )
        report["status"] = "preflight_only"
        if args.execute:
            invoke("execution", flags, "execution.stdout")
            report.update(
                inspect_run(run, args.cases, digest, args.dataset, data[0], args.steps)
            )
            report["status"] = "completed"
    except (OSError, ValueError, TypeError, KeyError, subprocess.TimeoutExpired) as exc:
        report.update(status="failed", error=str(exc))
        p.exit(1, f"{exc}\n")
    finally:
        write_json(out / "receipt.json", report)
        print(out / "receipt.json")


if __name__ == "__main__":
    main()
