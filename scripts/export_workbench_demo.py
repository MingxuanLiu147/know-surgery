"""Publish a small, read-only snapshot of the measured four-case Workbench run."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
PUBLIC_MODEL = "Qwen/Qwen2.5-7B-Instruct"
COMMAND = (
    "python src/surgery.py --config-name=surgery.yaml operation=edit "
    "experiment=edit/counterfact/workbench "
    "task_name=counterfact_anyedit_workbench ++trainer.args.seed=42"
)


def export(source: Path, output: Path) -> dict:
    """Copy real measurements and record every source hash and path substitution."""
    source, output = source.resolve(), output.resolve()
    if source == output or source.is_relative_to(output):
        raise ValueError("The public snapshot must be separate from source evidence.")
    trace = json.loads((source / "run_trace.json").read_text())
    index = json.loads((source / "independent_results.json").read_text())
    config = yaml.safe_load((source / "resolved_config.yaml").read_text())
    if trace.get("status") not in {"success", "completed"}:
        raise ValueError("Only a completed experiment can become a saved example.")
    if (
        index.get("requested_count") != 4
        or index.get("successful_cases") != 4
        or index.get("edit_type") != "independent"
        or sorted(item["case_index"] for item in index["cases"]) != list(range(4))
        or config["trainer"]["handler"] != "AnyEditEditor"
        or config["max_edits"] != 4
    ):
        raise ValueError("Expected four completed independent AnyEdit cases.")
    model_paths = {
        config["model"][component]["pretrained_model_name_or_path"]
        for component in ("model_args", "tokenizer_args")
    }
    if not all(Path(value).name == "Qwen2.5-7B-Instruct" for value in model_paths):
        raise ValueError("The source model is not the published Qwen2.5-7B preset.")

    def portable(value):
        if isinstance(value, dict):
            return {
                key: COMMAND if key == "invocation_command" else portable(item)
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [portable(item) for item in value]
        if not isinstance(value, str):
            return value
        if value in model_paths:
            return PUBLIC_MODEL
        for model_path in model_paths:
            if model_path.startswith("/"):
                value = value.replace(model_path, PUBLIC_MODEL)
        value = value.replace(str(ROOT) + "/", "")
        if value == str(ROOT):
            return "."
        if value.startswith("/"):
            return "<local>/" + Path(value).name
        return value

    names = [
        "run_trace.json",
        "resolved_config.yaml",
        "input_manifest.json",
        "environment.json",
        "independent_results.json",
        "independent_SUMMARY.json",
        "public_summary.json",
        "model_configuration.json",
    ]
    for case in index["cases"]:
        prefix = f"independent_cases/{case['case_index']:05d}"
        for name in (
            "edit_EVAL.json",
            "edit_SUMMARY.json",
            "edit_inline_SUMMARY.json",
            "edit_inline_eval.json",
            "edit_results.json",
            "edit_requests_preview.json",
        ):
            relative = f"{prefix}/{name}"
            if (source / relative).is_file():
                names.append(relative)
        if not all(
            (source / prefix / name).is_file()
            for name in ("edit_EVAL.json", "edit_SUMMARY.json")
        ):
            raise ValueError(f"Missing native evaluation artifacts for {prefix}.")
    manifest = {
        "source_run": source.name,
        "source_files": [],
        "snapshot_kind": "measured_read_only_example",
        "transformations": [
            "Local model paths replaced with the public model ID.",
            "Repository paths made relative; other absolute paths reduced to <local>/basename.",
            "The command is a same-recipe example; reproducing measurements requires the checkpoint configuration in model_configuration.json. Numeric metrics and predictions are unchanged.",
        ],
        "portable_command": COMMAND,
        "command_kind": "recipe_example_requires_matching_model_configuration",
        "original_command_sha256": hashlib.sha256(
            (source / "command.txt").read_bytes()
        ).hexdigest(),
    }
    published = {}
    for name in names:
        raw = (source / name).read_bytes()
        payload = portable(
            yaml.safe_load(raw) if name.endswith(".yaml") else json.loads(raw)
        )
        rendered = (
            yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
            if name.endswith(".yaml")
            else json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
        ).encode()
        content = rendered.decode()
        if re.search(
            r"/(?:home|netdisk|netcache|mnt/(?:userdata|usercache)|Users|tmp)/", content
        ):
            raise ValueError(f"Private absolute path remains in {name}.")
        if re.search(
            r'"(?:password|api_key|access_token|refresh_token|authorization)"\s*:\s*"[^"\s]+"',
            content,
            re.I,
        ):
            raise ValueError(f"Credential-like field remains in {name}.")
        if re.search(
            r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+", content
        ):
            raise ValueError(f"JWT-like value remains in {name}.")
        if re.search(
            r"\bsk-[A-Za-z0-9_-]{16,}|(?:OPENAI|DEEPSEEK|ANTHROPIC)_API_KEY\s*=\s*\S+",
            content,
        ):
            raise ValueError(f"Provider credential remains in {name}.")
        published[name] = rendered
        manifest["source_files"].append(
            {
                "path": name,
                "source_sha256": hashlib.sha256(raw).hexdigest(),
                "published_sha256": hashlib.sha256(rendered).hexdigest(),
            }
        )
    output.mkdir(parents=True, exist_ok=True)
    for name, content in published.items():
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    (output / "command.txt").write_text(
        "# Same-recipe example; match model_configuration.json to reproduce measurements.\n"
        + COMMAND
        + "\n"
    )
    (output / "public_export_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "demos/editing/counterfact_anyedit/results",
    )
    args = parser.parse_args()
    exported = export(args.source, args.output)
    print(
        json.dumps(
            {
                "source_run": exported["source_run"],
                "files": len(exported["source_files"]),
            }
        )
    )
