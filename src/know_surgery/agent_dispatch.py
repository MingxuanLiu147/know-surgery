"""Allowlisted Skills and their bounded local dispatcher."""

from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any
from .providers import REMOTE

SKILLS = {
    "inspect_repo": ("inspect", {}),
    "setup_env": ("environment", {}),
    "plan_surgery": (
        "plan",
        {
            "intent": "string",
            "operation": "string",
            "modality": "string",
            "model_id": "string",
            "dataset_id": "string",
            "methods": "string",
            "num_cases": "integer",
            "cases": "string",
        },
    ),
    "normalize_knowledge": (
        "normalize",
        {
            "input": "string",
            "operation": "string",
            "knowledge_type": "string",
            "role": "string",
        },
    ),
    "build_cases": ("build-cases", {"input": "string", "operation": "string"}),
    "smoke_test": (
        "smoke",
        {"plan": "string", "method": "string", "execute": "boolean"},
    ),
    "run_edit": (
        "run-operation",
        {"plan": "string", "method": "string", "execute": "boolean"},
    ),
    "run_inject": (
        "run-operation",
        {"plan": "string", "method": "string", "execute": "boolean"},
    ),
    "run_unlearn": (
        "run-operation",
        {"plan": "string", "method": "string", "execute": "boolean"},
    ),
    "aggregate_results": ("aggregate", {"run_dirs": "array"}),
    "generate_report": ("report", {"input": "string"}),
    "reproduce_run": ("reproduce", {"run_dir": "string"}),
}
REQUIRED = {
    "plan_surgery": ["intent"],
    "normalize_knowledge": ["input", "operation"],
    "build_cases": ["input", "operation"],
    "aggregate_results": ["run_dirs"],
    "generate_report": ["input"],
    "reproduce_run": ["run_dir"],
    **{
        key: ["plan"] for key in ("smoke_test", "run_edit", "run_inject", "run_unlearn")
    },
}

CONFIGURATION_READ_SKILLS = {
    "inspect_repo",
    "setup_env",
    "aggregate_results",
    "generate_report",
    "reproduce_run",
}
CONFIGURATION_TOOLS = {
    "preview_configuration": ("preview", {}),
    "run_configuration": ("run", {}),
}


def tool_definitions(*, configured: bool = False) -> list[dict[str, Any]]:
    """Return provider schemas for the implemented autonomous subset of Skills."""
    skills = (
        {
            **{
                name: value
                for name, value in SKILLS.items()
                if name in CONFIGURATION_READ_SKILLS
            },
            **CONFIGURATION_TOOLS,
        }
        if configured
        else SKILLS
    )
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": (
                    "Inspect the caller's exact composed workbench configuration."
                    if name == "preview_configuration"
                    else "Execute the caller's exact workbench configuration once and return its run/result IDs."
                    if name == "run_configuration"
                    else f"Run the project {name.replace('_', '-')} Skill and return its actual observation."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        key: {
                            "type": kind,
                            **(
                                {"items": {"type": "string"}} if kind == "array" else {}
                            ),
                        }
                        for key, kind in fields.items()
                    },
                    "required": REQUIRED.get(name, []),
                    "additionalProperties": False,
                },
            },
        }
        for name, (_, fields) in skills.items()
    ]


class SkillDispatcher:
    def _path(self, raw: str) -> Path:
        candidate = (self.root / raw).resolve()
        # Skills may read knowledge inputs and run artifacts, never server secrets.
        if not any(
            candidate.is_relative_to(self.root / name)
            for name in ("data", "examples", "artifacts", "saves")
        ):
            raise ValueError(
                "Input must be inside data/, examples/, artifacts/ or saves/."
            )
        if any(part.startswith(".") for part in candidate.relative_to(self.root).parts):
            raise ValueError("Hidden input paths are not allowed.")
        if not candidate.exists():
            raise ValueError("Input path does not exist.")
        return candidate

    def _process(self, argv: list[str], log: Path) -> int:
        env = {
            **os.environ,
            "PYTHONPATH": str(self.root / "src") + os.pathsep + str(self.root),
        }
        if self.cuda is not None:
            env["CUDA_VISIBLE_DEVICES"] = self.cuda
        for key in (name for spec in REMOTE.values() for name in spec[1:4]):
            env.pop(key, None)
        with tempfile.TemporaryFile(
            mode="w+", encoding="utf-8", errors="replace"
        ) as stream:
            try:
                proc = subprocess.Popen(
                    argv,
                    cwd=self.root,
                    env=env,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                while proc.poll() is None:
                    if self.cancelled.is_set() or time.monotonic() >= self.deadline:
                        os.killpg(proc.pid, signal.SIGTERM)
                        try:
                            proc.wait(timeout=3)
                        except subprocess.TimeoutExpired:
                            os.killpg(proc.pid, signal.SIGKILL)
                            proc.wait()
                        raise TimeoutError(
                            "Session cancelled or time budget exhausted."
                        )
                    self.cancelled.wait(0.1)
            finally:
                stream.seek(0)
                with log.open("w") as output:
                    for line in stream:
                        output.write(self._clean(line))
        return proc.returncode

    def dispatch(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Execute an allowlisted Skill with arguments validated before process launch."""
        if self.configuration is not None:
            if name in CONFIGURATION_TOOLS:
                if not isinstance(arguments, dict) or arguments:
                    raise ValueError(
                        "Configuration tools accept no parameter overrides."
                    )
                if (
                    hashlib.sha256(self.configuration_path.read_bytes()).hexdigest()
                    != self.configuration_hash
                ):
                    raise ValueError(
                        "The session configuration changed; start a new session."
                    )
                if name == "preview_configuration":
                    return {
                        "status": "passed",
                        "returncode": 0,
                        "command": (self.configuration_preview or {}).get("command"),
                        "observation": self.configuration_preview,
                    }
                if not self.allow_execute:
                    raise ValueError(
                        "Execution was not enabled by the caller. / 用户尚未开启执行。"
                    )
                if self.configuration_runner is None:
                    raise ValueError("No configured execution handler is available.")
                if self.cancelled.is_set() or time.monotonic() >= self.deadline:
                    raise TimeoutError("Session cancelled or time budget exhausted.")
                if self.configuration_result is None:
                    self.configuration_result = self.configuration_runner(self)
                return self.configuration_result
            if name not in CONFIGURATION_READ_SKILLS:
                raise ValueError(
                    "This session uses the workbench configuration; change it in the workbench to run a different task."
                )
        if name not in SKILLS or not isinstance(arguments, dict):
            raise ValueError("Unknown Skill or invalid arguments.")
        command, fields = SKILLS[name]
        if (
            set(arguments) - fields.keys()
            or set(REQUIRED.get(name, [])) - arguments.keys()
        ):
            raise ValueError("Unexpected or missing Skill argument.")
        types = {"string": str, "integer": int, "boolean": bool, "array": list}
        for key, value in arguments.items():
            if type(value) is not types[fields[key]]:
                raise ValueError(f"Invalid argument type: {key}")
        arguments = dict(arguments)
        if name == "plan_surgery" and self.modality is not None:
            if arguments.get("modality", self.modality) != self.modality:
                raise ValueError(
                    "Plan modality conflicts with the selected session modality."
                )
            arguments["modality"] = self.modality
        for key in ("input", "plan", "run_dir", "cases"):
            if key in arguments:
                arguments[key] = str(self._path(arguments[key]).relative_to(self.root))
        if "run_dirs" in arguments:
            arguments["run_dirs"] = [
                str(self._path(p).relative_to(self.root)) for p in arguments["run_dirs"]
            ]
        if arguments.get("num_cases", 1) > self.max_cases:
            raise ValueError("Requested cases exceed the session limit.")
        plan_hash = None
        methods = []
        if "plan" in arguments:
            path = self._path(arguments["plan"])
            if path not in self.plans:
                raise ValueError("Use a plan generated in this session.")
            plan = json.loads(path.read_text())
            if plan["num_cases"] > self.max_cases:
                raise ValueError("Plan exceeds the session case limit.")
            plan_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            methods = (
                [arguments["method"]] if arguments.get("method") else plan["methods"]
            )
            if any(m not in plan["methods"] for m in methods):
                raise ValueError("Method is outside the session plan.")
        execute = arguments.get("execute", False)
        if execute and not self.allow_execute:
            raise ValueError(
                "This session permits preview only; execution was not enabled by its caller."
            )
        if name.startswith("run_"):
            arguments["operation"] = {
                "run_edit": "edit",
                "run_inject": "inject",
                "run_unlearn": "unlearning",
            }[name]
            if execute and any((plan_hash, m) not in self.smokes for m in methods):
                raise ValueError(
                    "First complete a run of at most 2 records for this plan and each method. "
                    "Injection and unlearning use 1 training step for this prerequisite."
                )
        index = len(self.trace["calls"]) + 1
        output = self.directory / f"{index:03d}_{name}.json"
        if name in {"normalize_knowledge", "build_cases"}:
            output = output.with_suffix(".jsonl")
        argv = [sys.executable, "scripts/skill_runtime.py", command]
        for key, value in arguments.items():
            if key == "run_dirs":
                argv.extend(value)
            elif isinstance(value, bool):
                if value:
                    argv.append("--" + key)
            else:
                argv.extend(["--" + key.replace("_", "-"), str(value)])
        if "plan" in arguments:
            argv.extend(
                ["--timeout", str(max(1, int(self.deadline - time.monotonic())))]
            )
        if name == "generate_report":
            argv.extend(
                [
                    "--json-output",
                    str(output),
                    "--markdown-output",
                    str(output.with_suffix(".md")),
                ]
            )
        else:
            argv.extend(["--output", str(output)])
        if execute:
            preview = [part for part in argv if part != "--execute"]
            preview[-1] = str(output.with_suffix(".compose.json"))
            if self._process(preview, output.with_suffix(".compose.log")) != 0:
                raise ValueError(
                    "Configuration preview failed; inspect the compose log."
                )
        code = self._process(argv, output.with_suffix(".log"))
        payload = None
        if output.is_file() and output.suffix == ".json":
            payload = json.loads(output.read_text())
        if name == "plan_surgery" and code == 0:
            if payload["num_cases"] > self.max_cases:
                raise ValueError(
                    "Inferred plan exceeds session case limit; supply num_cases explicitly."
                )
            # Session-specific task names prevent stale runs from satisfying prerequisites.
            payload["overrides"]["task_name"] = f"agent_{self.id}_{index}"
            output.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
            self.plans.add(output.resolve())
        if name == "smoke_test" and execute and code == 0:
            for row in (payload or {}).get("results", []):
                if row.get("evidence_level") == "verified_smoke":
                    self.smokes.add((plan_hash, row["method"]))
        return {
            "status": "passed" if code == 0 else "failed",
            "returncode": code,
            "command": self._clean(__import__("shlex").join(argv)),
            "output": str(output.relative_to(self.root)),
            "log": str(output.with_suffix(".log").relative_to(self.root)),
            "observation": payload
            if payload is not None
            else output.with_suffix(".log").read_text(errors="replace")[-6000:],
        }
