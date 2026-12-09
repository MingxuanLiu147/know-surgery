"""Run one finite pass over a reviewed surgery queue without API calls or polling.

Paths are relative to the manifest unless absolute. A task's ``readiness_key``
is its canonical JSON SHA256, excluding ``readiness_file`` and ``readiness_key``.
Readiness is supplied by a person; this runner never creates configuration
consent. The child CLI must independently validate ``reviewed_config_hash``.
Auxiliary commands may use ``review_mode=task``: no hash placeholder is passed,
and the human review hash must equal the complete task definition hash instead.
An atomic per-task claim prevents retries, including after a crash or failure.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import time
import uuid


HASH = re.compile(r"[0-9a-fA-F]{64}\Z")
TASK_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\Z")
REVIEW_TOKEN = "{reviewed_config_hash}"


def task_sha256(task):
    """Identify the executable definition without its external readiness record."""
    definition = {
        key: value
        for key, value in task.items()
        if key not in ("readiness_file", "readiness_key")
    }
    canonical = json.dumps(
        definition,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


def _read(path):
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _write_new(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def _path(base, value):
    if not isinstance(value, str) or not value:
        raise ValueError("Expected a nonempty file path")
    path = Path(value)
    return path if path.is_absolute() else base / path


def _digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_file(base, entry):
    if (
        not isinstance(entry, dict)
        or not isinstance(entry.get("sha256"), str)
        or not HASH.fullmatch(entry["sha256"])
    ):
        raise ValueError("A required file needs path and SHA256")
    path = _path(base, entry.get("path"))
    if _digest(path) != entry["sha256"].lower():
        raise ValueError(f"File SHA256 changed: {path}")


def _memory_requirement(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("min_host_memory_gib must be a nonnegative number")
    if not math.isfinite(value) or value < 0:
        raise ValueError("min_host_memory_gib must be a nonnegative number")
    return float(value)


def available_host_memory_gib(
    proc_root=Path("/proc"), cgroup_root=Path("/sys/fs/cgroup")
):
    """Return host and cgroup memory headroom, including ancestor limits."""
    fields = {}
    for line in (proc_root / "meminfo").read_text().splitlines():
        name, _, value = line.partition(":")
        fields[name] = value.strip()
    headroom = [int(fields["MemAvailable"].split()[0]) * 1024]
    candidates = set()
    for line in (proc_root / "self/cgroup").read_text().splitlines():
        _, controllers, relative = line.split(":", 2)
        if controllers == "":
            root, limit_name, usage_name = cgroup_root, "memory.max", "memory.current"
        elif "memory" in controllers.split(","):
            root = cgroup_root / "memory"
            limit_name, usage_name = "memory.limit_in_bytes", "memory.usage_in_bytes"
        else:
            continue
        # A cgroup namespace can expose its root rather than the host-side path.
        location = root / relative.lstrip("/")
        if ".." in Path(relative).parts:
            location = root
        while True:
            candidates.add((location, limit_name, usage_name))
            if location == root:
                break
            location = location.parent
    for directory, limit_name, usage_name in candidates:
        limit_path = directory / limit_name
        if not limit_path.exists():
            continue
        limit = limit_path.read_text().strip()
        if limit == "max" or int(limit) >= 1 << 60:
            continue
        used = int((directory / usage_name).read_text())
        headroom.append(max(0, int(limit) - used))
    return min(headroom) / 1024**3


def _validate_manifest(manifest):
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported queue schema_version")
    if not isinstance(manifest.get("predecessors"), list):
        raise ValueError("predecessors must be a list")
    if not isinstance(manifest.get("tasks"), list) or not manifest["tasks"]:
        raise ValueError("tasks must be a nonempty list")
    _memory_requirement(manifest.get("min_host_memory_gib", 0))
    seen = set()
    for task in manifest["tasks"]:
        if not isinstance(task, dict):
            raise ValueError("Each task must be an object")
        name = task.get("id", "")
        if not isinstance(name, str) or not TASK_ID.fullmatch(name) or name in seen:
            raise ValueError("Task IDs must be unique safe path components")
        if task.get("stage") not in ("smoke", "full"):
            raise ValueError(f"Task {name} needs stage smoke or full")
        argv = task.get("argv")
        if (
            not isinstance(argv, list)
            or not argv
            or not all(isinstance(v, str) and v for v in argv)
        ):
            raise ValueError(f"Task {name} needs a nonempty argv string list")
        mode = task.get("review_mode", "config")
        if mode not in ("config", "task"):
            raise ValueError(f"Task {name} has an unsupported review_mode")
        token_count = 1 if mode == "config" else 0
        if sum(arg.count(REVIEW_TOKEN) for arg in argv) != token_count:
            raise ValueError(f"Task {name} needs exactly {token_count} {REVIEW_TOKEN}")
        dependencies = task.get("depends_on", [])
        if not isinstance(dependencies, list) or not all(
            isinstance(dep, str) and dep in seen for dep in dependencies
        ):
            raise ValueError(
                f"Task {name} dependencies must precede it in the manifest"
            )
        if not isinstance(task.get("required_files", []), list):
            raise ValueError(f"Task {name} required_files must be a list")
        _memory_requirement(task.get("min_host_memory_gib", 0))
        _path(Path("."), task.get("cwd"))
        _path(Path("."), task.get("readiness_file"))
        if task.get("readiness_key") != task_sha256(task):
            raise ValueError(f"Task {name} readiness_key does not match its definition")
        seen.add(name)


def _predecessor_errors(base, predecessors):
    errors = []
    for entry in predecessors:
        try:
            _verify_file(base, {"path": entry["spec"], "sha256": entry["spec_sha256"]})
            spec = _read(_path(base, entry["spec"]))
            receipt = _read(_path(base, entry["receipt"]))
            if not entry.get("method") or spec.get("method") != entry["method"]:
                raise ValueError("Predecessor method differs from its locked spec")
            if receipt.get("status") != "completed":
                raise ValueError(f"Predecessor {entry['method']} is not completed")
            if receipt.get("method") != entry["method"] or receipt.get("spec") != spec:
                raise ValueError("Predecessor receipt differs from its locked spec")
        except (OSError, ValueError, TypeError, KeyError) as error:
            errors.append(str(error))
    return errors


def _ready(base, task, memory_requirement):
    readiness = _read(_path(base, task["readiness_file"]))
    if (
        readiness.get("status") != "ready"
        or readiness.get("task_sha256") != task["readiness_key"]
    ):
        raise ValueError("Readiness does not approve this task definition")
    if not isinstance(readiness.get("reviewed_config_hash"), str) or not HASH.fullmatch(
        readiness["reviewed_config_hash"]
    ):
        raise ValueError("A reviewed_config_hash is required")
    if (
        task.get("review_mode", "config") == "task"
        and readiness["reviewed_config_hash"] != task["readiness_key"]
    ):
        raise ValueError("Task review must approve the complete task_sha256")
    if (
        not isinstance(readiness.get("user_confirmation"), str)
        or not readiness["user_confirmation"].strip()
    ):
        raise ValueError("Explicit user_confirmation is required")
    gates = ["runtime_verified", "resource_budget_reviewed"]
    if task["stage"] == "full":
        gates += ["smoke_verified", "resource_calibrated", "recovery_verified"]
    for gate in gates:
        if readiness.get(gate) is not True:
            raise ValueError(f"Readiness requires {gate}=true")
    if task["stage"] == "full" or "evidence" in readiness:
        _verify_file(base, readiness.get("evidence"))
    for required in task.get("required_files", []):
        _verify_file(base, required)
    cwd = _path(base, task["cwd"])
    if not cwd.is_dir():
        raise ValueError(f"Task working directory is unavailable: {cwd}")
    memory = available_host_memory_gib() if memory_requirement else None
    if memory is not None and memory < memory_requirement:
        raise ValueError(
            f"Host/cgroup memory headroom {memory:.2f} GiB is below {memory_requirement:.2f} GiB"
        )
    return readiness, memory


def run_queue(manifest_path, state_dir, *, check_only=False):
    """Check each task once and execute eligible tasks at most once per state dir."""
    manifest_path, state_dir = Path(manifest_path).resolve(), Path(state_dir).resolve()
    manifest = _read(manifest_path)
    _validate_manifest(manifest)
    base = manifest_path.parent
    attempt_id = uuid.uuid4().hex
    attempt_dir = state_dir / "attempts" / attempt_id
    attempt_dir.mkdir(parents=True)
    claims = state_dir / "claims"
    if not check_only:
        claims.mkdir(parents=True, exist_ok=True)
    report = {
        "schema_version": 1,
        "attempt_id": attempt_id,
        "manifest": str(manifest_path),
        "manifest_sha256": _digest(manifest_path),
        "check_only": check_only,
        "started_at_unix": time.time(),
        "tasks": [],
        "predecessor_errors": _predecessor_errors(base, manifest["predecessors"]),
        "automatic_retries": 0,
        "monitoring_created": False,
    }
    completed = set()
    for task in manifest["tasks"]:
        name, identity = task["id"], task["readiness_key"]
        item = {"id": name, "task_sha256": identity, "status": "held"}
        report["tasks"].append(item)
        if report["predecessor_errors"]:
            item["reason"] = "Predecessors are not verified complete"
            continue
        claim = claims / name
        if claim.exists():
            try:
                previous = _read(claim / "result.json")
                if previous.get("task_sha256") != identity:
                    raise ValueError(
                        "Existing claim belongs to a different task definition"
                    )
                if previous.get("status") == "completed":
                    item.update(
                        status="completed",
                        reason="Previously completed",
                        previous=previous,
                    )
                    completed.add(name)
                else:
                    item["reason"] = (
                        "Previous execution did not complete; automatic retry is disabled"
                    )
            except (OSError, ValueError) as error:
                item["reason"] = (
                    f"Task is already claimed; automatic retry is disabled: {error}"
                )
            continue
        if not set(task.get("depends_on", [])).issubset(completed):
            item["reason"] = "Task dependencies have not completed"
            continue
        try:
            requirement = max(
                manifest.get("min_host_memory_gib", 0),
                task.get("min_host_memory_gib", 0),
            )
            readiness, memory = _ready(base, task, requirement)
            item.update(
                reviewed_config_hash=readiness["reviewed_config_hash"],
                host_memory_available_gib=memory,
            )
        except (OSError, ValueError, TypeError, KeyError) as error:
            item["reason"] = str(error)
            continue
        if check_only:
            item["status"] = "ready"
            continue
        try:
            claim.mkdir()
        except FileExistsError:
            item["reason"] = "Another executor claimed this task"
            continue
        _write_new(
            claim / "claim.json",
            {
                "attempt_id": attempt_id,
                "task_sha256": identity,
                "claimed_at_unix": time.time(),
            },
        )
        argv = [
            arg.replace(REVIEW_TOKEN, readiness["reviewed_config_hash"])
            for arg in task["argv"]
        ]
        item.update(status="running", argv=argv, started_at_unix=time.time())
        _write_new(
            attempt_dir / (name + ".start.json"), {**item, "readiness": readiness}
        )
        try:
            with (attempt_dir / (name + ".log")).open("x") as stream:
                child = subprocess.run(
                    argv,
                    cwd=_path(base, task["cwd"]),
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            item.update(
                returncode=child.returncode,
                status="completed" if child.returncode == 0 else "failed",
            )
        except BaseException as error:
            item.update(status="failed", error=type(error).__name__)
            if not isinstance(error, Exception):
                raise
        finally:
            item["finished_at_unix"] = time.time()
            _write_new(claim / "result.json", {**item, "attempt_id": attempt_id})
        if item["status"] == "completed":
            completed.add(name)
    statuses = {item["status"] for item in report["tasks"]}
    report["status"] = (
        "failed"
        if "failed" in statuses
        else "completed"
        if statuses == {"completed"}
        else "ready"
        if statuses <= {"ready", "completed"}
        else "held"
    )
    report["finished_at_unix"] = time.time()
    report["receipt"] = str(attempt_dir / "receipt.json")
    _write_new(attempt_dir / "receipt.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--state-dir", required=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    try:
        report = run_queue(args.manifest, args.state_dir, check_only=args.check_only)
    except (OSError, ValueError, TypeError, KeyError) as error:
        print(
            json.dumps({"status": "invalid", "error": str(error)}, ensure_ascii=False)
        )
        return 2
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))
    return 1 if report["status"] == "failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
