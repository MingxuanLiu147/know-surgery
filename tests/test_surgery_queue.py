"""Finite queue gates and claims tested with tiny CPU subprocesses."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "surgery_queue", ROOT / "scripts/run_surgery_queue.py"
)
queue = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(queue)
REVIEW_HASH = "a" * 64


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def setup_queue(tmp_path):
    spec = {"method": "ft", "durable_output": "frozen-output", "steps": 48_008}
    spec_file = write_json(tmp_path / "predecessor-spec.json", spec)
    write_json(
        tmp_path / "predecessor.json",
        {
            "method": "ft",
            "status": "completed",
            "spec": spec,
            "calls": [{"returncode": 1, "expected_capacity_failure": "OOM"}],
        },
    )
    return {
        "schema_version": 1,
        "predecessors": [
            {
                "receipt": "predecessor.json",
                "spec": spec_file.name,
                "spec_sha256": sha(spec_file),
                "method": "ft",
            }
        ],
        "tasks": [],
    }


def add_task(
    tmp_path,
    manifest,
    name="ft_smoke",
    *,
    stage="smoke",
    depends_on=(),
    ready=True,
    exit_code=0,
):
    program = (
        "from pathlib import Path; import sys; "
        f"p=Path('executed-{name}.txt'); "
        "p.write_text((p.read_text() if p.exists() else '') + sys.argv[1] + '\\n'); "
        f"sys.exit({exit_code})"
    )
    task = {
        "id": name,
        "stage": stage,
        "cwd": ".",
        "argv": [sys.executable, "-c", program, queue.REVIEW_TOKEN],
        "depends_on": list(depends_on),
        "required_files": [],
        "readiness_file": f"{name}.ready.json",
    }
    task["readiness_key"] = queue.task_sha256(task)
    manifest["tasks"].append(task)
    if ready:
        readiness = {
            "status": "ready",
            "task_sha256": task["readiness_key"],
            "reviewed_config_hash": REVIEW_HASH,
            "user_confirmation": "User confirmed this exact test configuration.",
            "runtime_verified": True,
            "resource_budget_reviewed": True,
        }
        if stage == "full":
            evidence = write_json(
                tmp_path / (name + ".evidence.json"),
                {"hardware": "CPU fixture", "purpose": "test only"},
            )
            readiness.update(
                smoke_verified=True,
                resource_calibrated=True,
                recovery_verified=True,
                evidence={"path": evidence.name, "sha256": sha(evidence)},
            )
        write_json(tmp_path / task["readiness_file"], readiness)
    return task


def run(tmp_path, manifest, check_only=False):
    path = write_json(tmp_path / "queue.json", manifest)
    return queue.run_queue(path, tmp_path / "state", check_only=check_only)


def change_readiness(tmp_path, task, **updates):
    path = tmp_path / task["readiness_file"]
    readiness = json.loads(path.read_text())
    readiness.update(updates)
    write_json(path, readiness)


def test_predecessor_must_finish_without_claim(tmp_path, setup_queue):
    add_task(tmp_path, setup_queue)
    path = tmp_path / "predecessor.json"
    receipt = json.loads(path.read_text())
    receipt["status"] = "training"
    write_json(path, receipt)
    result = run(tmp_path, setup_queue)
    assert result["status"] == "held"
    assert "not completed" in result["predecessor_errors"][0]
    assert not (tmp_path / "state/claims/ft_smoke").exists()
    assert not (tmp_path / "executed-ft_smoke.txt").exists()


@pytest.mark.parametrize("mutation", ["spec_file", "receipt_spec", "receipt_method"])
def test_predecessor_identity_is_bound(tmp_path, setup_queue, mutation):
    add_task(tmp_path, setup_queue)
    path = tmp_path / (
        "predecessor-spec.json" if mutation == "spec_file" else "predecessor.json"
    )
    value = json.loads(path.read_text())
    if mutation == "receipt_spec":
        value["spec"]["steps"] = 1
    elif mutation == "receipt_method":
        value["method"] = "another-method"
    else:
        value["steps"] = 1
    write_json(path, value)
    result = run(tmp_path, setup_queue)
    assert result["status"] == "held"
    assert result["predecessor_errors"]


def test_missing_review_never_claims_or_inspects_memory(
    tmp_path, setup_queue, monkeypatch
):
    setup_queue["min_host_memory_gib"] = 96
    add_task(tmp_path, setup_queue, ready=False)
    monkeypatch.setattr(
        queue,
        "available_host_memory_gib",
        lambda: pytest.fail("Unreviewed task must not inspect memory"),
    )
    result = run(tmp_path, setup_queue)
    assert result["status"] == "held"
    assert not (tmp_path / "state/claims/ft_smoke").exists()


@pytest.mark.parametrize(
    "updates,reason",
    [
        ({"user_confirmation": "  "}, "user_confirmation"),
        ({"reviewed_config_hash": "not-a-hash"}, "reviewed_config_hash"),
        ({"reviewed_config_hash": int("1" * 64)}, "reviewed_config_hash"),
        ({"task_sha256": "b" * 64}, "task definition"),
        ({"runtime_verified": False}, "runtime_verified"),
        ({"resource_budget_reviewed": False}, "resource_budget_reviewed"),
        ({"runtime_verified": 1}, "runtime_verified"),
    ],
)
def test_smoke_requires_real_review_fields(tmp_path, setup_queue, updates, reason):
    task = add_task(tmp_path, setup_queue)
    change_readiness(tmp_path, task, **updates)
    result = run(tmp_path, setup_queue)
    assert result["status"] == "held"
    assert reason in result["tasks"][0]["reason"]


@pytest.mark.parametrize(
    "gate", ["smoke_verified", "resource_calibrated", "recovery_verified"]
)
def test_full_requires_completed_resource_gates(tmp_path, setup_queue, gate):
    task = add_task(tmp_path, setup_queue, stage="full")
    change_readiness(tmp_path, task, **{gate: False})
    result = run(tmp_path, setup_queue)
    assert result["status"] == "held"
    assert gate in result["tasks"][0]["reason"]


@pytest.mark.parametrize("change", ["missing", "changed"])
def test_full_requires_matching_evidence_file(tmp_path, setup_queue, change):
    task = add_task(tmp_path, setup_queue, stage="full")
    if change == "missing":
        change_readiness(tmp_path, task, evidence=None)
    else:
        (tmp_path / "ft_smoke.evidence.json").write_text("changed")
    assert run(tmp_path, setup_queue)["status"] == "held"


def test_check_only_never_claims_or_executes(tmp_path, setup_queue):
    add_task(tmp_path, setup_queue)
    result = run(tmp_path, setup_queue, check_only=True)
    assert result["status"] == "ready"
    assert Path(result["receipt"]).is_file()
    assert not (tmp_path / "state/claims").exists()
    assert not (tmp_path / "executed-ft_smoke.txt").exists()


def test_sequential_execution_and_completed_claims_do_not_repeat(tmp_path, setup_queue):
    add_task(tmp_path, setup_queue)
    add_task(tmp_path, setup_queue, "ft_full", stage="full", depends_on=["ft_smoke"])
    first = run(tmp_path, setup_queue)
    second = run(tmp_path, setup_queue)
    assert first["status"] == second["status"] == "completed"
    assert first["receipt"] != second["receipt"]
    assert first["tasks"][0]["finished_at_unix"] <= first["tasks"][1]["started_at_unix"]
    for name in ["ft_smoke", "ft_full"]:
        assert (tmp_path / f"executed-{name}.txt").read_text().splitlines() == [
            REVIEW_HASH
        ]
    assert (
        json.loads(Path(first["receipt"]).read_text())["attempt_id"]
        == first["attempt_id"]
    )


def test_failure_is_not_retried_and_independent_tasks_can_run(tmp_path, setup_queue):
    add_task(tmp_path, setup_queue, exit_code=7)
    add_task(tmp_path, setup_queue, "ft_full", stage="full", depends_on=["ft_smoke"])
    add_task(tmp_path, setup_queue, "ike_smoke")
    first = run(tmp_path, setup_queue)
    assert [task["status"] for task in first["tasks"]] == [
        "failed",
        "held",
        "completed",
    ]
    assert first["status"] == "failed"
    second = run(tmp_path, setup_queue)
    assert second["status"] == "held"
    assert "automatic retry is disabled" in second["tasks"][0]["reason"]
    assert len((tmp_path / "executed-ft_smoke.txt").read_text().splitlines()) == 1
    assert not (tmp_path / "state/claims/ft_full").exists()


def test_concurrent_executors_claim_only_once(tmp_path, setup_queue):
    add_task(tmp_path, setup_queue)
    path = write_json(tmp_path / "queue.json", setup_queue)
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(queue.run_queue, path, tmp_path / "state") for _ in range(2)
        ]
        results = [future.result() for future in futures]
    assert any(result["status"] == "completed" for result in results)
    assert (tmp_path / "executed-ft_smoke.txt").read_text().splitlines() == [
        REVIEW_HASH
    ]


def test_stale_claim_is_not_recovered_automatically(tmp_path, setup_queue):
    add_task(tmp_path, setup_queue)
    (tmp_path / "state/claims/ft_smoke").mkdir(parents=True)
    result = run(tmp_path, setup_queue)
    assert result["status"] == "held"
    assert "already claimed" in result["tasks"][0]["reason"]
    assert not (tmp_path / "executed-ft_smoke.txt").exists()


def test_changed_executable_invalidates_task_review(tmp_path, setup_queue):
    task = add_task(tmp_path, setup_queue)
    task["argv"][2] += "; print('changed')"
    with pytest.raises(ValueError, match="readiness_key"):
        run(tmp_path, setup_queue)


def test_required_files_are_verified_before_claim(tmp_path, setup_queue):
    asset = tmp_path / "model-config.json"
    asset.write_text("original")
    task = add_task(tmp_path, setup_queue)
    task["required_files"] = [{"path": asset.name, "sha256": sha(asset)}]
    task["readiness_key"] = queue.task_sha256(task)
    change_readiness(tmp_path, task, task_sha256=task["readiness_key"])
    asset.write_text("changed")
    result = run(tmp_path, setup_queue)
    assert "SHA256 changed" in result["tasks"][0]["reason"]
    assert not (tmp_path / "state/claims/ft_smoke").exists()


def test_memory_uses_task_and_manifest_requirements(tmp_path, setup_queue, monkeypatch):
    setup_queue["min_host_memory_gib"] = 96
    add_task(tmp_path, setup_queue)
    monkeypatch.setattr(queue, "available_host_memory_gib", lambda: 62)
    result = run(tmp_path, setup_queue)
    assert result["status"] == "held"
    assert "96.00 GiB" in result["tasks"][0]["reason"]
    assert not (tmp_path / "state/claims/ft_smoke").exists()
    monkeypatch.setattr(queue, "available_host_memory_gib", lambda: 120)
    assert run(tmp_path, setup_queue)["status"] == "completed"


@pytest.mark.parametrize("version", [1, 2])
def test_memory_uses_cgroup_ancestor_headroom(tmp_path, version):
    proc = tmp_path / "proc"
    (proc / "self").mkdir(parents=True)
    (proc / "meminfo").write_text(f"MemAvailable: {200 * 1024**2} kB\n")
    cgroup = tmp_path / "cgroup"
    if version == 2:
        (proc / "self/cgroup").write_text("0::/worker\n")
        root, limit, used = cgroup, "memory.max", "memory.current"
    else:
        (proc / "self/cgroup").write_text("5:memory:/worker\n")
        root, limit, used = (
            cgroup / "memory",
            "memory.limit_in_bytes",
            "memory.usage_in_bytes",
        )
    (root / "worker").mkdir(parents=True)
    for directory, capacity, usage in [(root, 64, 20), (root / "worker", 128, 10)]:
        (directory / limit).write_text(str(capacity * 1024**3))
        (directory / used).write_text(str(usage * 1024**3))
    assert queue.available_host_memory_gib(proc, cgroup) == 44


def test_manifest_rejects_unsafe_ids_and_forward_dependencies(tmp_path, setup_queue):
    task = add_task(tmp_path, setup_queue)
    task["id"] = "../escape"
    task["readiness_key"] = queue.task_sha256(task)
    with pytest.raises(ValueError, match="safe path"):
        run(tmp_path, setup_queue)
    task["id"] = "ft_smoke"
    task["depends_on"] = ["future"]
    task["readiness_key"] = queue.task_sha256(task)
    with pytest.raises(ValueError, match="must precede"):
        run(tmp_path, setup_queue)


@pytest.mark.parametrize("approved", [False, True])
def test_auxiliary_training_requires_exact_task_review(tmp_path, setup_queue, approved):
    task = add_task(tmp_path, setup_queue, stage="full")
    task["review_mode"] = "task"
    task["argv"][-1] = "task-mode-test"
    task["readiness_key"] = queue.task_sha256(task)
    change_readiness(
        tmp_path,
        task,
        task_sha256=task["readiness_key"],
        reviewed_config_hash=task["readiness_key"] if approved else REVIEW_HASH,
    )
    result = run(tmp_path, setup_queue)
    assert result["status"] == ("completed" if approved else "held")
    if not approved:
        assert "complete task_sha256" in result["tasks"][0]["reason"]


@pytest.mark.parametrize(
    "mode,token_count", [("config", 0), ("config", 2), ("task", 1)]
)
def test_review_token_contract(tmp_path, setup_queue, mode, token_count):
    task = add_task(tmp_path, setup_queue)
    task["review_mode"] = mode
    task["argv"][-1] = queue.REVIEW_TOKEN * token_count or "no-token"
    task["readiness_key"] = queue.task_sha256(task)
    with pytest.raises(ValueError, match="needs exactly"):
        run(tmp_path, setup_queue)
