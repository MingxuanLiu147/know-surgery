"""Filesystem and process tests; no downloaded weights or CUDA are required."""

import json
import multiprocessing as mp
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from webui.backend.playground import (
    CheckpointCatalog,
    PlaygroundManager,
    contained,
    create_playground,
    loading_files_safe,
    weights_present,
)
from webui.backend.schemas import PlaygroundGenerate, PlaygroundLoad


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def full_model(path):
    write(path / "config.json", {"model_type": "gpt2"})
    (path / "model.safetensors").write_bytes(b"test-only-weight")
    return path


class LocalCatalog:
    def __init__(self, base):
        self.base = base

    def models(self):
        return [{"id": "base", "modality": "text", "source": str(self.base)}]

    def _model_cache_roots(self, args):
        return [self.base.parent]

    def resolve_cached_sources(self, request, resolved_config):
        import yaml

        source = yaml.safe_load(resolved_config)["model"]["model_args"][
            "pretrained_model_name_or_path"
        ]
        if not Path(source).is_dir():
            return {"changes": []}
        return {"changes": [{"component": "model", "path": source}]}


@pytest.fixture
def discovery(tmp_path, monkeypatch):
    monkeypatch.delenv("KNOW_SURGERY_PLAYGROUND_ROOTS", raising=False)
    base = full_model(tmp_path / "cache" / "base")
    root = tmp_path / "repo"
    root.mkdir()
    return CheckpointCatalog(root, LocalCatalog(base))


def test_four_artifact_types_base_priority_and_real_probes(discovery):
    base = str(discovery.catalog.base)
    root = discovery.root
    full = full_model(root / "saves/unlearn/run")
    write(
        full / "training_artifact.json",
        {"base_model_name_or_path": base, "method": "GradDiff"},
    )
    adapter = root / "saves/inject/run"
    write(
        adapter / "adapter_config.json",
        {"base_model_name_or_path": base, "peft_type": "LORA"},
    )
    (adapter / "adapter_model.safetensors").write_bytes(b"adapter")
    loreft = root / "saves/inject/reft"
    write(
        loreft / "inject_artifact.json",
        {"method": "loreft", "base_model_name_or_path": base},
    )
    write(loreft / "config.json", {"sorted_keys": ["layer_1"]})
    (loreft / "intkey_layer_1.bin").write_bytes(b"intervention")
    edit = full_model(root / "saves/edit/run")
    write(
        edit / "edit_artifact.json",
        {"method": "WISEMergeEditor", "state": {"file": "wise_merge_adapter.pt"}},
    )
    (edit / "wise_merge_adapter.pt").write_bytes(b"editor")
    write(
        edit / "resolved_config.yaml",
        {"model": {"model_args": {"pretrained_model_name_or_path": base}}},
    )
    write(
        edit / "edit_requests_preview.json",
        [
            {
                "prompt": "The capital of {} is",
                "subject": "France",
                "target_new": "Paris",
                "locality": [{"prompt": "One plus one is", "expected": "two"}],
            }
        ],
    )
    records = discovery.snapshot()["checkpoints"]
    assert {row["artifact_type"] for row in records} == {
        "full_model",
        "peft_adapter",
        "loreft_intervention",
        "edit_artifact",
    }
    assert all(
        row["before_path"] == base and row["before_available"] for row in records
    )
    assert {row["operation"] for row in records} == {"inject", "edit", "unlearning"}
    edited = next(row for row in records if row["artifact_type"] == "edit_artifact")
    assert edited["sample_prompts"] == [
        {
            "category": "target",
            "prompt": "The capital of France is",
            "expected": "Paris",
        },
        {"category": "locality", "prompt": "One plus one is", "expected": "two"},
    ]
    assert edited["default_prompt_mode"] == "completion"
    assert discovery.snapshot() is discovery.snapshot()
    assert (
        edited["id"]
        == next(
            row
            for row in discovery.snapshot(refresh=True)["checkpoints"]
            if row["after_path"] == str(edit)
        )["id"]
    )


def test_partial_or_broken_artifacts_do_not_fall_back_to_full(discovery):
    for name, manifest, value in [
        (
            "edit",
            "edit_artifact.json",
            {"method": "WISEMergeEditor", "state": {"file": "missing.pt"}},
        ),
        ("adapter", "adapter_config.json", {"peft_type": "LORA"}),
        ("loreft", "inject_artifact.json", {"method": "loreft"}),
    ]:
        path = full_model(discovery.root / "saves/edit" / name)
        write(path / manifest, value)
    assert discovery.snapshot()["checkpoints"] == []


def test_depth_limit_and_inherited_base(discovery):
    run = discovery.root / "saves/unlearn/run"
    write(
        run / "training_artifact.json",
        {"base_model_name_or_path": str(discovery.catalog.base)},
    )
    full_model(run / "checkpoint-1")
    full_model(run / "nested" / "checkpoint-2")
    full_model(run / "nested" / "too" / "deep")
    records = discovery.snapshot()["checkpoints"]
    assert {row["name"] for row in records} == {"checkpoint-1", "checkpoint-2"}
    assert all(row["before_available"] for row in records)


def test_probe_categories_follow_recorded_role_and_locality_context(discovery):
    path = full_model(discovery.root / "saves/unlearn/run")
    write(
        path / "input_manifest.json",
        {
            "datasets": [
                {
                    "role": "forget",
                    "samples": [
                        {"question": "Forgotten fact?", "answer": "old answer"}
                    ],
                },
                {
                    "split": "retain",
                    "samples": [
                        {"question": "Retained fact?", "answer": "retained answer"}
                    ],
                },
            ]
        },
    )
    write(
        path / "edit_requests_preview.json",
        [
            {
                "prompt": "Target?",
                "target_new": "New answer",
                "rephrase_prompts": ["Target phrased again?"],
                "locality_inputs": {
                    "Forgetfulness": [
                        {"prompt": "Unrelated fact?", "expected": "unchanged"}
                    ]
                },
            }
        ],
    )
    records = discovery.snapshot()["checkpoints"][0]["sample_prompts"]
    assert {row["prompt"]: row["category"] for row in records} == {
        "Target?": "target",
        "Target phrased again?": "paraphrase",
        "Unrelated fact?": "locality",
        "Forgotten fact?": "forget",
        "Retained fact?": "retain",
    }


@pytest.mark.parametrize(
    "filename",
    [
        "model.safetensors",
        "adapter_model.bin",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "chat_template.jinja",
        "config.json",
    ],
)
def test_every_loader_file_symlink_is_checked(discovery, filename, tmp_path):
    path = full_model(discovery.root / "saves/unlearn/run")
    forbidden = tmp_path / "outside" / filename
    write(forbidden, {"model_type": "gpt2"})
    target = path / filename
    target.unlink(missing_ok=True)
    target.symlink_to(forbidden)
    assert not loading_files_safe(path, discovery.roots + discovery.cache_roots)
    assert discovery.snapshot()["checkpoints"] == []


def test_cached_record_revalidated_before_load(discovery, tmp_path):
    path = full_model(discovery.root / "saves/unlearn/run")
    write(
        path / "training_artifact.json",
        {"base_model_name_or_path": str(discovery.catalog.base)},
    )
    record = discovery.snapshot()["checkpoints"][0]
    outside = tmp_path / "outside.json"
    write(outside, {})
    (path / "tokenizer.json").symlink_to(outside)
    with pytest.raises(HTTPException) as error:
        discovery.resolve(PlaygroundLoad(checkpoint_id=record["id"]))
    assert error.value.status_code == 403


def test_traversal_unknown_id_and_unregistered_base_rejected(discovery):
    path = full_model(discovery.root / "saves/unlearn/run")
    record = discovery.snapshot()["checkpoints"][0]
    with pytest.raises(HTTPException) as error:
        discovery.resolve(PlaygroundLoad(checkpoint_id="0" * 16))
    assert error.value.status_code == 404
    with pytest.raises(HTTPException) as error:
        discovery.resolve(
            PlaygroundLoad(
                checkpoint_id=record["id"], before_model_override="../../etc"
            )
        )
    assert error.value.status_code == 400
    assert discovery.resolve(
        PlaygroundLoad(checkpoint_id=record["id"], before_model_override="base")
    )["before_path"] == str(discovery.catalog.base)
    assert not contained(path / "../../../../outside", discovery.roots)


def test_hf_cache_blob_symlinks_and_shard_indexes(discovery):
    cache = discovery.catalog.base.parent
    blob = cache / "blobs" / "hash"
    blob.parent.mkdir()
    blob.write_bytes(b"weight")
    snapshot = full_model(cache / "snapshot")
    (snapshot / "model.safetensors").unlink()
    (snapshot / "part.safetensors").symlink_to(blob)
    write(
        snapshot / "model.safetensors.index.json",
        {"weight_map": {"weight": "part.safetensors"}},
    )
    assert loading_files_safe(snapshot, [cache])
    assert weights_present(snapshot, [cache])
    write(
        snapshot / "model.safetensors.index.json",
        {"weight_map": {"weight": "../blobs/hash"}},
    )
    assert not weights_present(snapshot, [cache])
    assert not loading_files_safe(snapshot, [cache])


def test_base_labels_use_registered_name_or_hf_repository(discovery):
    registered = str(discovery.catalog.base)
    assert (
        discovery._base_label(
            registered, registered, [{"path": registered, "label": "Registered Model"}]
        )
        == "Registered Model"
    )
    snapshot = (
        discovery.catalog.base.parent
        / "hub/models--example-org--friendly-model/snapshots"
        / ("a" * 40)
    )
    full_model(snapshot)
    path = full_model(discovery.root / "saves/unlearn/run")
    write(path / "training_artifact.json", {"base_model_name_or_path": str(snapshot)})
    assert (
        discovery.snapshot()["checkpoints"][0]["before_label"]
        == "example-org/friendly-model"
    )


def fake_worker(connection, stop, spec):
    connection.send(
        {
            "type": "ready",
            "details": {"load_mode": "dual", "device": "cpu", "dtype": "float32"},
        }
    )
    while True:
        message = connection.recv()
        prompt = message["request"]["messages"][-1]["content"]
        if prompt == "crash":
            os._exit(2)
        if prompt == "hang":
            threading.Event().wait(60)
        if prompt == "wait":
            stop.wait(5)
        if prompt == "fail":
            connection.send(
                {"type": "result", "id": message["id"], "error": "test error"}
            )
        else:
            side = {
                "text": "stopped" if stop.is_set() else prompt,
                "tokens": 1,
                "latency_ms": 1,
                "finish_reason": "stopped" if stop.is_set() else "eos",
            }
            connection.send(
                {
                    "type": "result",
                    "id": message["id"],
                    "result": {
                        "before": side,
                        "after": side,
                        "decoding": {},
                        "load_mode": "dual",
                    },
                }
            )


def wait_for(manager, state):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if manager.status()["state"] == state:
            return
        time.sleep(0.01)
    raise AssertionError(manager.status())


@pytest.fixture
def manager(discovery):
    path = full_model(discovery.root / "saves/unlearn/run")
    write(
        path / "training_artifact.json",
        {"base_model_name_or_path": str(discovery.catalog.base)},
    )
    value = PlaygroundManager(
        discovery, worker_target=fake_worker, context=mp.get_context("fork")
    )
    value.stop_grace = 0.2
    yield value
    value.unload()


def load_manager(manager):
    request = PlaygroundLoad(
        checkpoint_id=manager.discovery.snapshot()["checkpoints"][0]["id"]
    )
    assert manager.load(request)["state"] == "loading"
    wait_for(manager, "ready")
    return request


def generate_request(prompt="hello"):
    return PlaygroundGenerate(messages=[{"role": "user", "content": prompt}])


def test_lifecycle_mutual_exclusion_stop_and_clean_unload(manager):
    with pytest.raises(HTTPException) as error:
        manager.generate(generate_request())
    assert error.value.status_code == 409
    load_manager(manager)
    process = manager.process
    with ThreadPoolExecutor() as pool:
        pending = pool.submit(manager.generate, generate_request("wait"))
        wait_for(manager, "generating")
        with pytest.raises(HTTPException) as error:
            manager.generate(generate_request())
        assert error.value.status_code == 409
        manager.stop()
        assert pending.result(timeout=5)["before"]["finish_reason"] == "stopped"
    wait_for(manager, "ready")
    assert manager.generate(generate_request())["before"]["text"] == "hello"
    assert manager.unload()["state"] == "idle"
    assert not process.is_alive() and process.exitcode is not None
    assert manager.status()["dtype"] is None
    assert manager.pending == {}


def test_unload_during_generation_and_reload_reaps_worker(manager):
    request = load_manager(manager)
    old = manager.process
    with ThreadPoolExecutor() as pool:
        pending = pool.submit(manager.generate, generate_request("wait"))
        wait_for(manager, "generating")
        manager.load(request)
        with pytest.raises(HTTPException):
            pending.result(timeout=5)
    wait_for(manager, "ready")
    assert not old.is_alive()
    assert manager.process.pid != old.pid


def test_generation_error_is_recoverable_but_process_crash_is_not(manager):
    load_manager(manager)
    with pytest.raises(HTTPException) as error:
        manager.generate(generate_request("fail"))
    assert error.value.status_code == 422
    assert manager.status()["state"] == "ready"
    with pytest.raises(HTTPException):
        manager.generate(generate_request("crash"))
    wait_for(manager, "error")
    manager.unload()
    assert manager.status()["state"] == "idle"


def test_stop_unresponsive_worker_restarts_only_current_pair(manager):
    load_manager(manager)
    old = manager.process
    with ThreadPoolExecutor() as pool:
        pending = pool.submit(manager.generate, generate_request("hang"))
        wait_for(manager, "generating")
        manager.stop()
        with pytest.raises(HTTPException):
            pending.result(timeout=5)
    wait_for(manager, "ready")
    assert not old.is_alive() and old.pid != manager.process.pid


def test_api_validation_and_explicit_load(discovery):
    app = FastAPI()
    router, manager = create_playground(discovery.root, discovery.catalog)
    manager.target, manager.context = fake_worker, mp.get_context("fork")
    app.include_router(router)
    path = full_model(discovery.root / "saves/unlearn/run")
    write(
        path / "training_artifact.json",
        {"base_model_name_or_path": str(discovery.catalog.base)},
    )
    try:
        with TestClient(app) as client:
            assert client.get("/api/v1/playground/status").json()["state"] == "idle"
            records = client.get("/api/v1/playground/checkpoints").json()["checkpoints"]
            assert manager.process is None
            assert (
                client.post(
                    "/api/v1/playground/load",
                    json={"checkpoint_id": "../../etc/passwd"},
                ).status_code
                == 422
            )
            assert (
                client.post(
                    "/api/v1/playground/load", json={"checkpoint_id": records[0]["id"]}
                ).status_code
                == 200
            )
            wait_for(manager, "ready")
            result = client.post(
                "/api/v1/playground/generate", json=generate_request().model_dump()
            )
            assert (
                result.status_code == 200 and result.json()["before"]["text"] == "hello"
            )
            assert client.post("/api/v1/playground/unload").json()["state"] == "idle"
    finally:
        manager.unload()
