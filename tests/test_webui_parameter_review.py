"""GUI and Agent launches carry the same explicit review into the public CLI."""

import asyncio
import importlib
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

from fastapi import HTTPException
import pytest

from webui.backend.schemas import AgentRequest, ComposeRequest, RunRequest


@pytest.fixture
def backend(tmp_path, monkeypatch):
    # Importing the application must not recover or rewrite real user job state.
    import webui.backend.jobs as jobs_module
    import webui.backend.uploads as uploads_module

    fake_jobs = SimpleNamespace(
        existing_request=lambda request: None, start=lambda **kwargs: kwargs
    )
    monkeypatch.setattr(jobs_module, "JobManager", lambda root: fake_jobs)
    original_uploads = uploads_module.UploadStore
    monkeypatch.setattr(
        uploads_module, "UploadStore", lambda root: original_uploads(tmp_path)
    )
    app = importlib.import_module("webui.backend.app")
    monkeypatch.setattr(app, "jobs", fake_jobs)
    return app


@pytest.fixture
def request_config(tmp_path, counterfact_file):
    from tokenizers import Tokenizer, models
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    model = tmp_path / "model"
    model.mkdir()
    GPT2LMHeadModel(
        GPT2Config(n_layer=12, n_head=1, n_embd=8, vocab_size=16)
    ).save_pretrained(model)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel({"<unk>": 0, "<pad>": 1})),
        unk_token="<unk>",
        pad_token="<pad>",
    )
    tokenizer.save_pretrained(model)
    return ComposeRequest(
        operation="edit",
        experiment="edit/model_coverage/gpt2_ft_counterfact",
        smoke=True,
        task_name="review_test",
        overrides={
            "model.model_args.pretrained_model_name_or_path": str(model),
            "model.tokenizer_args.pretrained_model_name_or_path": str(model),
            "++data.edit.CounterFact_edit.args.data_path": str(counterfact_file),
        },
    )


def test_backend_preflight_matches_cli_and_cannot_auto_confirm(backend, request_config):
    report = backend._compose(request_config)
    assert report["valid"], report["stderr"]
    digest = report["preflight"]["review_hash"]
    prepared = ComposeRequest.model_validate(report["request"])
    assert backend._checked_compose(prepared, report["preview_hash"])["valid"]
    command = backend.catalog.build_argv(prepared) + ["--preflight"]
    process = subprocess.run(
        command, cwd=backend.ROOT, text=True, capture_output=True, timeout=30
    )
    assert process.returncode == 0, process.stderr
    assert json.loads(process.stdout)["review_hash"] == digest
    with pytest.raises(HTTPException) as failure:
        backend._start_configuration(RunRequest(**request_config.model_dump()))
    assert failure.value.status_code == 409
    launched = backend._start_configuration(
        RunRequest(**request_config.model_dump(), reviewed_config_hash=digest)
    )
    assert launched["argv"][-2:] == ["--reviewed-config", digest]


def test_backend_rejects_changed_model_despite_old_confirmation(
    backend, request_config
):
    old = backend._compose(request_config)["preflight"]["review_hash"]
    model = Path(
        request_config.overrides["model.model_args.pretrained_model_name_or_path"]
    )
    (model / "config.json").write_text('{"model_type":"gpt2","n_layer":13}')
    with pytest.raises(HTTPException) as failure:
        backend._start_configuration(
            RunRequest(**request_config.model_dump(), reviewed_config_hash=old)
        )
    assert failure.value.status_code == 409


def test_agent_execution_requires_user_configuration_and_review(
    backend, request_config, monkeypatch
):
    monkeypatch.setattr(
        backend, "provider_status", lambda: [{"id": "openai", "configured": True}]
    )
    monkeypatch.setattr(backend, "_agent_tasks", {})
    for configuration in (None, request_config.model_dump()):
        request = AgentRequest(
            provider="openai",
            intent="Edit this fact",
            execute=True,
            configuration=configuration,
        )
        with pytest.raises(HTTPException) as failure:
            asyncio.run(backend.start_agent(request))
        assert failure.value.status_code == 409
