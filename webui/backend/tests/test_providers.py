"""Provider contracts shared by the workbench planner and tool-calling agent."""

import io
import json
from urllib.error import HTTPError, URLError
from http.client import InvalidURL

import pytest
from fastapi.testclient import TestClient

from know_surgery import providers
from know_surgery.agent import AgentSession, completion
from webui.backend import app as backend
from webui.backend.planner import create_plan
from webui.backend.schemas import PlanRequest

client = TestClient(backend.app)
API = "/api/v1"
PLACEHOLDER = "test-only-secret-value"
ENDPOINT = "https://gateway.example.invalid/private/route"


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    for _, key, url, model, *_ in providers.REMOTE.values():
        for name in (key, url, model):
            monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("CUSTOM_LLM_LABEL", raising=False)
    monkeypatch.setenv("KNOW_SURGERY_WEBUI_PLAN_DIR", str(tmp_path / "plans"))


def setup_custom(monkeypatch):
    monkeypatch.setenv("CUSTOM_LLM_BASE_URL", ENDPOINT)
    monkeypatch.setenv("CUSTOM_LLM_MODEL", "local-model")


def reply(monkeypatch, message):
    calls = []

    def send(req, *, timeout):
        calls.append((req, json.loads(req.data), timeout))
        return io.BytesIO(json.dumps({"choices": [{"message": message}]}).encode())

    monkeypatch.setattr(providers.request, "urlopen", send)
    return calls


def test_public_metadata_and_local_probe(monkeypatch):
    setup_custom(monkeypatch)
    monkeypatch.setenv("CUSTOM_LLM_LABEL", "Research model")
    monkeypatch.setenv(
        "CUSTOM_LLM_BASE_URL",
        f"https://user:{PLACEHOLDER}@host.invalid:9000/private/route?q=sensitive",
    )
    res = client.get(API + "/providers")
    assert res.status_code == 200
    assert all(
        s not in res.text for s in (PLACEHOLDER, "sensitive", "/private/route", "user:")
    )
    body = res.json()
    assert (body["agent_skills"], body["bound_skills"]) == (12, 5)
    slots = {p["id"]: p for p in body["providers"]}
    assert slots["custom"]["base_url_host"] == "host.invalid:9000"
    assert slots["custom"]["label"] == "Research model"
    assert slots["custom"]["configured"]
    assert "CUSTOM_LLM_BASE_URL" in slots["custom"]["env_hints"]
    assert slots["deepseek"]["model"] == "deepseek-chat"
    assert client.post(API + "/providers/test", json={"provider": "local"}).json()["ok"]


@pytest.mark.parametrize(
    "provider,model", [("deepseek", "deepseek-chat"), ("custom", "local-model")]
)
def test_shared_model_for_probe_planner_and_agent(
    monkeypatch, provider, model, tmp_path
):
    setup_custom(monkeypatch)
    monkeypatch.setenv("DEEPSEEK_API_KEY", PLACEHOLDER)
    calls = reply(monkeypatch, {"content": "{}"})
    assert client.post(API + "/providers/test", json={"provider": provider}).json()[
        "ok"
    ]
    plan = create_plan(
        PlanRequest(intent="Edit one counterfactual using FT", provider=provider),
        backend.catalog,
    )
    assert plan["provider"] == provider and plan["configuration"]
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts/skill_runtime.py").touch()
    agent = AgentSession(tmp_path, provider=provider)
    assert agent.run("Inspect the registry")["status"] == "completed"
    assert [c[1]["model"] for c in calls] == [model] * 3
    req, probe, timeout = calls[0]
    assert timeout == 15 and probe["max_tokens"] == 8 and probe["temperature"] == 0
    assert all(c[0].full_url.endswith("/chat/completions") for c in calls)
    expected = "Bearer " + ("local" if provider == "custom" else PLACEHOLDER)
    assert req.get_header("Authorization") == expected
    assert "Authorization" in req.unredirected_hdrs
    assert calls[2][1]["tool_choice"] == "auto" and calls[2][1]["tools"]


@pytest.mark.parametrize(
    "problem,expected",
    [
        (TimeoutError(PLACEHOLDER), "timed out"),
        (URLError(ENDPOINT), "Could not reach"),
        (InvalidURL(ENDPOINT), "Invalid provider configuration"),
        (
            HTTPError(ENDPOINT, 401, PLACEHOLDER, {}, io.BytesIO(PLACEHOLDER.encode())),
            "HTTP 401",
        ),
    ],
)
def test_probe_errors_are_safe(monkeypatch, problem, expected):
    setup_custom(monkeypatch)

    def fail(*args, **kwargs):
        raise problem

    monkeypatch.setattr(providers.request, "urlopen", fail)
    res = client.post(API + "/providers/test", json={"provider": "custom"})
    val = res.json()
    assert res.status_code == 200 and not val["ok"] and expected in val["error"]
    assert set(val) == {"ok", "provider", "model", "latency_ms", "error"}
    assert PLACEHOLDER not in res.text and ENDPOINT not in res.text


@pytest.mark.parametrize("route", ["providers/test", "plans", "agent/sessions"])
def test_connection_settings_cannot_be_supplied_by_browser(route):
    res = client.post(
        API + "/" + route,
        json={
            "provider": "custom",
            "intent": "Inspect registry",
            "api_key": PLACEHOLDER,
            "base_url": ENDPOINT,
        },
    )
    assert (
        res.status_code == 422
        and PLACEHOLDER not in res.text
        and ENDPOINT not in res.text
    )


def test_unconfigured_and_invalid_upstream_choices(monkeypatch):
    assert (
        "not configured"
        in client.post(API + "/providers/test", json={"provider": "custom"}).json()[
            "error"
        ]
    )
    setup_custom(monkeypatch)
    reply(monkeypatch, {"content": json.dumps({"api_key": PLACEHOLDER})})
    res = client.post(
        API + "/plans", json={"provider": "custom", "intent": "Edit one fact"}
    )
    assert (
        res.status_code == 422
        and "unsupported" in res.text
        and PLACEHOLDER not in res.text
    )
    reply(monkeypatch, {"content": json.dumps({"operation": "inject"})})
    res = client.post(
        API + "/plans",
        json={"provider": "custom", "intent": "Edit one fact", "operation": "edit"},
    )
    assert res.status_code == 422 and "explicit" in res.text


def test_session_redacts_messages_and_refuses_configuration_overrides(
    monkeypatch, tmp_path
):
    setup_custom(monkeypatch)
    monkeypatch.setenv("CUSTOM_LLM_API_KEY", PLACEHOLDER)
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts/skill_runtime.py").touch()
    reply(monkeypatch, {"content": f"Authorization: Bearer {PLACEHOLDER}\n{ENDPOINT}"})
    agent = AgentSession(
        tmp_path,
        provider="custom",
        complete=completion,
        configuration={"operation": "edit"},
    )
    with pytest.raises(ValueError, match="no parameter overrides"):
        agent.dispatch("preview_configuration", {"model": "different"})
    trace = agent.run(f"Inspect model {ENDPOINT} {PLACEHOLDER}")
    assert trace["status"] == "completed"
    saved = (agent.directory / "trace.json").read_text()
    assert all(item not in saved for item in (PLACEHOLDER, ENDPOINT, "Authorization"))


def test_probe_has_an_overall_deadline(monkeypatch):
    import time

    def slow_resolution(*args):
        time.sleep(0.10)

    monkeypatch.setattr(providers, "_probe", slow_resolution)
    monkeypatch.setattr(providers, "PROBE_TIMEOUT_SECONDS", 0.01)
    res = client.post(API + "/providers/test", json={"provider": "custom"}).json()
    assert not res["ok"] and res["error"] == "Provider connection timed out."


def test_child_logs_and_observations_exclude_server_credentials(tmp_path, monkeypatch):
    setup_custom(monkeypatch)
    monkeypatch.setenv("CUSTOM_LLM_API_KEY", PLACEHOLDER)
    (tmp_path / "scripts").mkdir()
    script = tmp_path / "scripts/skill_runtime.py"
    script.write_text(
        f"import os\nassert 'CUSTOM_LLM_API_KEY' not in os.environ\nprint('Authorization: Bearer {PLACEHOLDER}')\nprint('{ENDPOINT}')\n"
    )
    agent = AgentSession(tmp_path, provider="custom")
    log = agent.directory / "child.log"
    import sys

    assert agent._process([sys.executable, str(script)], log) == 0
    assert "redacted" in log.read_text() and "[endpoint]" in log.read_text()
    assert all(
        item not in log.read_text() for item in (PLACEHOLDER, ENDPOINT, "Authorization")
    )
