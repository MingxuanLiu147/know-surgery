"""Polling endpoints serve warmed metadata without probing local hardware."""

from unittest.mock import Mock

from fastapi.testclient import TestClient

from webui.backend import app


def test_warm_health_uses_no_subprocess(monkeypatch):
    client = TestClient(app.app)
    app._git_revision.cache_clear()
    assert client.get("/api/v1/health").status_code == 200
    process = Mock(side_effect=AssertionError("unexpected process during health check"))
    monkeypatch.setattr(app.subprocess, "run", process)
    health = client.get("/api/v1/health").json()
    assert health["status"] == "ready" and health["gpus"] == []
    assert health["gpu_error"] is None
    process.assert_not_called()


def test_skills_endpoint_reads_inventory_once_per_request_and_caches_it(monkeypatch):
    app._read_skills.cache_clear()
    monkeypatch.setattr(app.time, "monotonic", lambda: 100)
    skills = Mock(wraps=app._skills)
    monkeypatch.setattr(app, "_skills", skills)
    assert app.get_skills()["count"] == len(app.get_skills()["skills"])
    assert skills.call_count == 2
    assert app._read_skills.cache_info().misses == 1
    monkeypatch.setattr(app.time, "monotonic", lambda: 116)
    app.get_skills()
    assert app._read_skills.cache_info().misses == 2
