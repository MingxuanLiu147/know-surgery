"""Agent session routes, response comparison examples, and Markdown result reports."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import re
import time
from typing import Any, Callable

from fastapi import APIRouter, HTTPException
from fastapi.responses import PlainTextResponse, JSONResponse
from fastapi.exceptions import RequestValidationError
from fastapi.exception_handlers import request_validation_exception_handler
from starlette.requests import Request
from know_surgery.agent_dispatch import SKILLS, CONFIGURATION_READ_SKILLS
from know_surgery.providers import probe_provider, public_value

from .jobs import FINAL_STATES, JobError
from .schemas import AgentRequest, RunRequest, ProviderTestRequest

_agent_sessions: dict[str, Any] = {}
_agent_tasks: dict[str, asyncio.Task] = {}


def read_response_examples(root: Path) -> list[dict[str, Any]]:
    path = root / "examples" / "response_comparisons.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    rows = payload.get("examples") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        return []
    operations = {"unlearning", "inject", "edit"}
    result = []
    for row in rows:
        if not isinstance(row, dict) or row.get("operation") not in operations:
            continue
        sources = row.get("source_artifacts", [])
        if not isinstance(sources, list):
            sources = []
        result.append(
            {
                **row,
                "source_artifacts": [str(item) for item in sources],
                "sources_available": bool(sources)
                and all((root / str(item)).is_file() for item in sources),
            }
        )
    return result


def build_result_report(results: Any, result_id: str) -> PlainTextResponse:
    try:
        detail = results.get(result_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Result not found.") from exc
    lines = [
        f"# Know-Surgery Report: {detail['name']}",
        "",
        f"- Operation: {detail['operation']}",
        f"- Evidence: {detail['evidence_level']}",
        f"- Artifact: {detail['path']}",
        "",
        "## Metrics",
        "",
        "| Metric | Value | Direction | Source |",
        "|---|---:|---|---|",
    ]
    for metric in detail["metrics"]:
        value = "N/A" if metric["value"] is None else metric["value"]
        lines.append(
            f"| {metric['id']} | {value} | {metric['direction']} | "
            f"{metric['source']} |"
        )
    lines.extend(
        [
            "",
            "## Reproduction",
            "",
            detail.get("command") or "Command artifact unavailable.",
            "",
            "## Limitations",
            "",
            "- The report preserves the evidence level of the source artifacts.",
            "- Missing metrics are reported as N/A and are not replaced with zero.",
        ]
    )
    return PlainTextResponse(
        "\n".join(str(item) for item in lines) + "\n",
        media_type="text/markdown",
        headers={
            "Content-Disposition": (
                f'attachment; filename="know-surgery-{result_id}.md"'
            )
        },
    )


async def provider_validation_error(request: Request, exc: RequestValidationError):
    if request.url.path in {
        "/api/v1/providers/test",
        "/api/v1/plans",
        "/api/v1/agent/sessions",
    }:
        return JSONResponse(
            status_code=422, content={"detail": "Invalid request fields or values."}
        )
    return await request_validation_exception_handler(request, exc)


def create_agent_router(
    api_prefix: str,
    *,
    root: Path,
    jobs: Any,
    results: Any,
    provider_status_fn: Callable[[], list[dict[str, Any]]],
    checked_compose_fn: Callable[[Any, str], dict[str, Any]],
    require_review_fn: Callable[[dict[str, Any], str], None],
    start_configuration_fn: Callable[..., dict[str, Any]],
    agent_tasks_fn: Callable[[], dict[str, asyncio.Task]] | None = None,
) -> APIRouter:
    router = APIRouter()

    @router.get(f"{api_prefix}/providers")
    def providers():
        return {
            "providers": provider_status_fn(),
            "agent_skills": len(SKILLS),
            "bound_skills": len(CONFIGURATION_READ_SKILLS),
        }

    @router.post(f"{api_prefix}/providers/test")
    async def test_connection(request: ProviderTestRequest):
        return await probe_provider(request.provider)

    @router.post(f"{api_prefix}/agent/sessions")
    async def start_agent(request: AgentRequest) -> dict[str, Any]:
        from know_surgery.agent import AgentSession

        tasks = agent_tasks_fn() if agent_tasks_fn is not None else _agent_tasks
        available = {row["id"]: row["configured"] for row in provider_status_fn()}
        if not available.get(request.provider):
            raise HTTPException(
                422,
                "Provider is not configured on the server. / 服务端尚未配置模型服务。",
            )
        if any(not task.done() for task in tasks.values()):
            raise HTTPException(
                409,
                "An autonomous session is already running. / 已有自主任务正在运行。",
            )
        configuration = request.configuration
        composed = None
        if request.execute and configuration is None:
            raise HTTPException(
                409,
                "Execution requires a reviewed configuration. / 请先检查并确认当前任务配置。",
            )
        if configuration is not None:
            composed = await asyncio.to_thread(
                checked_compose_fn, configuration, request.preview_hash
            )
            if request.execute:
                require_review_fn(composed, request.reviewed_config_hash)
            if any(not task.done() for task in tasks.values()):
                raise HTTPException(
                    409,
                    "An autonomous session is already running. / 已有自主任务正在运行。",
                )

        def execute_configuration(session):
            # Parameters are captured from the caller's configuration, never from
            # a model-generated tool argument or a newly inferred plan.
            run_request = RunRequest.model_validate(
                {
                    **configuration.model_dump(),
                    "request_id": f"agent-{session.id}",
                    "preview_hash": composed["preview_hash"],
                    "reviewed_config_hash": request.reviewed_config_hash,
                }
            )
            if session.cancelled.is_set() or time.monotonic() >= session.deadline:
                raise TimeoutError("Session cancelled or time budget exhausted.")
            record = start_configuration_fn(
                run_request,
                abort=lambda: session.cancelled.is_set()
                or time.monotonic() >= session.deadline,
            )
            session.record_configuration_run(record)
            stopping = False
            while record["status"] not in FINAL_STATES:
                if not stopping and (
                    session.cancelled.is_set() or time.monotonic() >= session.deadline
                ):
                    try:
                        jobs.stop(record["id"])
                    except JobError:
                        pass  # The process may have finished between the two checks.
                    stopping = True
                time.sleep(0.2)
                record = jobs.get(record["id"])
            session.record_configuration_run(record)
            return {
                "status": "passed" if record["status"] == "succeeded" else "failed",
                "returncode": record["exit_code"],
                "run_id": record["id"],
                "result_id": record["result_id"],
                "command": record["command"],
                "observation": record,
            }

        session = AgentSession(
            root,
            provider=request.provider,
            modality=request.modality,
            allow_execute=request.execute,
            cuda=request.cuda,
            max_steps=request.max_steps,
            max_cases=request.max_cases,
            timeout=request.timeout,
            configuration=configuration.model_dump()
            if configuration is not None
            else None,
            configuration_preview=composed,
            configuration_runner=execute_configuration
            if configuration is not None
            else None,
        )
        _agent_sessions[session.id] = session
        task = asyncio.create_task(asyncio.to_thread(session.run, request.intent))
        tasks[session.id] = task

        def finish(_):
            tasks.pop(session.id, None)
            _agent_sessions.pop(session.id, None)

        task.add_done_callback(finish)
        return {"session_id": session.id, "status": "pending"}

    @router.get(f"{api_prefix}/agent/sessions/{{session_id}}")
    async def agent_status(session_id: str) -> dict[str, Any]:
        if not re.fullmatch(r"[a-f0-9]{32}", session_id):
            raise HTTPException(404, "Unknown session. / 未找到任务。")
        path = root / "artifacts/agent" / session_id / "trace.json"
        if not path.is_file():
            raise HTTPException(404, "Unknown session. / 未找到任务。")
        trace = json.loads(path.read_text())
        if (
            trace["status"] in {"pending", "running"}
            and session_id not in _agent_sessions
        ):
            trace["status"] = "interrupted"
            trace["error"] = (
                "Server restarted; inspect artifacts before retrying. / 服务已重启，请先检查运行产物。"
            )
        return public_value(trace)

    @router.post(f"{api_prefix}/agent/sessions/{{session_id}}/stop")
    async def stop_agent(session_id: str) -> dict[str, Any]:
        session = _agent_sessions.get(session_id)
        if session is None:
            raise HTTPException(404, "No active session. / 没有运行中的任务。")
        session.cancelled.set()
        return {"session_id": session_id, "status": "cancelling"}

    @router.get(f"{api_prefix}/response-examples")
    def get_response_examples() -> dict[str, Any]:
        rows = read_response_examples(root)
        return {"examples": rows, "count": len(rows)}

    @router.get(f"{api_prefix}/results/{{result_id}}/report")
    def result_report(result_id: str) -> PlainTextResponse:
        return build_result_report(results, result_id)

    return router
