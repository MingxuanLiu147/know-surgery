"""Manage a separately spawned model-pair inference worker."""

from __future__ import annotations

import multiprocessing as mp
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any

from fastapi import HTTPException

from ..schemas import PlaygroundGenerate, PlaygroundLoad
from .discovery import CheckpointCatalog


def idle_status():
    return {
        "state": "idle",
        "checkpoint_id": None,
        "before_label": None,
        "after_label": None,
        "operation": None,
        "method": None,
        "artifact_type": None,
        "load_mode": None,
        "device": None,
        "dtype": None,
        "loaded_at": None,
        "error": None,
    }


class PlaygroundManager:
    """One worker per server. Only explicit load creates a process or uses CUDA."""

    load_timeout = 600
    generation_timeout = 300
    stop_grace = 10

    def __init__(self, discovery: CheckpointCatalog, worker_target=None, context=None):
        from ..playground_worker import worker_main

        self.discovery = discovery
        self.target = worker_target or worker_main
        self.context = context or mp.get_context("spawn")
        self.lock = threading.RLock()
        self.lifecycle = threading.Lock()
        self.reaping = threading.Lock()
        self.process = self.connection = self.stop_event = None
        self.state = idle_status()
        self.pending: dict[str, Any] = {}
        self._spec = None

    def status(self):
        with self.lock:
            return dict(self.state)

    def _unload(self):
        with self.lock:
            process, connection, stop = self.process, self.connection, self.stop_event
            self.process = self.connection = self.stop_event = None
            self.state = idle_status()
            for pending in self.pending.values():
                pending.update(error="Models were unloaded. / 模型已卸载。")
                pending["event"].set()
            self.pending.clear()
        if process:
            stop.set()
            self._reap(process)
            with self.lock:
                connection.close()
        return self.status()

    def _reap(self, process):
        with self.reaping:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)

    def unload(self):
        with self.lifecycle:
            return self._unload()

    def load(self, request: PlaygroundLoad):
        spec = self.discovery.resolve(request)
        with self.lifecycle:
            self._unload()
            return self._start(spec)

    def _start(self, spec):
        parent, child = self.context.Pipe()
        stop = self.context.Event()
        process = self.context.Process(
            target=self.target, args=(child, stop, spec), daemon=True
        )
        with self.lock:
            try:
                self.process, self.connection, self.stop_event = process, parent, stop
                self._spec = spec
                self.state.update(
                    state="loading",
                    checkpoint_id=spec["id"],
                    before_label=spec["before_label"],
                    after_label=spec["name"],
                    **{
                        key: spec[key]
                        for key in ("operation", "method", "artifact_type", "load_mode")
                    },
                )
                process.start()
                threading.Thread(
                    target=self._receive, args=(process, parent), daemon=True
                ).start()
            except (OSError, RuntimeError) as error:
                self.process = self.connection = self.stop_event = None
                self.state.update(
                    state="error",
                    error=f"Could not start inference: {error} / 无法启动推理进程。",
                )
                parent.close()
            finally:
                child.close()
        return self.status()

    def _receive(self, process, connection):
        deadline = time.monotonic() + self.load_timeout
        try:
            while True:
                if not connection.poll(0.25):
                    with self.lock:
                        if self.process is not process:
                            return
                        if (
                            self.state["state"] == "loading"
                            and time.monotonic() > deadline
                        ):
                            raise TimeoutError(
                                "Loading timed out. / 模型加载超时，请卸载后重试。"
                            )
                    if not process.is_alive():
                        raise RuntimeError(
                            "Inference worker exited. / 推理进程已退出，请重新加载。"
                        )
                    continue
                message = connection.recv()
                with self.lock:
                    if self.process is not process:
                        return
                    if message["type"] == "ready":
                        self.state.update(
                            state="ready",
                            loaded_at=datetime.now(timezone.utc).isoformat(),
                            **message["details"],
                        )
                    elif message["type"] == "fatal":
                        raise RuntimeError(message["error"])
                    else:
                        pending = self.pending.get(message["id"])
                        if pending is not None:
                            pending.update(message)
                            pending["event"].set()
                        self.state.update(state="ready", error=message.get("error"))
                        if message.get("result", {}).get("load_mode"):
                            self.state["load_mode"] = message["result"]["load_mode"]
        except (EOFError, OSError, RuntimeError, TimeoutError) as error:
            with self.lock:
                if self.process is process:
                    self.state.update(
                        state="error",
                        error=str(error)
                        or "Worker disconnected. / 推理进程连接已断开。",
                    )
                    for pending in self.pending.values():
                        pending.update(error=self.state["error"])
                        pending["event"].set()
            self._reap(process)
        finally:
            with self.lock:
                connection.close()

    def generate(self, request: PlaygroundGenerate):
        token = uuid.uuid4().hex
        pending = {"event": threading.Event()}
        with self.lock:
            if self.state["state"] != "ready":
                raise HTTPException(
                    409, "Load models and wait for Ready. / 请先加载模型并等待就绪。"
                )
            self.stop_event.clear()
            self.pending[token] = pending
            self.state.update(state="generating", error=None)
            try:
                self.connection.send({"id": token, "request": request.model_dump()})
            except (OSError, EOFError) as error:
                self.pending.pop(token, None)
                self.state.update(
                    state="error",
                    error="Worker disconnected. / 推理进程连接已断开，请重新加载。",
                )
                raise HTTPException(503, self.state["error"]) from error
        if not pending["event"].wait(timeout=self.generation_timeout):
            self.stop()
            pending["event"].wait(timeout=self.stop_grace + 1)
            pending["error"] = (
                "Generation timed out; reduce output length. / 生成超时，请缩短输出长度后重试。"
            )
        with self.lock:
            self.pending.pop(token, None)
        if pending.get("error"):
            raise HTTPException(422, pending["error"])
        return pending["result"]

    def stop(self):
        with self.lock:
            if (
                self.stop_event
                and self.state["state"] == "generating"
                and not self.stop_event.is_set()
            ):
                self.stop_event.set()
                token = next(iter(self.pending))
                threading.Thread(
                    target=self._stop_fallback,
                    args=(self.process, token, self.pending[token]),
                    daemon=True,
                ).start()
            return dict(self.state)

    def _stop_fallback(self, process, token, pending):
        """A stuck CUDA call cannot ignore Stop indefinitely; restart this pair."""
        if pending["event"].wait(timeout=self.stop_grace):
            return
        with self.lifecycle:
            with self.lock:
                if (
                    self.process is not process
                    or self.pending.get(token) is not pending
                    or self.state["state"] != "generating"
                ):
                    return
                spec = self._spec
            self._unload()
            self._start(spec)
