"""Discover and resolve locally available checkpoint pairs."""

from __future__ import annotations

import hashlib
import os
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import HTTPException

from know_surgery.core.fs_safety import (
    contained,
    loading_files_safe,
    read_small,
    weights_present,
)

from ..catalog import RepositoryCatalog
from ..schemas import PlaygroundLoad
from .curation import CheckpointCuration
from .prompts import SavedPrompts
from .sources import CheckpointSources


class CheckpointCatalog(CheckpointCuration, SavedPrompts, CheckpointSources):
    """Discover saved text-model artifacts without loading model weights."""

    def __init__(self, root: Path, catalog: RepositoryCatalog):
        self.root, self.catalog = root.resolve(), catalog
        self.roots = [
            self.root / "saves" / part
            for part in ("unlearn", "inject", "edit", "mm_unlearn")
        ]
        self.roots += [
            Path(p).expanduser().resolve()
            for p in os.getenv("KNOW_SURGERY_PLAYGROUND_ROOTS", "").split(os.pathsep)
            if p
        ]
        self.cache_roots = catalog._model_cache_roots({})
        self.registered_roots: list[Path] = []
        self._cached: dict[str, Any] | None = None
        self._at = 0.0
        self._lock = threading.Lock()
        self._refresh_lock = threading.Lock()
        self._metadata_files = None
        self._cache_entries = None

    @contextmanager
    def _scan_cache(self):
        self._metadata_files, self._cache_entries = {}, {}
        try:
            yield
        finally:
            self._metadata_files = self._cache_entries = None

    def listing(self, refresh: bool = False) -> dict[str, Any]:
        # Keep a complete catalogue visible while the next inventory is being built.
        cached = self._cached
        if refresh or cached is None:
            return self.snapshot(refresh=refresh)
        if time.monotonic() - self._at >= 120 and self._refresh_lock.acquire(False):
            threading.Thread(target=self._refresh_listing, daemon=True).start()
        return cached

    def _refresh_listing(self):
        try:
            self.snapshot()
        finally:
            self._refresh_lock.release()

    def _directories(self):
        seen = set()
        for root in self.roots:
            if not root.is_dir():
                continue
            pending = [(root, 0)]
            while pending:
                path, depth = pending.pop()
                if not contained(path, [root]) or path.resolve() in seen:
                    continue
                seen.add(path.resolve())
                yield path
                if depth < 3:
                    try:
                        pending.extend(
                            (p, depth + 1)
                            for p in path.iterdir()
                            if p.is_dir()
                            and not p.name.startswith(".")
                            and p.name != "__pycache__"
                        )
                    except OSError:
                        continue

    def _metadata(self, path: Path, name: str):
        # Checkpoint subdirectories inherit run configuration, not sibling outputs.
        for ancestor in [path, *list(path.parents)[:3]]:
            if not contained(ancestor, self.roots):
                break
            filename = ancestor / name
            memo = self._metadata_files if self._metadata_files is not None else {}
            if filename not in memo:
                memo[filename] = read_small(filename, self.roots)
            value = memo[filename]
            if isinstance(value, dict) and value:
                return value
        return {}

    def snapshot(self, refresh: bool = False) -> dict[str, Any]:
        with self._lock, self._scan_cache():
            if not refresh and self._cached and time.monotonic() - self._at < 120:
                return self._cached
            local_models = []
            resolved_sources = {}
            for model in self.catalog.models():
                if model["modality"] == "text":
                    source = model.get("source")
                    resolved = self._resolve_base(source, registered=True)
                    resolved_sources[source] = resolved
                    if resolved:
                        local_models.append(
                            {"id": model["id"], "label": model["id"], "path": resolved}
                        )
            records = []
            for path in self._directories():
                try:
                    files = {file.name for file in path.iterdir()}
                except OSError:
                    continue
                if not files.intersection(
                    {
                        "config.json",
                        "adapter_config.json",
                        "edit_artifact.json",
                        "inject_artifact.json",
                        "loreft_config.json",
                    }
                ):
                    continue
                if not loading_files_safe(path, self.roots + self.cache_roots):
                    continue
                edit = read_small(path / "edit_artifact.json", self.roots)
                adapter = read_small(path / "adapter_config.json", self.roots)
                inject = read_small(path / "inject_artifact.json", self.roots)
                config = read_small(path / "config.json", self.roots)
                if not all(
                    isinstance(item, dict) for item in (edit, adapter, inject, config)
                ):
                    continue
                # The text playground cannot supply image/video model inputs.
                if any(
                    "ConditionalGeneration" in str(a)
                    for a in config.get("architectures", [])
                ):
                    continue
                if "edit_artifact.json" in files:
                    state = edit.get("state") or {}
                    filename = state.get("file") if isinstance(state, dict) else None
                    if not (
                        config
                        and weights_present(path, self.roots)
                        and isinstance(filename, str)
                        and Path(filename).name == filename
                        and contained(path / filename, self.roots)
                        and (path / filename).is_file()
                        and (path / filename).stat().st_size
                    ):
                        continue
                    kind = "edit_artifact"
                elif "adapter_config.json" in files:
                    if not adapter or not weights_present(
                        path, self.roots, adapter=True
                    ):
                        continue
                    kind = "peft_adapter"
                elif inject.get("method") == "loreft" or "loreft_config.json" in files:
                    keys = config.get("sorted_keys", [])
                    if not keys or not all(
                        isinstance(key, str)
                        and Path(key).name == key
                        and contained(path / f"intkey_{key}.bin", self.roots)
                        and (path / f"intkey_{key}.bin").is_file()
                        and (path / f"intkey_{key}.bin").stat().st_size
                        for key in keys
                    ):
                        continue
                    kind = "loreft_intervention"
                elif config and weights_present(path, self.roots):
                    kind = "full_model"
                else:
                    continue
                training = self._metadata(path, "training_artifact.json")
                resolved = self._metadata(path, "resolved_config.yaml")
                source = next(
                    (
                        item.get("base_model_name_or_path")
                        for item in (training, adapter, inject)
                        if item.get("base_model_name_or_path")
                    ),
                    None,
                )
                model_config = resolved.get("model") or {}
                if not isinstance(model_config, dict):
                    model_config = {}
                model_args = model_config.get("model_args") or {}
                source = source or (
                    model_args.get("pretrained_model_name_or_path")
                    if isinstance(model_args, dict)
                    else None
                )
                source = source if isinstance(source, str) else None
                if source not in resolved_sources:
                    resolved_sources[source] = self._resolve_base(source)
                before = resolved_sources[source]
                operation = next(
                    (
                        v
                        for k, v in (
                            ("unlearn", "unlearning"),
                            ("mm_unlearn", "unlearning"),
                            ("inject", "inject"),
                            ("edit", "edit"),
                        )
                        if k in path.parts
                    ),
                    "edit",
                )
                trainer = resolved.get("trainer") or {}
                method = (
                    training.get("method")
                    or edit.get("method")
                    or adapter.get("peft_type")
                    or inject.get("method")
                    or (trainer.get("handler") if isinstance(trainer, dict) else None)
                    or "Full model"
                )
                relative = (
                    str(path.relative_to(self.root))
                    if path.is_relative_to(self.root)
                    else path.name
                )
                records.append(
                    {
                        "id": hashlib.sha256(str(path.resolve()).encode()).hexdigest()[
                            :16
                        ],
                        "name": path.name,
                        "relative_path": relative,
                        "after_path": str(path.resolve()),
                        "before_path": before,
                        "before_available": bool(before),
                        "before_label": self._base_label(source, before, local_models),
                        "operation": operation,
                        "method": str(method),
                        "artifact_type": kind,
                        "dataset_label": self._dataset_label(path, resolved),
                        "updated_at": datetime.fromtimestamp(
                            path.stat().st_mtime, timezone.utc
                        ).isoformat(),
                        "default_prompt_mode": "completion"
                        if operation == "edit"
                        or (model_config.get("template_args") or {}).get(
                            "apply_chat_template"
                        )
                        is False
                        else "chat",
                        "sample_prompts": self._prompts(path),
                        "default_system_prompt": str(
                            (model_config.get("template_args") or {}).get(
                                "system_prompt"
                            )
                            or ""
                        ),
                        "default_max_new_tokens": 128,
                    }
                )
            records.sort(key=lambda row: row["id"])
            self._classify(records)
            self._cached = {"checkpoints": records, "local_models": local_models}
            self._at = time.monotonic()
            return self._cached

    def resolve(self, request: PlaygroundLoad) -> dict[str, Any]:
        snapshot = self.snapshot()
        record = next(
            (
                row
                for row in snapshot["checkpoints"]
                if row["id"] == request.checkpoint_id
            ),
            None,
        )
        if record is None:
            raise HTTPException(
                404, "Saved weights not found. / 未找到已保存的模型权重。"
            )
        record = dict(record)
        if request.before_model_override:
            base = next(
                (
                    m
                    for m in snapshot["local_models"]
                    if m["id"] == request.before_model_override
                ),
                None,
            )
            if not base:
                raise HTTPException(
                    400, "Select a registered local model. / 请选择已注册的本地模型。"
                )
            record.update(before_path=base["path"], before_label=base["label"])
        if not record["before_path"]:
            raise HTTPException(
                400, "Select the original local base model. / 请选择原始本地基座模型。"
            )
        if not loading_files_safe(
            Path(record["after_path"]), self.roots + self.cache_roots
        ) or not loading_files_safe(
            Path(record["before_path"]),
            self.roots + self.cache_roots + self.registered_roots,
        ):
            raise HTTPException(
                403,
                "Model files are outside allowed local directories. / 模型文件超出允许的本地目录。",
            )
        record.update(
            request.model_dump(exclude={"checkpoint_id", "before_model_override"})
        )
        return record
