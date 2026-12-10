"""Resolve base checkpoints within playground trust boundaries."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

from know_surgery.core.fs_safety import contained, loading_files_safe, weights_present

from ..catalog import CatalogError
from ..schemas import ComposeRequest


class CheckpointSources:
    """Resolve supported local bases within explicit playground roots."""

    def _entries(self, cache: Path):
        entries = self._cache_entries if self._cache_entries is not None else {}
        if cache not in entries:
            try:
                entries[cache] = tuple(cache.iterdir())
            except OSError:
                entries[cache] = ()
        return entries[cache]

    def _resolve_base(self, source: Any, registered: bool = False) -> str | None:
        if not isinstance(source, str) or not source:
            return None
        candidate = self.root / Path(source).expanduser()
        if candidate.exists() and not (
            registered or contained(candidate, self.cache_roots + self.roots)
        ):
            return None
        model = {
            "model_handler": "AutoModelForCausalLM",
            "model_args": {"pretrained_model_name_or_path": source},
            "tokenizer_args": {"pretrained_model_name_or_path": source},
        }
        try:
            resolved = self.catalog.resolve_cached_sources(
                ComposeRequest(operation="edit"), yaml.safe_dump({"model": model})
            )
            result = next(
                item["path"]
                for item in resolved["changes"]
                if item["component"] == "model"
            )
            allowed = (
                self.cache_roots + self.roots + ([Path(result)] if registered else [])
            )
            if weights_present(Path(result), allowed) and loading_files_safe(
                Path(result), allowed
            ):
                if registered and Path(result) not in self.registered_roots:
                    self.registered_roots.append(Path(result))
                return str(Path(result).resolve())
            return None
        except (CatalogError, StopIteration, ValueError, OSError):
            # Relocated absolute directory names are aliases, not new remote IDs.
            # Never relax validation for an existing-but-invalid directory, a
            # pinned snapshot, or an ambiguous basename across repositories.
            if (
                not Path(source).is_absolute() and not registered
            ) or candidate.exists():
                return None
            if "snapshots" in candidate.parts or re.fullmatch(
                r"[0-9a-f]{40}", candidate.name
            ):
                return None
            name = candidate.name.casefold()
            choices: set[str] = set()
            registered_sources = {
                model["source"]
                for model in self.catalog.models()
                if model.get("modality") == "text"
                and isinstance(model.get("source"), str)
                and (
                    str(model["id"]).casefold() == name
                    or Path(model["source"]).name.casefold() == name
                )
                and model["source"] != source
            }
            # A registered HF repository disambiguates equal basenames from
            # different organizations. Multiple registered identities do not.
            if len(registered_sources) > 1:
                return None
            for alias in registered_sources:
                if not Path(alias).is_absolute() or Path(alias).is_dir():
                    resolved = self._resolve_base(alias, registered=True)
                    if resolved:
                        choices.add(resolved)
            if choices:
                return next(iter(choices)) if len(choices) == 1 else None
            for cache in self.cache_roots:
                if not cache.is_dir():
                    continue
                for directory in self._entries(cache):
                    if (
                        directory.name.casefold() == name
                        and weights_present(directory, self.cache_roots)
                        and loading_files_safe(directory, self.cache_roots)
                    ):
                        choices.add(str(directory.resolve()))
            if choices:
                return next(iter(choices)) if len(choices) == 1 else None
            repositories: dict[str, list[Path]] = {}
            expected_repository = next(
                (
                    "models--" + s.replace("/", "--")
                    for s in registered_sources
                    if not Path(s).is_absolute()
                ),
                None,
            )
            if not Path(source).is_absolute() and len(Path(source).parts) == 2:
                expected_repository = "models--" + source.replace("/", "--")
            for cache in self.cache_roots:
                if not cache.is_dir():
                    continue
                for directory in self._entries(cache):
                    if (
                        directory.name.startswith("models--")
                        and directory.name.split("--")[-1].casefold() == name
                        and (
                            expected_repository is None
                            or directory.name.casefold()
                            == expected_repository.casefold()
                        )
                        and contained(directory, self.cache_roots)
                    ):
                        repositories.setdefault(directory.name.casefold(), []).append(
                            directory
                        )
            if len(repositories) != 1:
                return None
            for directory in next(iter(repositories.values())):
                snapshots = directory / "snapshots"
                if not snapshots.is_dir():
                    continue
                candidates = list(snapshots.iterdir())
                reference = directory / "refs" / "main"
                if (
                    contained(reference, self.cache_roots)
                    and reference.is_file()
                    and reference.stat().st_size < 200
                ):
                    revision = reference.read_text().strip()
                    if re.fullmatch(r"[0-9a-f]{40}", revision):
                        candidates = [snapshots / revision]
                valid = [
                    p
                    for p in candidates
                    if weights_present(p, self.cache_roots)
                    and loading_files_safe(p, self.cache_roots)
                ]
                if len(valid) == 1:
                    choices.add(str(valid[0].resolve()))
            return next(iter(choices)) if len(choices) == 1 else None

    @staticmethod
    def _base_label(source, before, local_models):
        if before:
            matched = next(
                (
                    model["label"]
                    for model in local_models
                    if Path(model["path"]).resolve() == Path(before).resolve()
                ),
                None,
            )
            if matched:
                return matched
        for value in (before, source):
            if not value:
                continue
            path = Path(value)
            for part in path.parts:
                if part.startswith("models--"):
                    return "/".join(part[len("models--") :].split("--", 1))
            if not path.is_absolute() and len(path.parts) == 2:
                return str(value)
        name = Path(str(source or before)).name if source or before else ""
        return "Saved base model" if re.fullmatch(r"[0-9a-f]{40}", name) else name
