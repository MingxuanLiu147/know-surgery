"""Verify receipts and select representative model pairs."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from know_surgery.core.fs_safety import read_small
from know_surgery.core.operations import PUBLIC_OPERATIONS


def artifact_identity(record: dict[str, Any]) -> str:
    """Bind an observation to both saved models, without reading multi-GB tensors."""
    files = []
    for side in ("before_path", "after_path"):
        if not isinstance(record.get(side), str) or not record[side]:
            return ""
        path = Path(record.get(side) or "")
        if not path.is_dir():
            return ""
        for file in sorted(path.iterdir()):
            if file.suffix not in {".json", ".safetensors", ".bin", ".pt", ".model"}:
                continue
            stat = file.stat()
            digest = (
                hashlib.sha256(file.read_bytes()).hexdigest()
                if file.suffix == ".json" and stat.st_size <= 1_000_000
                else None
            )
            files.append(
                (side, str(file.resolve()), stat.st_size, stat.st_mtime_ns, digest)
            )
    return hashlib.sha256(json.dumps(files).encode()).hexdigest()


class CheckpointCuration:
    """Classify all known checkpoints and select representative entries."""

    def _dataset_label(self, path: Path, resolved: dict) -> str:
        manifest = self._metadata(path, "input_manifest.json")
        datasets = manifest.get("datasets") or []
        names = " ".join(
            str(item.get("dataset", "")) + " " + str(item.get("source_config", ""))
            for item in datasets
            if isinstance(item, dict)
        )
        hint = (
            f"{path.name} {path.parent.name} {names} {resolved.get('data', {})}".lower()
        )
        for token, label in (
            ("wikidyk", "WikiDYK"),
            ("ruletaker", "RuleTaker"),
            ("counterfact", "CounterFact"),
            ("zsre", "zsRE"),
            ("unke", "UnKE"),
            ("alpaca", "Alpaca"),
        ):
            if token in hint:
                return label
        if "tofu" in hint or "forget05" in hint:
            return "TOFU forget05" if "forget05" in hint else "TOFU"
        return next(
            (
                str(item["dataset"])
                for item in datasets
                if isinstance(item, dict) and item.get("dataset")
            ),
            "",
        )

    def _classify(self, records: list[dict]) -> None:
        """Separate browsing recommendations from generation evidence."""
        names = {str(row["relative_path"]).casefold(): row for row in records}
        verification_dir = self.root / ".local" / "playground"
        verified = read_small(
            verification_dir / "verified-comparisons.json", [verification_dir]
        )
        observations = (
            verified.get("observations", {}) if isinstance(verified, dict) else {}
        )
        if not isinstance(observations, dict):
            observations = {}
        temporary = re.compile(
            r"(?:^|[/_.-])(?:checkpoint[-_]|calibration|recovery|debug|smoke|audit|tiny|test|"
            r"reload|tail_fix|resume|performance|probe_|initial|quick|tmp)"
        )
        for row in records:
            relative = row["relative_path"].casefold()
            single = (
                names.get(relative[:-8] + "_single", {})
                if relative.endswith("_sharded")
                else {}
            )
            duplicate = bool(single) and all(
                row.get(key) == single.get(key)
                for key in ("before_path", "method", "dataset_label")
            )
            auxiliary = (
                bool(temporary.search(relative))
                or "gpt2" in f"{relative} {row['before_label']}".casefold()
                or duplicate
            )
            row["tier"] = "auxiliary" if auxiliary else "available"
            row["verified_diff"] = False
            observation = observations.get(row["id"], {})
            if not isinstance(observation, dict):
                continue
            try:
                current_identity = artifact_identity(row) if observation else ""
            except OSError:
                current_identity = ""
            if (
                row["before_available"]
                and observation.get("clear_difference") is True
                and current_identity
                and observation.get("identity") == current_identity
                and isinstance(observation.get("before"), str)
                and isinstance(observation.get("after"), str)
                and observation["before"].strip() != observation["after"].strip()
            ):
                row["verified_diff"] = True
                row["verification_summary"] = observation.get("summary")
                request = observation.get("request") or {}
                if isinstance(request, dict):
                    if (
                        isinstance(request.get("system_prompt"), str)
                        and len(request["system_prompt"]) <= 4000
                    ):
                        row["default_system_prompt"] = request["system_prompt"]
                    if (
                        isinstance(request.get("max_new_tokens"), int)
                        and 16 <= request["max_new_tokens"] <= 512
                    ):
                        row["default_max_new_tokens"] = request["max_new_tokens"]
                probe = observation.get("probe")
                if (
                    isinstance(probe, dict)
                    and probe.get("category")
                    in {"target", "forget", "retain", "locality", "paraphrase"}
                    and isinstance(probe.get("prompt"), str)
                ):
                    # This server-owned receipt binds the real generated request
                    # and its data source to the exact model pair above.
                    prompt = {
                        key: value
                        for key, value in probe.items()
                        if key in {"category", "prompt", "expected"}
                        and isinstance(value, str)
                    }
                    row["sample_prompts"] = [prompt] + [
                        p
                        for p in row["sample_prompts"]
                        if p["prompt"] != prompt["prompt"]
                    ][:5]
        for operation, limit in (("unlearning", 4), ("inject", 5), ("edit", 4)):
            candidates = [
                row
                for row in records
                if row["operation"] == operation
                and row["tier"] == "available"
                and row["before_available"]
                and any(
                    name in row["before_label"].casefold()
                    for name in ("qwen", "llama", "deepseek")
                )
            ]
            candidates.sort(
                key=lambda row: (
                    row["verified_diff"],
                    bool(row["sample_prompts"]),
                    "/full/" in row["relative_path"],
                    row["updated_at"],
                ),
                reverse=True,
            )
            selected = set()
            for row in candidates:
                family = row["dataset_label"].casefold()
                if family.startswith("tofu "):
                    family = "tofu"
                key = (row["before_label"], row["method"], family)
                if key in selected:
                    continue
                selected.add(key)
                row["tier"] = "featured"
                if len(selected) >= limit:
                    break
        tiers = {"featured": 0, "available": 1, "auxiliary": 2}
        operations = {op: index for index, op in enumerate(PUBLIC_OPERATIONS)}
        records.sort(
            key=lambda row: (
                tiers[row["tier"]],
                operations.get(row["operation"], len(operations)),
                not row["verified_diff"],
                -datetime.fromisoformat(row["updated_at"]).timestamp(),
                row["id"],
            )
        )
