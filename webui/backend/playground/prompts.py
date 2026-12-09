"""Extract saved prompts with bounded artifact reads."""

from __future__ import annotations

import json
import re
from pathlib import Path

from know_surgery.core.fs_safety import contained, read_small


def _large_prediction_samples(
    path: Path, roots: list[Path], *, array_key: str | None = "predictions"
) -> list[dict]:
    """Read a bounded prefix of large evaluation arrays without loading the full file."""
    if not contained(path, roots) or not path.is_file():
        return []
    decoder = json.JSONDecoder()
    buffer, started, total = "", False, 0
    rows = []
    try:
        with path.open(encoding="utf-8") as stream:
            while total < 8_000_000 and len(rows) < 150:
                chunk = stream.read(65536)
                total += len(chunk)
                buffer += chunk
                if not started:
                    match = (
                        re.search(r'"' + re.escape(array_key) + r'"\s*:\s*\[', buffer)
                        if array_key
                        else re.match(r"\s*\[", buffer)
                    )
                    if not match:
                        if not chunk:
                            break
                        continue
                    buffer = buffer[match.end() :]
                    started = True
                while buffer:
                    buffer = buffer.lstrip(" \n\r\t,")
                    if buffer.startswith("]"):
                        return rows
                    try:
                        value, end = decoder.raw_decode(buffer)
                    except ValueError:
                        break
                    if isinstance(value, dict):
                        rows.append(value)
                    buffer = buffer[end:]
                    if len(rows) >= 150:
                        return rows
                if not chunk:
                    break
    except (OSError, UnicodeError):
        pass
    return rows


class SavedPrompts:
    """Read bounded example prompts from actual saved artifacts."""

    def _prompts(self, path: Path) -> list[dict[str, str]]:
        prompts: list[dict[str, str]] = []
        seen: set[str] = set()
        counts: dict[str, int] = {}

        def clean_prompt(prompt):
            # Older evaluation files decoded chat tokens to role headers.
            # Recover the exact user text, rather than wrapping a chat twice.
            if (
                prompt.startswith("system\n\n")
                and "user\n\n" in prompt
                and "assistant\n\n" in prompt
            ):
                return (
                    prompt.split("user\n\n", 1)[1].rsplit("assistant\n\n", 1)[0].strip()
                )
            return prompt.strip()

        def walk(value, category="target", depth=0):
            if len(prompts) >= 30 or depth > 9:
                return
            if isinstance(value, list):
                for item in value[:100]:
                    walk(item, category, depth + 1)
            elif isinstance(value, dict):
                declared = str(
                    value.get("category")
                    or value.get("question_type")
                    or value.get("role")
                    or value.get("split")
                    or ""
                ).lower()
                category = next(
                    (
                        name
                        for name in (
                            "forget",
                            "retain",
                            "locality",
                            "paraphrase",
                            "target",
                        )
                        if name in declared
                    ),
                    category,
                )
                if declared == "generality":
                    category = "paraphrase"
                if declared == "portability":
                    return
                prompt = value.get("question", value.get("prompt", value.get("input")))
                expected = value.get(
                    "target_new",
                    value.get(
                        "ground_truth", value.get("expected", value.get("answer"))
                    ),
                )
                if isinstance(expected, dict):
                    expected = expected.get("str")
                if isinstance(expected, list):
                    expected = next((v for v in expected if isinstance(v, str)), None)
                if isinstance(prompt, str):
                    prompt = clean_prompt(prompt)
                if (
                    isinstance(prompt, str)
                    and "{}" in prompt
                    and isinstance(value.get("subject"), str)
                ):
                    prompt = prompt.replace("{}", value["subject"])
                if (
                    isinstance(prompt, str)
                    and prompt.strip()
                    and prompt not in seen
                    and counts.get(category, 0) < 3
                ):
                    seen.add(prompt)
                    counts[category] = counts.get(category, 0) + 1
                    prompts.append(
                        {
                            "category": category,
                            "prompt": prompt,
                            **(
                                {"expected": expected}
                                if isinstance(expected, str)
                                else {}
                            ),
                        }
                    )
                items = list(value.items())
                if any(str(key).endswith("_ROUGE") for key, _ in items):
                    items.sort(
                        key=lambda pair: 0
                        if str(pair[0]).startswith("forget_")
                        else 1
                        if str(pair[0]).startswith("retain_")
                        else 2
                    )
                for key, item in items:
                    if "portability" in key.lower():
                        continue
                    next_category = next(
                        (
                            c
                            for c in ("locality", "paraphrase", "forget", "retain")
                            if c in key.lower()
                        ),
                        category,
                    )
                    if "rephrase" in key.lower():
                        next_category = "paraphrase"
                    if key.startswith(("ra_", "wf_")):
                        next_category = "retain"
                    if category == "locality":
                        next_category = "locality"
                    if key in {"rephrase_prompts", "paraphrase_prompts"} and isinstance(
                        item, list
                    ):
                        item = [
                            {"prompt": p, "expected": expected}
                            if isinstance(p, str)
                            else p
                            for p in item
                        ]
                    walk(item, next_category, depth + 1)

        for ancestor in [path, *list(path.parents)[:3]]:
            if not contained(ancestor, self.roots):
                break
            manifest = read_small(ancestor / "input_manifest.json", self.roots)
            for dataset in (
                manifest.get("datasets", []) if isinstance(manifest, dict) else []
            ):
                if (
                    not isinstance(dataset, dict)
                    or "wikidyk" not in str(dataset.get("dataset", "")).lower()
                ):
                    continue
                for entry in dataset.get("files", []):
                    if not isinstance(entry, dict) or not isinstance(
                        entry.get("path"), str
                    ):
                        continue
                    data_file = self.root / entry["path"]
                    # Follow only the registered checkout data root, never arbitrary
                    # paths appearing in an imported manifest.
                    data_roots = [self.root / "data"]
                    if not contained(data_file, data_roots):
                        continue
                    rows = _large_prediction_samples(
                        data_file, data_roots, array_key=None
                    )
                    for row in rows[:6]:
                        for category, example in (row.get("eval") or {}).items():
                            if isinstance(example, dict) and isinstance(
                                example.get("prompt"), str
                            ):
                                walk(
                                    {
                                        "question_type": category,
                                        "prompt": example["prompt"] + "\nAnswer:",
                                        "expected": example.get("answer"),
                                    }
                                )
            files = [
                ancestor / "edit_requests_preview.json",
                ancestor / "input_manifest.json",
                *sorted(ancestor.glob("*_EVAL.json")),
                *sorted(ancestor.glob("evals/*_EVAL.json")),
                *sorted(ancestor.glob("eval/*_EVAL.json")),
                *sorted((ancestor / "eval" / path.name).glob("*_EVAL.json")),
            ]
            for file in files:
                value = read_small(file, self.roots)
                if not value and file.is_file() and file.stat().st_size > 8_000_000:
                    value = _large_prediction_samples(file, self.roots)
                walk(value)
            if len(prompts) >= 15:
                break
        # At least one real example per available category precedes duplicates;
        # a long forget or target array must not hide retention/locality probes.
        first = {}
        for item in prompts:
            first.setdefault(item["category"], item)
        chosen = list(first.values())
        for item in prompts:
            if item not in chosen:
                chosen.append(item)
        if len(prompts) <= 6:
            return prompts
        return chosen[:6]
