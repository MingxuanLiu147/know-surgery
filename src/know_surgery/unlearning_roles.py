"""Inspect local QA role bindings without loading a model."""

import glob
import hashlib
import json
from pathlib import Path
import unicodedata


def read_records(path):
    """Read one JSON array or JSONL input and hash the exact bytes parsed."""
    path = Path(path).resolve(strict=True)
    raw = path.read_bytes()
    content = raw.decode("utf-8-sig").strip()
    rows = (
        json.loads(content)
        if content.startswith("[")
        else [json.loads(line) for line in content.splitlines() if line.strip()]
    )
    if (
        not isinstance(rows, list)
        or not rows
        or not all(isinstance(row, dict) for row in rows)
    ):
        raise ValueError(f"Expected nonempty JSON objects in {path}")
    return rows, {
        "path": str(path),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "records": len(rows),
    }


def role_conflicts(scopes):
    """Find identical questions across roles, including inconsistent target answers."""

    def key(text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Each QA row requires nonempty question and answer text")
        return " ".join(unicodedata.normalize("NFKC", text).casefold().split())

    # Keep one witness per retain row. Repeated records cannot create a cross product.
    by_question, by_pair = {}, {}
    for index, row in enumerate(scopes["forget"]):
        question, answer = key(row["question"]), key(row["answer"])
        by_question.setdefault(question, index)
        by_pair.setdefault((question, answer), index)
    conflicts = []
    for index, row in enumerate(scopes["retain"]):
        question, answer = key(row["question"]), key(row["answer"])
        if question in by_question:
            pair = (question, answer)
            conflicts.append(
                {
                    "forget_index": by_pair.get(pair, by_question[question]),
                    "retain_index": index,
                    "question": row["question"],
                    "kind": "same_qa" if pair in by_pair else "contradictory_answers",
                }
            )
    return conflicts


def inspect_local_roles(data, root):
    """Audit both configured canonical text QA files, including records outside a smoke slice."""
    scopes, sources = {}, {}
    for role in ("forget", "retain"):
        adapter = (data.get(role) or {}).get(f"Canonical_{role}")
        if not adapter:
            return None
        args = adapter["args"]
        hf = args["hf_args"]
        binding = hf.get("data_files")
        split = hf.get("split", "train")
        # Slices/virtual datasets can select an arbitrary subset of physical rows.
        unavailable = {
            "status": "unreviewed",
            "disjoint": None,
            "conflicts": [],
            "reason": "Scope audit supports plain local JSON/JSONL files and named unsliced splits.",
        }
        if (
            hf.get("path") != "json"
            or not isinstance(split, str)
            or not split.isidentifier()
            or hf.get("field")
        ):
            return unavailable
        if isinstance(binding, dict):
            binding = binding.get(split)
        paths = [binding] if isinstance(binding, str) else binding
        if (
            not isinstance(paths, list)
            or not paths
            or any(
                not isinstance(item, str)
                or "://" in item
                or glob.has_magic(item)
                or Path(item).suffix.lower() not in (".json", ".jsonl")
                for item in paths
            )
        ):
            return unavailable
        role_rows, files = [], []
        for item in paths:
            rows, identity = read_records(Path(root) / item)
            files.append(identity)
            for row in rows:
                if row.get("dataset_role", role) != role:
                    raise ValueError(
                        f"A source row declares a different role from {role}"
                    )
                role_rows.append(
                    {
                        "question": row[args["question_key"]],
                        "answer": row[args["answer_key"]],
                    }
                )
        sources[role] = (
            files[0] if len(files) == 1 else {"files": files, "records": len(role_rows)}
        )
        scopes[role] = role_rows
    conflicts = role_conflicts(scopes)
    return {
        "status": "checked",
        "sources": sources,
        "conflicts": conflicts,
        "disjoint": not conflicts,
    }
