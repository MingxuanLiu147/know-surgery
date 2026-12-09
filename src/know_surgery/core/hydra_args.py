"""Build Hydra CLI arguments without changing nested value types."""

import json
import re
import sys
from typing import Any


def surgery_argv(operation: str, modality: str) -> list[str]:
    """Start a surgery command with the interpreter used by the caller."""
    return [
        sys.executable,
        "src/surgery.py",
        "--config-name=surgery.yaml",
        f"operation={operation}",
        f"modality={modality}",
    ]


def encode_hydra_override(value: Any, *, nested: bool = False) -> str:
    """Serialize typed plan values using Hydra's unquoted mapping-key syntax."""
    if isinstance(value, dict):
        entries = []
        for key, item in value.items():
            if not isinstance(key, str) or not re.fullmatch(
                r"[A-Za-z_][A-Za-z0-9_./@-]*", key
            ):
                raise ValueError(f"Invalid nested override key: {key}")
            entries.append(f"{key}: {encode_hydra_override(item, nested=True)}")
        return "{" + ", ".join(entries) + "}"
    if isinstance(value, list):
        return (
            "["
            + ", ".join(encode_hydra_override(item, nested=True) for item in value)
            + "]"
        )
    if isinstance(value, str):
        if "${" in value or any(ord(char) < 32 for char in value):
            raise ValueError("Unsafe override value")
        # Top-level strings may intentionally contain Hydra list/group syntax.
        if nested:
            from hydra.core.override_parser.types import Quote, QuotedString

            return QuotedString(value, Quote.double).with_quotes()
        return value
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _split_override_token(token: str) -> tuple[str, str, str] | None:
    if "=" not in token:
        return None
    prefix = ""
    rest = token
    if rest.startswith("++"):
        prefix, rest = "++", rest[2:]
    elif rest.startswith("+"):
        prefix, rest = "+", rest[1:]
    key, value = rest.split("=", 1)
    return prefix, key, value


def expand_short_overrides(
    overrides: list[str], *, modality: str = "text"
) -> list[str]:
    """Expand short path overrides (model_path/tokenizer_path/processor_path) for CLI ergonomy."""
    normalized: list[str] = []
    i = 0
    while i < len(overrides):
        token = overrides[i]
        if token == "--model-path" and i + 1 < len(overrides):
            normalized.append(f"model_path={overrides[i + 1]}")
            i += 2
            continue
        if token.startswith("--model-path="):
            normalized.append(f"model_path={token.split('=', 1)[1]}")
            i += 1
            continue
        normalized.append(token)
        i += 1

    explicit_keys = set()
    for token in normalized:
        parsed = _split_override_token(token)
        if parsed is not None:
            explicit_keys.add(parsed[1])

    has_tokenizer = bool(
        explicit_keys
        & {"tokenizer_path", "model.tokenizer_args.pretrained_model_name_or_path"}
    )
    has_processor = bool(explicit_keys & {"processor_path", "model.processor_path"})

    expanded: list[str] = []
    for token in normalized:
        parsed = _split_override_token(token)
        if parsed is None:
            expanded.append(token)
            continue
        prefix, key, value = parsed
        if key == "model_path":
            if modality == "multimodal":
                expanded.append(f"{prefix}model.model_path={value}")
                if not has_processor:
                    expanded.append(f"{prefix}model.processor_path={value}")
            else:
                expanded.append(
                    f"{prefix}model.model_args.pretrained_model_name_or_path={value}"
                )
                if not has_tokenizer:
                    expanded.append(
                        f"{prefix}model.tokenizer_args.pretrained_model_name_or_path={value}"
                    )
        elif key == "tokenizer_path":
            expanded.append(
                f"{prefix}model.tokenizer_args.pretrained_model_name_or_path={value}"
            )
        elif key == "processor_path":
            expanded.append(f"{prefix}model.processor_path={value}")
        else:
            expanded.append(token)
    return expanded
