"""Stable wire format for the parameter-review fingerprint."""

import hashlib
import json


def semantic_config(value):
    if isinstance(value, dict):
        return {
            key: semantic_config(item)
            for key, item in value.items()
            if key
            not in {
                "invocation_command",
                "task_name",
                "hydra",
                "output_dir",
                "work_dir",
                "logging_dir",
                "reviewed_config_hash",
            }
        }
    if isinstance(value, list):
        return [semantic_config(item) for item in value]
    return value


def review_digest(config: dict, inputs: dict) -> str:
    """Hash semantic parameters and input identities using the v1 review protocol."""
    semantic = semantic_config(config)
    identity = {"schema_version": "1.0", "configuration": semantic, "inputs": inputs}
    return hashlib.sha256(
        json.dumps(
            identity, sort_keys=True, ensure_ascii=False, allow_nan=False
        ).encode()
    ).hexdigest()
