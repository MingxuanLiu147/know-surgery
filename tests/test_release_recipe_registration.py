"""Public recipes compose independently of optional runtime assets."""

from pathlib import Path

import pytest

from extension_registry import (
    ExtensionSchemaError,
    discover_extensions,
)
from know_surgery.extensions.validator import _validate_smoke_argv


def test_public_catalog_exposes_wikidyk_methods():
    rows = discover_extensions(project_root=Path(__file__).resolve().parents[1])
    assert not [row for row in rows if row.status == "disabled"]
    recipes = {row.experiment for row in rows if "wikidyk" in row.id}
    assert recipes == {
        f"inject/wikidyk/{method}"
        for method in ("ft", "lora", "dora", "adalora", "loreft")
    }


def test_uploaded_extension_still_requires_a_bounded_run():
    command = [
        "python",
        "src/surgery.py",
        "--config-name=surgery.yaml",
        "operation=inject",
        "experiment=inject/wikidyk/lora",
    ]
    with pytest.raises(ExtensionSchemaError, match="max_steps=1"):
        _validate_smoke_argv(command, "inject")
    assert (
        _validate_smoke_argv([*command, "trainer.args.max_steps=1"], "inject")
        == "inject/wikidyk/lora"
    )
    with pytest.raises(ExtensionSchemaError, match="unsupported command option"):
        _validate_smoke_argv([*command, "--run"], "inject", bounded=False)
