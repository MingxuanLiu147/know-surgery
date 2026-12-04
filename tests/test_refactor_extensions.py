"""Public extension imports and invalid command diagnostics remain stable."""

import importlib
from pathlib import Path
import subprocess
import sys

import pytest

from extension_registry import ExtensionSchemaError, _validate_smoke_argv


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


def test_repository_and_installed_import_paths_agree(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root))
    installed = importlib.import_module("extension_registry")
    checkout = importlib.import_module("src.extension_registry")
    assert installed.__all__ == checkout.__all__
    for module in (installed, checkout):
        missing = module.validate_bundle(root / "missing-fixture", project_root=root)
        assert missing.to_dict() == {
            "id": None,
            "status": "disabled",
            "reasons": [f"bundle does not exist: {root / 'missing-fixture'}"],
            "manifest": None,
            "source": "bundle",
            "experiment": None,
            "evidence_path": None,
            "command": [],
            "valid": False,
            "default_runnable": False,
        }
    subprocess.run(
        [sys.executable, str(root / "scripts/validate_extension.py"), "--help"],
        cwd=root,
        check=True,
    )
