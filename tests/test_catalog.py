"""Public configuration browsing works in a source checkout and inspects only metadata."""

import json
from pathlib import Path
import subprocess
import sys

from know_surgery.catalog import list_datasets, list_methods, list_models, list_recipes
from know_surgery.resources import resource_root


def test_catalog_covers_the_shipped_components():
    root = resource_root()
    models = list_models()
    datasets = list_datasets()
    methods = list_methods()
    assert {row["id"] for row in models} == {
        p.stem for p in (root / "configs/model").glob("*.yaml")
    }
    assert {row["id"] for row in datasets} == {
        p.stem for p in (root / "configs/data/datasets").glob("*.yaml")
    }
    assert {
        op: len(list_methods(operation=op)) for op in ["edit", "inject", "unlearn"]
    } == {"edit": 18, "inject": 6, "unlearn": 20}
    assert all((root / row["config"]).is_file() for row in models + methods + datasets)
    assert all(
        (root / f"configs/experiment/{row['experiment']}.yaml").is_file()
        for row in list_recipes()
    )


def test_filters_reflect_declared_bindings_and_profiles():
    assert [r["id"] for r in list_models(search="blip", operation="edit")] == [
        "BLIP2-OPT-2.7B"
    ]
    assert not list_models(search="Qwen3-VL", operation="edit")
    assert [
        r["id"] for r in list_datasets(search="canonical", modality="multimodal")
    ] == ["Canonical_MM_inject"]
    assert [r["id"] for r in list_methods(search="MM-VKD", operation="unlearn")] == [
        "MMVKD"
    ]
    assert list_methods(search="rome_official")[0]["id"] == "ROME"


def test_catalog_cli_imports_no_torch():
    root = Path(__file__).resolve().parents[1]
    command = """from know_surgery.cli import main
import sys
assert main(["list", "methods", "--json"]) == 0
assert "torch" not in sys.modules
"""
    out = subprocess.check_output(
        [sys.executable, "-c", command], cwd=root / "src", text=True
    )
    assert len(json.loads(out)) == 44
