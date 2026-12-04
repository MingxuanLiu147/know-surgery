"""Browse shipped configuration files without importing training libraries."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import yaml

from know_surgery.resources import config_dir

_OPERATIONS = ("edit", "inject", "unlearning")
_MODALITIES = ("text", "multimodal")
_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


def _read(path):
    with path.open(encoding="utf-8") as stream:
        return yaml.load(stream, Loader=_LOADER) or {}


def _recipes(root):
    return _read(root / "extensions/recipes.yaml")["recipes"]


def _filtered(rows, operation, modality, search):
    operation = "unlearning" if operation == "unlearn" else operation
    if operation and operation not in _OPERATIONS:
        raise ValueError(f"Unknown operation: {operation}")
    if modality and modality not in _MODALITIES:
        raise ValueError(f"Unknown modality: {modality}")
    needle = _match_text(search or "")
    return [
        row
        for row in rows
        if (not operation or operation in row["operations"])
        and (not modality or modality == row["modality"])
        and (
            not needle
            or needle in _match_text(row["id"])
            or any(needle in _match_text(s) for s in row.get("profiles", ()))
        )
    ]


def _match_text(value):
    return "".join(c for c in value.casefold() if c.isalnum())


def _experiment_operations(root):
    """Index explicit model selections, including recipes outside the UI catalog."""
    operations = defaultdict(set)
    for experiment in (root / "experiment").rglob("*.yaml"):
        group = experiment.relative_to(root / "experiment").parts[0]
        op = "unlearning" if group == "unlearn" else group
        if op not in _OPERATIONS:
            continue
        for entry in _read(experiment).get("defaults", ()):
            if isinstance(entry, dict):
                model = entry.get("override /model", entry.get("/model"))
                if model:
                    operations[model].add(op)
    for recipe in _recipes(root):
        operations[Path(recipe["model"]).stem].add(recipe["operation"])
    return operations


def list_models(*, operation=None, modality=None, search=None):
    """Return model YAMLs and operations with a declared recipe or model binding."""
    root = config_dir()
    bindings = _experiment_operations(root)
    rows = []
    for route, op in (
        ("mm_inject", "inject"),
        ("mm_edit", "edit"),
        ("mm_train", "unlearning"),
    ):
        for entry in _read(root / f"{route}.yaml").get("defaults", []):
            if isinstance(entry, dict) and "model" in entry:
                bindings[entry["model"]].add(op)
    for path in sorted((root / "model").glob("*.yaml")):
        config = _read(path)
        for method in config.get("configured_methods", []):
            bindings[path.stem].add(
                "edit" if method.startswith("MM_") else "unlearning"
            )
        args = config.get("model_args", {})
        rows.append(
            {
                "id": path.stem,
                "modality": "multimodal" if "processor_path" in config else "text",
                "operations": sorted(bindings[path.stem]),
                "config": f"configs/model/{path.name}",
                "source": config.get(
                    "model_path", args.get("pretrained_model_name_or_path")
                ),
            }
        )
    return _filtered(rows, operation, modality, search)


# These files select an implementation profile of a published method.
_PROFILES = {
    "AnyEditOfficial": "AnyEdit",
    "SERACCompact": "SERAC",
    "WISEAdapted": "WISE",
    "MANU": "MMMANU",
    "MMManu": "MMMANU",
    "VKD": "MMVKD",
}


def list_methods(*, operation=None, modality=None, search=None):
    """Return one row per method and operation, grouping its implementation profiles."""
    root = config_dir()
    rows = []
    for op, group in (
        ("inject", "trainer/inject"),
        ("edit", "trainer/edit"),
        ("unlearning", "trainer"),
    ):
        profiles = defaultdict(list)
        for path in sorted((root / group).glob("*.yaml")):
            name = path.stem
            if name.startswith("base_") or name == "finetune":
                continue
            canonical = _PROFILES.get(name, name)
            if canonical.lower().endswith("_official"):
                canonical = canonical[: -len("_official")]
            profiles[canonical].append(name)
        for method, names in sorted(profiles.items()):
            rows.append(
                {
                    "id": method,
                    "modality": "multimodal" if method.startswith("MM") else "text",
                    "operations": [op],
                    "profiles": names,
                    "config": f"configs/{group}/{method}.yaml",
                }
            )
    return _filtered(rows, operation, modality, search)


def list_datasets(*, operation=None, modality=None, search=None):
    """Return dataset configuration IDs, including distinct split and evaluation presets."""
    root = config_dir()
    handlers = _read(root / "extensions/registry.yaml")["handlers"]["dataset"]
    rows = []
    for path in sorted((root / "data/datasets").glob("*.yaml")):
        config = _read(path)
        names = [
            item["handler"]
            for item in config.values()
            if isinstance(item, dict) and "handler" in item
        ]
        multi = "benchmark" in config or any(name.startswith("MM") for name in names)
        if "benchmark" in config:
            ops = [config.get("mode", "unlearning")]
        elif any(name.startswith("MM") for name in names):
            ops = ["edit"]
        elif path.stem.startswith(("TOFU_", "MUSE_", "WMDP_")):
            ops = ["unlearning"]
        elif path.stem.endswith("_inject"):
            ops = ["inject"]
        else:
            ops = sorted(
                {
                    op
                    for name in names
                    for op in handlers.get(name, {}).get("operations", ())
                }
            )
        rows.append(
            {
                "id": path.stem,
                "modality": "multimodal" if multi else "text",
                "operations": ops,
                "config": f"configs/data/datasets/{path.name}",
                "handlers": names,
            }
        )
    return _filtered(rows, operation, modality, search)


def list_recipes(*, operation=None, modality=None, search=None):
    """Return curated recipes with their experiment, model, method and data bindings."""
    rows = [
        {**recipe, "operations": [recipe["operation"]]}
        for recipe in _recipes(config_dir())
    ]
    return _filtered(rows, operation, modality, search)


def main(argv=None):
    catalog = {
        "models": list_models,
        "methods": list_methods,
        "datasets": list_datasets,
        "recipes": list_recipes,
    }
    parser = argparse.ArgumentParser(prog="know-surgery list", description=__doc__)
    parser.add_argument("kind", nargs="?", choices=catalog)
    parser.add_argument("--operation", choices=(*_OPERATIONS, "unlearn"))
    parser.add_argument("--modality", choices=_MODALITIES)
    parser.add_argument(
        "--search", help="Substring of a configuration ID or method profile"
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    kinds = (args.kind,) if args.kind else catalog
    items = {
        k: catalog[k](
            operation=args.operation, modality=args.modality, search=args.search
        )
        for k in kinds
    }
    if args.json:
        print(
            json.dumps(
                items[args.kind] if args.kind else items, indent=2, ensure_ascii=False
            )
        )
    else:
        for kind, rows in items.items():
            print(f"{kind} ({len(rows)})")
            for row in rows:
                scope = ", ".join(row["operations"]) or "no declared operation"
                print(f"  {row['id']}  {row['modality']}  {scope}")
    return 0
