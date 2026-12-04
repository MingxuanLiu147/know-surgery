"""Inspect the running Python environment and the installed workbench resources."""

import argparse
from importlib import metadata, util
import json
import os
from pathlib import Path
import sys

from know_surgery.resources import resource_root

_EXTRAS = {
    "webui": ("fastapi", "uvicorn", "python-multipart"),
    "reft": ("pyreft",),
    "gpu": ("bitsandbytes", "deepspeed"),
    "lm-eval": ("lm-eval",),
}


def _version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def doctor():
    """Return diagnostics for this interpreter without fetching models or packages."""
    root = resource_root()
    torch_info = {
        "version": _version("torch"),
        "cuda_build": None,
        "cuda_available": False,
    }
    if torch_info["version"]:
        try:
            import torch

            torch_info.update(
                cuda_build=torch.version.cuda, cuda_available=torch.cuda.is_available()
            )
        except (OSError, RuntimeError, ImportError) as error:
            torch_info["error"] = str(error)
    frontend = root / "webui/frontend/dist"
    webui = util.find_spec("webui")
    if (
        not (frontend / "index.html").is_file()
        and webui
        and webui.submodule_search_locations
    ):
        frontend = Path(next(iter(webui.submodule_search_locations))) / "frontend/dist"
    # A checkout has a src/ layout; a wheel installs trainer alongside know_surgery.
    trainer = util.find_spec("trainer")
    trainer_dirs = {root / "src/trainer"}
    if trainer and trainer.submodule_search_locations:
        trainer_dirs.update(map(Path, trainer.submodule_search_locations))
    restricted = ["unke_editor.py", "preservation.py", "research_unke_backend.py"]
    found = sorted(
        {
            name
            for directory in trainer_dirs
            for name in restricted
            if (directory / "edit" / name).exists()
        }
    )
    extras = {
        key: {name: _version(name) for name in distributions}
        for key, distributions in _EXTRAS.items()
    }
    return {
        "python": {
            "version": sys.version.split()[0],
            "executable": sys.executable,
            "supported": sys.version_info >= (3, 11),
        },
        "torch": torch_info,
        "extras": extras,
        "environment": {
            key: os.environ.get(key)
            for key in (
                "HF_HOME",
                "KNOW_SURGERY_MODEL_ROOTS",
                "KNOW_SURGERY_DATA_ROOTS",
            )
        },
        "configs": {
            "path": str(root / "configs"),
            "present": (root / "configs/surgery.yaml").is_file(),
        },
        "frontend": {
            "path": str(frontend),
            "built": (frontend / "index.html").is_file(),
        },
        "public_source": {"clean": not found, "restricted_files": found},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(prog="know-surgery doctor", description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    info = doctor()
    if args.json:
        print(json.dumps(info, indent=2))
    else:
        print(f"Python {info['python']['version']} ({info['python']['executable']})")
        torch = info["torch"]
        print(
            f"PyTorch {torch['version'] or 'missing'} | CUDA build {torch['cuda_build'] or 'none'}"
            f" | CUDA available {torch['cuda_available']}"
        )
        if "error" in torch:
            print(f"PyTorch import: {torch['error']}")
        for key, packages in info["extras"].items():
            versions = ", ".join(
                f"{name} {version or 'missing'}" for name, version in packages.items()
            )
            print(f"{key}: {versions}")
        for key, value in info["environment"].items():
            print(f"{key}: {value or '(unset)'}")
        print(
            f"Hydra configs: {info['configs']['path']} (present: {info['configs']['present']})"
        )
        print(
            f"WebUI frontend: {info['frontend']['path']} (built: {info['frontend']['built']})"
        )
        print(f"Public source clean: {info['public_source']['clean']}")
    return (
        0
        if info["python"]["supported"]
        and info["configs"]["present"]
        and info["public_source"]["clean"]
        else 1
    )
