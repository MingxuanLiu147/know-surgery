"""Locate the single-source Hydra tree in a checkout or installed wheel."""

from pathlib import Path

import yaml


def resource_root() -> Path:
    """Return the directory containing bundled ``configs`` resources.

    A source checkout keeps configs beside src. A wheel stores the same files
    inside know_surgery, without copying user data or experiment outputs.
    """
    package_dir = Path(__file__).resolve().parent
    checkout = package_dir.parents[1]
    if (checkout / "src" / "surgery.py").is_file() and (
        checkout / "configs" / "surgery.yaml"
    ).is_file():
        return checkout
    if (package_dir / "configs" / "surgery.yaml").is_file():
        return package_dir
    raise FileNotFoundError(
        "Know-Surgery Hydra resources are missing; reinstall the package."
    )


def config_dir() -> Path:
    """Return the absolute Hydra config search directory."""
    return resource_root() / "configs"


def frontend_dist() -> Path:
    """Locate the compiled React application in a checkout or installed wheel."""
    from importlib.util import find_spec

    root = resource_root()
    if (root / "src/surgery.py").is_file():
        return root / "webui/frontend/dist"
    webui = find_spec("webui")
    if webui is None or webui.origin is None:
        raise FileNotFoundError("WebUI resources are missing from this installation.")
    return Path(webui.origin).resolve().parent / "frontend/dist"


def webui_workspace() -> Path:
    """Return a writable workbench for jobs, custom Hydra configs and Agent Skills."""
    import os
    from importlib.metadata import distribution
    from shutil import copy2, copytree, ignore_patterns
    from tempfile import TemporaryDirectory

    resources = resource_root()
    for candidate in (resources, Path.cwd()):
        if (candidate / "src/surgery.py").is_file() and (
            candidate / "configs/surgery.yaml"
        ).is_file():
            return candidate

    # Keep installed files read-only. A versioned workspace preserves jobs and
    # custom configs across restarts and isolates templates between releases.
    package = distribution("know-surgery")
    state = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state")
    root = state / "know-surgery" / package.version
    if root.is_dir():
        return root
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as temporary:
        staging = Path(temporary) / "workbench"
        for group in ("configs", "scripts", ".claude", "demos"):
            copytree(resources / group, staging / group)
        # The shared scripts invoke src/surgery.py and import sibling extension
        # packages. Materialize only Python sources owned by this distribution.
        for member in package.files or ():
            if member.suffix != ".py" or member.parts[0] == "webui":
                continue
            if (
                member.parts[0] == "know_surgery"
                and len(member.parts) > 1
                and member.parts[1] in {"configs", "scripts", ".claude", "demos"}
            ):
                continue
            if ".." in member.parts or member.is_absolute():
                continue
            target = staging / "src" / member
            target.parent.mkdir(parents=True, exist_ok=True)
            copy2(package.locate_file(member), target)
        (staging / ".agents").mkdir()
        (staging / ".agents/skills").symlink_to(
            "../.claude/skills", target_is_directory=True
        )
        copytree(
            frontend_dist().parents[1],
            staging / "webui",
            ignore=ignore_patterns("__pycache__", "*.pyc"),
        )
        try:
            staging.rename(root)
        except OSError:
            # Another server process can finish the same atomic initialization.
            if not root.is_dir():
                raise
    return root


def reference_trainer_for_experiment(experiment: str | None, trainer: str) -> str:
    """Keep a recipe's reference profile when a plan names its base algorithm.

    This resolves generated Skill/UI commands only. A different algorithm remains
    an explicit override, and direct CLI overrides retain their usual semantics.
    """
    if not experiment:
        return trainer
    root = config_dir() / "experiment"
    path = (root / f"{experiment}.yaml").resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        return trainer
    recipe = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    for item in recipe.get("defaults", []):
        if isinstance(item, dict):
            selected = item.get("override /trainer", item.get("/trainer"))
            if selected in {
                f"{trainer}_Official",
                f"{trainer}Official",
                f"{trainer}_official",
            }:
                return selected
    return trainer
