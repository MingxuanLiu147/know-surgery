"""Resolve public command selectors against the installed Hydra resources."""

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from uuid import uuid4

import yaml

from know_surgery.resources import config_dir, reference_trainer_for_experiment


def key(value) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).casefold())


def value_arg(name: str, value) -> str:
    return f"{name}={json.dumps(value, ensure_ascii=False)}"


def unique_name(operation: str, *parts: str | None) -> str:
    labels = [key(Path(str(item)).name)[:36] for item in parts if item]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return "_".join([operation, *filter(None, labels), stamp, uuid4().hex[:8]])


def require_config(group: str, name: str) -> Path:
    root = config_dir() / group
    path = (root / (name + ".yaml")).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"Unknown {group} configuration: {name}")
    return path


def experiment_for(operation: str, name: str | None):
    if not name:
        return None, None, []
    recipes = yaml.safe_load((config_dir() / "extensions/recipes.yaml").read_text())[
        "recipes"
    ]
    recipe = next(
        (item for item in recipes if item["id"].casefold() == name.casefold()), None
    )
    if recipe:
        if recipe["operation"] != operation:
            raise ValueError(f"Recipe {name} selects operation={recipe['operation']}.")
        overrides = [
            arg
            for arg in recipe.get("argv", [])
            if "=" in arg
            and not arg.startswith(
                ("-", "task_name=", "operation=", "modality=", "experiment=")
            )
        ]
        return recipe["experiment"], recipe["modality"], overrides
    require_config("experiment", name)
    group = name.split("/", 1)[0]
    expected = {
        "unlearn": "unlearning",
        "inject": "inject",
        "edit": "edit",
        "eval": "eval",
    }.get(group)
    if expected and expected != operation:
        raise ValueError(f"Experiment {name} belongs to {expected}.")
    modality = "multimodal" if "/multimodal/" in name else "text" if expected else None
    return name, modality, []


def _recipe_model(experiment: str | None) -> str | None:
    """Read the inherited model choice without resolving checkpoint environment variables."""
    if not experiment:
        return None
    path = config_dir() / "experiment" / (experiment + ".yaml")
    if not path.is_file():
        return None
    defaults = yaml.safe_load(path.read_text(encoding="utf-8")).get("defaults", [])
    for entry in reversed(defaults):
        if isinstance(entry, dict):
            model = entry.get("override /model", entry.get("/model"))
            if model:
                return model
        elif isinstance(entry, str) and entry.startswith("/experiment/"):
            model = _recipe_model(entry.removeprefix("/experiment/"))
            if model:
                return model
    return None


@dataclass
class ModelChoice:
    group: str | None = None
    source: str | None = None
    modality: str | None = None

    def overrides(
        self, modality: str, *, offline: bool = False, experiment=None
    ) -> list[str]:
        args = [f"model={self.group}"] if self.group else []
        source = self.source
        if (
            source
            and not Path(source).is_absolute()
            and self.group == _recipe_model(experiment)
        ):
            # Selecting the existing architecture keeps e.g. TOFU's trained checkpoint.
            source = None
        if modality == "multimodal":
            if source:
                args.extend(
                    value_arg("model." + field, source)
                    for field in ("model_path", "processor_path")
                )
            if offline:
                args.append("++model.local_files_only=true")
        else:
            for group in ("model_args", "tokenizer_args"):
                if source:
                    args.append(
                        value_arg(
                            "model." + group + ".pretrained_model_name_or_path",
                            source,
                        )
                    )
                if offline:
                    args.append(f"++model.{group}.local_files_only=true")
        return args


def model_choice(name, *, experiment=None) -> ModelChoice:
    if name is None:
        return ModelChoice()
    name = str(name)
    models = {
        path.stem.casefold(): path for path in (config_dir() / "model").glob("*.yaml")
    }
    candidate = Path(name).expanduser()
    local = (
        candidate.is_dir()
        or candidate.is_absolute()
        or "/" in name
        or name.startswith((".", "~"))
    )
    match = models.get(candidate.name.casefold() if local else name.casefold())
    if not local and not match:
        raise ValueError(
            f"Unknown model {name!r}. Use 'know-surgery list models' or a local directory."
        )
    if local and not match:
        # A checkpoint directory may use a model ID suffix rather than the config's short name.
        match = next(
            (
                path
                for short, path in models.items()
                if candidate.name.casefold() == short + "-instruct"
            ),
            None,
        )
    if match:
        cfg = yaml.safe_load(match.read_text(encoding="utf-8"))
        multimodal = "model_path" in cfg
        source = (
            cfg["model_path"]
            if multimodal
            else cfg["model_args"]["pretrained_model_name_or_path"]
        )
        return ModelChoice(
            match.stem,
            str(candidate.resolve()) if local else source,
            "multimodal" if multimodal else "text",
        )
    metadata = {}
    if (candidate / "config.json").is_file():
        metadata = json.loads((candidate / "config.json").read_text(encoding="utf-8"))
    family = str(metadata.get("model_type", ""))
    multimodal = bool(
        "vision_config" in metadata
        or family in {"blip-2", "qwen2_vl", "qwen2_5_vl", "qwen3_vl", "llava"}
    )
    family_group = {
        "gpt2": "gpt2",
        "qwen2_5_vl": "Qwen2.5-VL-3B",
        "qwen2_vl": "Qwen2VL-2B",
        "qwen3_vl": "Qwen3-VL-4B",
        "llava": "LLaVA-1.5-7B",
        "blip-2": "BLIP2-OPT-2.7B",
    }.get(family)
    return ModelChoice(
        family_group,
        str(candidate.resolve()),
        "multimodal" if multimodal else "text" if family else None,
    )


def choose_modality(*hints: str | None) -> str:
    hints = {value for value in hints if value is not None}
    if not hints <= {"text", "multimodal"} or len(hints) > 1:
        raise ValueError(
            "The modality, model, method and experiment selectors disagree."
        )
    return next(iter(hints), "text")


def method_for(name: str, operation: str, modality: str, experiment: str | None) -> str:
    family = {"edit": "edit", "inject": "inject", "unlearning": ""}[operation]
    prefix, _, short = name.rpartition("/")
    if prefix and prefix != family:
        raise ValueError(f"Trainer {name} does not belong to operation={operation}.")
    paths = sorted((config_dir() / "trainer" / family).glob("*.yaml"))
    is_mm = modality == "multimodal"
    paths = [
        p
        for p in paths
        if p.stem.startswith("MM") == is_mm and not p.stem.startswith("base_")
    ]
    normalized = key(short)
    if is_mm and not normalized.startswith("mm"):
        normalized = "mm" + normalized
    match = next((p for p in paths if p.stem == short), None)
    if not match:
        match = next((p for p in paths if key(p.stem) == normalized), None)
    if not match:
        raise ValueError(
            f"No {modality} {operation} trainer named {name!r}. Use 'know-surgery list methods'."
        )
    trainer = match.relative_to(config_dir() / "trainer").with_suffix("").as_posix()
    return reference_trainer_for_experiment(experiment, trainer)
