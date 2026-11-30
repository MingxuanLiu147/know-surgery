"""Inspect a composed text injection recipe without loading its data or model."""

import inspect
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))


def location(obj):
    path = Path(inspect.getfile(obj)).resolve()
    return f"{path.relative_to(ROOT) if path.is_relative_to(ROOT) else path.name}:{inspect.getsourcelines(obj)[1]}"


def describe(obj):
    return {"name": obj.__qualname__, "location": location(obj)}


def handlers(settings, registry):
    entries = [("default", settings)] if settings.get("handler") else settings.items()
    return {name: describe(registry[cfg.handler]) for name, cfg in entries if cfg}


def main(argv):
    if not argv or argv == ["--help"]:
        print(
            "Usage: inspect_trainer.py model=MODEL trainer=inject/METHOD [Hydra overrides]\n"
            "Alternatively select experiment=RECIPE with its model and trainer."
        )
        return 0 if argv else 2

    from surgery import _compose_config

    if not any(arg.startswith("experiment=") for arg in argv) and not all(
        any(arg.startswith(key) for arg in argv) for key in ("model=", "trainer=")
    ):
        raise ValueError("Select an experiment or specify both model and trainer.")
    cfg, _ = _compose_config(["operation=inject", *argv])
    if cfg.operation != "inject" or cfg.modality != "text":
        raise ValueError("This inspector supports text injection.")

    from data import COLLATOR_REGISTRY, DATASET_REGISTRY, get_collators, get_data
    from trainer import _register_trainer, load_trainer, resolve_trainer

    trainer = resolve_trainer(cfg.trainer)
    loss = trainer.compute_loss
    print(
        json.dumps(
            {
                "model": cfg.model.model_args.get("pretrained_model_name_or_path"),
                "trainer": describe(trainer),
                "parents": [
                    describe(cls)
                    for cls in trainer.__mro__[1:]
                    if cls.__module__.startswith("trainer.")
                ],
                "compute_loss": {
                    **describe(loss),
                    "signature": str(inspect.signature(loss)),
                },
                "register": describe(_register_trainer),
                "construct": describe(load_trainer),
                "load_data": describe(get_data),
                "datasets": {
                    role: handlers(
                        settings.get(role, settings)
                        if len(settings) == 1
                        else settings,
                        DATASET_REGISTRY,
                    )
                    for role, settings in cfg.data.items()
                    if role != "anchor" and settings
                },
                "load_collators": describe(get_collators),
                "collators": handlers(cfg.collator, COLLATOR_REGISTRY),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
