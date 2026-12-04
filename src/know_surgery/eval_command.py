"""Compose standalone evaluation with wheel-packaged configs and native evaluators."""

import argparse
import importlib
from pathlib import Path
import shlex
import sys

from hydra import compose, initialize_config_dir
import yaml

from know_surgery.commands import split_extra
from know_surgery.resources import config_dir
from know_surgery.selectors import (
    choose_modality,
    model_choice,
    require_config,
    unique_name,
    value_arg,
)


def main(argv: list[str]) -> int:
    """Preview or run a text evaluation experiment or multimodal evaluator."""
    from surgery import _record_review, preview_config, review_configuration
    from know_surgery.preflight import require_review

    parser = argparse.ArgumentParser(prog="know-surgery eval", description=__doc__)
    parser.add_argument(
        "-e",
        "--experiment",
        required=True,
        help="Evaluation experiment (eval/inject/wikidyk) or evaluator (mllmu)",
    )
    parser.add_argument("-m", "--model")
    parser.add_argument("-o", "--output")
    parser.add_argument("--modality", choices=("text", "multimodal"))
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--offline", action="store_true")
    flags, extra = split_extra(argv)
    options = parser.parse_args(flags)
    selected_model = model_choice(options.model, experiment=options.experiment)
    config_name = options.experiment.removeprefix("eval/")
    if config_name.startswith("mm_edit"):
        raise ValueError(
            "Multimodal edit metrics run within the edit command. Standalone multimodal evaluators include mllmu, mllmu_paper and clear."
        )
    if (config_dir() / "experiment" / (options.experiment + ".yaml")).is_file():
        if not options.experiment.startswith("eval/"):
            raise ValueError("Use a standalone evaluation experiment under eval/.")
        path = require_config("experiment", options.experiment)
        args = [f"experiment={options.experiment}"]
        hint = "multimodal" if "/multimodal/" in options.experiment else "text"
        recipe = yaml.safe_load(path.read_text(encoding="utf-8"))
    else:
        path = require_config("eval", config_name)
        recipe = yaml.safe_load(path.read_text(encoding="utf-8"))
        hint = (
            "multimodal" if config_name in {"mllmu", "mllmu_paper", "clear"} else "text"
        )
        args = [f"eval={config_name}"]
    modality = choose_modality(hint, options.modality, selected_model.modality)
    entrypoint = "mm_eval" if modality == "multimodal" else "eval"
    name = unique_name("eval", options.experiment)
    args.extend(
        selected_model.overrides(
            modality, offline=options.offline, experiment=options.experiment
        )
    )
    if selected_model.source and "inject_model_path" in recipe:
        args.append(value_arg("inject_model_path", selected_model.source))
    if modality == "multimodal":
        args.extend(
            [
                "++model.model_args.pretrained_model_name_or_path=${model.model_path}",
                "++model.tokenizer_args.pretrained_model_name_or_path=${model.processor_path}",
                "++eval.data_path=${eval.data_dir}",
            ]
        )
        # A multimodal evaluation config selects a benchmark directly.
        output = Path(options.output or Path("saves/mm_eval") / name)
        args.append(value_arg("eval.output_dir", str(output.expanduser().resolve())))
    else:
        args.extend(
            [
                value_arg("task_name", name),
                value_arg("paths.work_dir", str(Path.cwd())),
                value_arg("paths.datasets", str(config_dir() / "data/datasets")),
            ]
        )
        if options.output:
            args.append(
                value_arg(
                    "paths.output_dir", str(Path(options.output).expanduser().resolve())
                )
            )
    args.extend(extra)
    with initialize_config_dir(
        config_dir=str(config_dir()), job_name=entrypoint, version_base=None
    ):
        cfg = compose(config_name=entrypoint, overrides=args)
    if options.preview:
        from omegaconf import OmegaConf

        print(
            "# Equivalent command: "
            + shlex.join(
                [
                    sys.executable,
                    "-m",
                    entrypoint,
                    "--config-path",
                    str(config_dir()),
                    *args,
                    "--cfg",
                    "job",
                ]
            )
        )
        print(OmegaConf.to_yaml(preview_config(cfg)))
    else:
        report = review_configuration(cfg)
        require_review(report, report["review_hash"])
        directory = (
            cfg.eval.output_dir if modality == "multimodal" else cfg.paths.output_dir
        )
        _record_review(directory, report)
        module_main = importlib.import_module(entrypoint).main
        getattr(module_main, "__wrapped__", module_main)(cfg)
    return 0
