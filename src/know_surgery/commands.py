"""Short operation commands composed from the same Hydra resources as the full CLI."""

from __future__ import annotations

import argparse
from pathlib import Path
import re

from know_surgery.selectors import (
    choose_modality,
    experiment_for,
    key,
    method_for,
    model_choice,
    unique_name,
    value_arg,
)


def _local_role(value) -> bool:
    return value is not None and (
        Path(value).suffix.lower() in {".json", ".jsonl", ".parquet"}
        or "/" in str(value)
        or Path(value).expanduser().exists()
    )


def _dataset_overrides(cfg, role, path, *, canonical=False):
    """Bind the actual active adapter, including partially overridden experiment groups."""
    from omegaconf import OmegaConf

    raw = OmegaConf.to_container(cfg.data[role], resolve=False)
    base = f"data.{role}"
    name = f"Canonical_{'inject' if role == 'train' else role}"
    args = []
    if canonical:
        # Experiment YAML can contribute keys after a Hydra group override.
        # Discard its stale adapter only when switching explicitly to local canonical cases.
        for other, node in raw.items():
            if other != name:
                if node.get("args", {}).get("expected_sha256"):
                    raise ValueError(
                        "This experiment requires its fingerprinted benchmark input. Omit --experiment for an inline update."
                    )
                args.append(f"~{base}.{other}")
        if name not in raw:
            raise ValueError(f"The selected dataset conflicts with {name}.")
        raw = {name: raw[name]}
    if len(raw) != 1:
        raise ValueError(
            f"{base} selects multiple datasets. Bind the intended node with a Hydra override."
        )
    name, node = next(iter(raw.items()))
    adapter = node.get("args", {})
    location = f"{base}.{name}.args"
    if role != "edit" and (
        canonical or ("hf_args" in adapter and "data_path" not in adapter)
    ):
        loader = {".txt": "text", ".parquet": "parquet", ".csv": "csv"}.get(
            Path(path).suffix.lower(), "json"
        )
        args.extend(
            [f"++{location}.hf_args.path={loader}", f"++{location}.hf_args.split=train"]
        )
        if "name" in (adapter.get("hf_args") or {}):
            args.append(f"~{location}.hf_args.name")
        field = "hf_args.data_files"
    else:
        field = "data_path"
    args.append(
        value_arg(f"++{location}.{field}", str(Path(path).expanduser().resolve()))
    )
    return args


def _mm_data_args(operation, data, forget, retain):
    result = []
    if data:
        field = "train_path" if operation == "inject" else "data_dir"
        if operation == "unlearning" and Path(data).suffix.lower() == ".parquet":
            result.append("++data.training_source=ft_data")
            field = "training_parquet"
        result.append(
            value_arg(f"++data.{field}", str(Path(data).expanduser().resolve()))
        )
    ratios = set()
    for role, value in (("forget", forget), ("retain", retain)):
        if value is None:
            continue
        if _local_role(value):
            result.append(
                value_arg(
                    f"++data.{role}_path", str(Path(value).expanduser().resolve())
                )
            )
            continue
        match = re.fullmatch(role + r"[_-]?(\d+)", str(value), re.IGNORECASE)
        if not match or not 0 < int(match[1]) < 100:
            raise ValueError(
                f"Use a {role} benchmark split (e.g. {role}5) or local path."
            )
        percentage = int(match[1])
        ratios.add(percentage if role == "forget" else 100 - percentage)
    if len(ratios) > 1:
        raise ValueError(
            "Multimodal forget and retain split percentages must add up to 100."
        )
    if ratios:
        result.append(f"data.forget_split_ratio={ratios.pop()}")
    return result


def update_arguments(
    operation,
    *,
    experiment=None,
    model=None,
    method=None,
    data=None,
    forget=None,
    retain=None,
    modality=None,
    max_edits=None,
    max_samples=None,
    task_name=None,
    output=None,
    edit_type=None,
    offline=False,
    prompt=None,
    target=None,
    subject=None,
    old_target=None,
    rephrase=None,
    locality_prompt=None,
    locality_target=None,
    overrides=(),
) -> list[str]:
    """Return auditable Hydra arguments for a short CLI or Python update."""
    from surgery import _compose_config

    if operation not in {"edit", "inject", "unlearning"}:
        raise ValueError(f"Unknown operation {operation!r}.")
    for switch, value in (("forget", forget), ("retain", retain)):
        if value is not None and operation != "unlearning":
            raise ValueError(f"--{switch} applies to unlearning.")
    if edit_type is not None and (
        operation != "edit"
        or edit_type not in {"single", "batch", "sequential", "independent"}
    ):
        raise ValueError("Choose a supported edit type for operation=edit.")
    if max_edits is not None and max_samples is not None:
        raise ValueError("Specify one sample limit.")
    limit = max_edits if max_edits is not None else max_samples
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("The sample limit must be a positive integer.")
    if isinstance(overrides, str) or any(
        not isinstance(arg, str)
        or arg.startswith("--")
        or ("=" not in arg and not arg.startswith("~"))
        for arg in overrides
    ):
        raise ValueError(
            "Extra arguments must be Hydra overrides (key=value, +key=value, or ~key)."
        )
    if any(
        arg.lstrip("+~").split("=", 1)[0] in {"operation", "modality", "experiment"}
        for arg in overrides
    ):
        raise ValueError(
            "Select operation, modality and experiment through the short command parameters."
        )

    experiment, recipe_modality, recipe_args = experiment_for(operation, experiment)
    selected_model = model_choice(model, experiment=experiment)
    selected = choose_modality(
        modality,
        recipe_modality,
        selected_model.modality,
        "multimodal"
        if method and key(method.split("/")[-1]).startswith("mm")
        else None,
    )
    local_pair = (
        operation == "unlearning"
        and not experiment
        and selected == "text"
        and _local_role(forget if forget is not None else data)
        and _local_role(retain)
    )
    if (
        operation == "unlearning"
        and not experiment
        and selected == "text"
        and not local_pair
    ):
        experiment = "unlearn/tofu/default"
    trainer = method_for(method, operation, selected, experiment) if method else None
    name = task_name or unique_name(operation, model or experiment, method)
    args = [f"operation={operation}", f"modality={selected}"]
    if experiment:
        args.append(f"experiment={experiment}")
    args.extend(
        [
            *recipe_args,
            *selected_model.overrides(selected, offline=offline, experiment=experiment),
        ]
    )
    if local_pair:
        # A user-owned QA pair has no associated TOFU test split or reference logs.
        # The user can enable an appropriate evaluator with the trailing overrides.
        args.extend(
            [
                "++trainer.args.do_eval=false",
                "++trainer.args.eval_on_start=false",
                "++trainer.args.eval_strategy=no",
            ]
        )
    if trainer:
        args.append(f"trainer={trainer}")
    args.append(value_arg("++task_name", name))
    if selected == "multimodal" and operation != "edit":
        out = Path(output or Path("saves") / operation / name)
        args.append(value_arg("output_dir", str(out.expanduser().resolve())))
    else:
        args.append(value_arg("paths.work_dir", str(Path.cwd())))
        if output:
            args.append(
                value_arg("paths.output_dir", str(Path(output).expanduser().resolve()))
            )
    if edit_type:
        args.append(f"edit_type={edit_type}")
    if limit is not None:
        field = (
            "max_edits"
            if operation == "edit"
            else "data.max_samples"
            if selected == "multimodal"
            else "max_train_samples"
        )
        args.append(f"++{field}={limit}")

    fields = dict(
        prompt=prompt,
        target=target,
        subject=subject,
        old_target=old_target,
        rephrase=rephrase,
        locality_prompt=locality_prompt,
        locality_target=locality_target,
    )
    inline = any(value is not None for value in fields.values())
    if inline:
        if operation == "unlearning" or selected != "text" or data is not None:
            raise ValueError(
                "Inline input takes one text edit or injection. Supply a dataset for other inputs."
            )
        from know_surgery.inline import stage_case

        data = stage_case(operation, fields)
    if selected == "multimodal":
        # The shared offline inspector reads text-tower and tokenizer source fields.
        # Bind those to the exact model and processor that the multimodal runtime loads.
        args.extend(
            [
                "++model.model_args.pretrained_model_name_or_path=${model.model_path}",
                "++model.tokenizer_args.pretrained_model_name_or_path=${model.processor_path}",
            ]
        )
        if operation == "unlearning":
            # The native loaders consume this benchmark tree, including split membership.
            # Make that same data visible to the offline file identity checker.
            args.append("++data.data_path=${data.data_dir}")
        if operation != "edit":
            return (
                args + _mm_data_args(operation, data, forget, retain) + list(overrides)
            )

    role = {"edit": "edit", "inject": "train", "unlearning": "forget"}[operation]
    if operation == "unlearning" and data is not None and forget is not None:
        raise ValueError("Use either --data or --forget for the forget input.")
    if operation == "unlearning":
        forget = forget if forget is not None else data
    bindings = (
        {role: data}
        if operation != "unlearning"
        else {"forget": forget, "retain": retain}
    )
    canonical = {role} if inline else set()
    local_roles = [role for role, value in bindings.items() if _local_role(value)]
    if operation == "unlearning" and local_roles:
        original, _ = _compose_config(args + list(overrides))
        for role in local_roles:
            adapters = list(original.data[role].values())
            if len(adapters) == 1 and adapters[0].get("handler") == "QADataset":
                canonical.add(role)
    for role in sorted(canonical):
        adapter = "inject" if role == "train" else role
        args.append(f"data/datasets@data.{role}=Canonical_{adapter}")
    if any(value is not None for value in bindings.values()):
        cfg, _ = _compose_config(args + list(overrides))
        for role, value in bindings.items():
            if value is None:
                continue
            if operation == "unlearning" and not _local_role(value):
                nodes = list(cfg.data[role])
                if len(nodes) != 1:
                    raise ValueError(
                        f"Ambiguous {role} split. Select one dataset using Hydra overrides."
                    )
                name = nodes[0]
                hf = cfg.data[role][name].args.get("hf_args") or {}
                if str(hf.get("path", "")).casefold().endswith("/tofu"):
                    args.append(value_arg(f"++{role}_split", str(value)))
                    field = "name"
                else:
                    field = "split"
                args.append(
                    value_arg(f"++data.{role}.{name}.args.hf_args.{field}", str(value))
                )
            else:
                args.extend(
                    _dataset_overrides(cfg, role, value, canonical=role in canonical)
                )
    return args + list(overrides)


def operation_main(operation: str, argv: list[str]) -> int:
    from surgery import main as run

    cli_name = "unlearn" if operation == "unlearning" else operation
    parser = argparse.ArgumentParser(
        prog=f"know-surgery {cli_name}",
        description="Preview, review, or run a knowledge update. Pass extra Hydra overrides after --.",
    )
    parser.add_argument(
        "-e", "--experiment", help="Hydra experiment path or registered recipe ID"
    )
    parser.add_argument(
        "-m", "--model", help="Registered model or local checkpoint directory"
    )
    parser.add_argument("-M", "--method", help="Trainer name, e.g. FT, LoRA or NPO")
    parser.add_argument(
        "-d",
        "--data",
        help="Local training/editing input (benchmark root for MM unlearning)",
    )
    parser.add_argument("--modality", choices=("text", "multimodal"))
    parser.add_argument(
        "-n", "--max-edits", "--max-samples", dest="max_samples", type=int
    )
    parser.add_argument("-t", "--task-name")
    parser.add_argument("-o", "--output", help="Run output directory")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Load the checkpoint and tokenizer/processor from local files",
    )
    if operation == "unlearning":
        parser.add_argument("--forget", help="Forget split name or local file")
        parser.add_argument("--retain", help="Retain split name or local file")
    else:
        for flag in (
            "prompt",
            "target",
            "subject",
            "old-target",
            "rephrase",
            "locality-prompt",
            "locality-target",
        ):
            parser.add_argument("--" + flag)
    if operation == "edit":
        parser.add_argument(
            "--edit-type", choices=("single", "batch", "sequential", "independent")
        )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--preview",
        action="store_true",
        help="Print the configuration and full Hydra command",
    )
    mode.add_argument(
        "--preflight",
        action="store_true",
        help="Inspect inputs and print the review hash",
    )
    mode.add_argument(
        "--reviewed-config", metavar="HASH", help="Run with a matching reviewed hash"
    )
    mode.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="Run only after the complete preflight succeeds",
    )
    flags, extra = split_extra(argv)
    values = vars(parser.parse_args(flags))
    preview, preflight = values.pop("preview"), values.pop("preflight")
    reviewed, yes = values.pop("reviewed_config"), values.pop("yes")
    args = update_arguments(operation, **values, overrides=extra)
    if preview:
        args.append("--preview")
    if preflight:
        args.append("--preflight")
    if reviewed:
        args.extend(["--reviewed-config", reviewed])
    if yes:
        args.append("--yes")
    run(args, command_prefix=["know-surgery"])
    return 0


def split_extra(argv):
    if "--" not in argv:
        return argv, []
    separator = argv.index("--")
    return argv[:separator], argv[separator + 1 :]
