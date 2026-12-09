"""Build and validate equivalent command-line arguments."""

from __future__ import annotations

import json
import re
import shlex
from typing import Any

from know_surgery.core.hydra_args import encode_hydra_override, surgery_argv

from ..schemas import ComposeRequest
from .inventory import CatalogError

OVERRIDE_KEY = re.compile(r"^\+{0,2}[A-Za-z0-9_][A-Za-z0-9_.-]*$")


def display_command(argv: list[str]) -> str:
    """Render a public command while the process uses the active interpreter."""

    return shlex.join(["python", *argv[1:]])


class CommandArguments:
    """Validate HTTP overrides and render equivalent surgery commands."""

    @staticmethod
    def _validate_overrides(overrides: dict[str, Any], *, smoke: bool = False) -> None:
        if len(overrides) > 64:
            raise CatalogError("Too many Hydra overrides.")
        forbidden = ("hydra.", "+hydra.", "++hydra.")
        interpolation = "$" + "{"
        owned_fields = {
            "operation",
            "modality",
            "mode",
            "entrypoint",
            "defaults",
            "hydra",
            "task_name",
            "model",
            "model.model_handler",
            "trainer",
            "trainer.handler",
            "trainer._target_",
            "experiment",
            "eval",
            "data",
            "trainer.args.seed",
            "paths",
            "paths.root_dir",
            "paths.output_dir",
            "output_dir",
            "trainer.args.output_dir",
        }
        for key, value in overrides.items():
            if not OVERRIDE_KEY.fullmatch(key) or key.startswith(forbidden):
                raise CatalogError(f"Unsafe override key: {key!r}")
            normalized = key.lstrip("+")
            if normalized == "data.max_samples" and (
                type(value) is not int or value < 1
            ):
                raise CatalogError(
                    "data.max_samples must be a positive integer. / 样本数必须为正整数。"
                )
            if normalized in owned_fields or normalized.endswith(".output_dir"):
                raise CatalogError(
                    f"Override {key!r} conflicts with a WebUI task field. "
                    "Use the corresponding form field; output paths follow task_name."
                )
            parts = normalized.split(".")
            if (
                normalized == "trainer.args"
                or (
                    parts[0] == "data"
                    and normalized != "data.max_samples"
                    and (len(parts) <= 3 or parts[-1] == "handler")
                )
                or (parts[0] == "eval" and len(parts) == 2)
            ):
                raise CatalogError(
                    f"Override {key!r} replaces a typed configuration group. "
                    "Use individual method parameters or the dataset selection fields."
                )
            if smoke and normalized in {"max_edits", "trainer.args.max_steps"}:
                raise CatalogError(
                    f"Override {key!r} conflicts with the selected run limits. "
                    "Change the run limits before setting a larger value."
                )
            rendered = (
                json.dumps(value, ensure_ascii=False)
                if isinstance(value, (dict, list))
                else str(value)
            )
            if len(rendered) > 4096 or any(
                token in rendered for token in ("\x00", "\n", "\r", interpolation)
            ):
                raise CatalogError(f"Unsafe override value for {key!r}")

    def build_argv(
        self, request: ComposeRequest, *, preview: bool = False
    ) -> list[str]:
        self.validate_request(request)
        argv = surgery_argv(request.operation, request.modality)
        if request.recipe_id:
            argv.append(f"experiment={self.recipe(request.recipe_id)['experiment']}")
        elif request.experiment:
            argv.append(f"experiment={request.experiment}")
        # Explicit typed selections override a recipe's defaults in every entrypoint.
        if request.model is not None:
            argv.append(f"model={request.model}")
        if request.trainer is not None:
            argv.append(f"trainer={request.trainer}")
        if request.evaluation is not None:
            argv.append(f"eval={request.evaluation}")
        for role, dataset in request.datasets.items():
            if request.modality == "multimodal" and request.operation == "inject":
                argv.append(f"data/datasets@data={dataset}")
            else:
                argv.append(f"data/datasets@data.{role}={dataset}")
        task_prefix = (
            "++"
            if request.modality == "multimodal" and request.operation == "unlearning"
            else ""
        )
        argv.append(f"{task_prefix}task_name={request.task_name}")
        if request.modality == "multimodal" and request.operation == "unlearning":
            argv.append(f"++output_dir=saves/unlearning/{request.task_name}")
        argv.append(f"++trainer.args.seed={request.seed}")
        if request.smoke:
            if request.operation == "edit":
                argv.append("max_edits=1")
            else:
                argv.append("++trainer.args.max_steps=1")
        for key, value in request.overrides.items():
            try:
                encoded = encode_hydra_override(value)
            except (TypeError, ValueError) as exc:
                raise CatalogError(f"Invalid override {key!r}: {exc}") from exc
            argv.append(f"{key}={encoded}")
        if preview:
            argv.extend(["--cfg", "job"])
        return argv

    def command_preview(self, request: ComposeRequest) -> str:
        return display_command(self.build_argv(request))
