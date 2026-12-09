"""Check that a fresh editing plan uses the Workbench preset and honors explicit choices."""

from pathlib import Path

import pytest

from src.know_surgery.intent import requested_sample_count
from webui.backend.catalog import RepositoryCatalog
from webui.backend.planner import create_plan
from webui.backend.schemas import PlanRequest, RegisterUploadRequest


@pytest.mark.parametrize(
    "language,intent",
    [
        ("en", "Preview 1,301 independent zsRE edits with FT."),
        ("zh", "用 FT 预览 1301 条 zsRE 独立编辑。"),
    ],
)
def test_explicit_zsre_edit_plan(language, intent):
    catalog = RepositoryCatalog(Path(__file__).resolve().parents[1])
    plan = create_plan(
        PlanRequest(intent=intent, operation="edit", language=language), catalog
    )
    recipe = catalog.recipe("builtin-zsre-ft-qwen25-7b")
    assert plan["model_id"] == recipe["model"] == "Qwen2.5-7B-Instruct"
    assert plan["configuration"]["experiment"] == recipe["experiment"]
    assert plan["configuration"]["overrides"]["max_edits"] == 1301
    reason = next(
        item["reason"] for item in plan["reasoning"] if item["field"] == "model"
    )
    assert recipe["model"] in reason
    upload = RegisterUploadRequest(upload_id="dummy-file", dataset_id="local")
    assert upload.model == recipe["model"]


@pytest.mark.parametrize(
    "language,intent",
    [
        ("en", "Preview 4 independent CounterFact edits with AnyEdit."),
        ("zh", "使用 AnyEdit 预览 4 条 CounterFact 独立编辑。"),
    ],
)
def test_counterfact_anyedit_starter_plan(language, intent):
    catalog = RepositoryCatalog(Path(__file__).resolve().parents[1])
    recipe = catalog.recipe("builtin-counterfact-anyedit-qwen25-7b-workbench")
    plan = create_plan(
        PlanRequest(intent=intent, operation="edit", language=language), catalog
    )
    assert plan["model_id"] == recipe["model"] == "Qwen2.5-7B-Instruct"
    assert plan["dataset_id"] == recipe["datasets"]["edit"] == "CounterFact_edit"
    assert plan["methods"] == ["AnyEdit"]
    assert plan["configuration"]["experiment"] == "edit/counterfact/workbench"
    assert plan["configuration"]["trainer"] == "edit/AnyEdit"
    assert plan["configuration"]["overrides"]["max_edits"] == 4


def test_explicit_legacy_gpt2_recipe_preserves_original_scope():
    from surgery import _compose_config
    from webui.backend.schemas import ComposeRequest

    catalog = RepositoryCatalog(Path(__file__).resolve().parents[1])
    recipe = catalog.recipe("builtin-counterfact-ft-gpt2-workbench")
    assert recipe["model"] == "gpt2"
    assert recipe["experiment"] == "edit/counterfact/gpt2_ft_workbench"
    argv = catalog.build_argv(
        ComposeRequest(
            operation="edit",
            recipe_id=recipe["id"],
            task_name="legacy_test",
            smoke=False,
        )
    )
    cfg, _ = _compose_config(argv[2:])
    assert cfg.model.model_args.pretrained_model_name_or_path == "openai-community/gpt2"
    assert cfg.trainer.handler == "FTEditor"
    assert cfg.edit_type == "independent" and cfg.max_edits == 4
    assert cfg.trainer.method_args.num_steps == 25
    plan = create_plan(
        PlanRequest(
            intent="Edit four CounterFact records with GPT-2 and FT.", operation="edit"
        ),
        catalog,
    )
    assert plan["configuration"]["experiment"] == recipe["experiment"]
    assert plan["model_id"] == "gpt2"


def test_explicit_model_and_training_step_count():
    catalog = RepositoryCatalog(Path(__file__).resolve().parents[1])
    plan = create_plan(
        PlanRequest(
            intent="Edit one record with FT.",
            operation="edit",
            model_id="Llama-3.2-1B-Instruct",
        ),
        catalog,
    )
    assert plan["model_id"] == "Llama-3.2-1B-Instruct"
    assert requested_sample_count("Train for 25 steps on Qwen2.5-7B-Instruct.") is None
