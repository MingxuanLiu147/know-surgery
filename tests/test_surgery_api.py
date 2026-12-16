"""The Python interface must preserve route semantics and real result provenance."""

import json
import subprocess
import sys

import pytest
from hydra import initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

from know_surgery import run_surgery
from know_surgery import api
from know_surgery.resources import config_dir


@pytest.mark.parametrize(
    "operation,model,dataset,method,handler",
    [
        ("inject", "Qwen2.5-3B", "RuleTaker", "LoRA", "LoRATrainer"),
        ("edit", "Qwen2.5-7B", "UnKE", "AnyEdit", "AnyEditEditor"),
        ("unlearning", "Llama-3.2-1B", "TOFU:forget10", "NPO", "NPO"),
    ],
)
def test_example_presets_preview_without_execution(
    tmp_path, monkeypatch, operation, model, dataset, method, handler
):
    def forbidden(*args, **kwargs):
        pytest.fail("Preview must not start a subprocess.")

    monkeypatch.setattr(api.subprocess, "run", forbidden)
    before = set(sys.modules)
    target = tmp_path / operation
    result = run_surgery(
        dict(
            operation=operation,
            model=model,
            dataset=dataset,
            method=method,
            output_dir=target,
        ),
        preview=True,
    )
    cfg = result["resolved_config"]
    assert result["status"] == "preview" and result["metrics"] == {}
    assert not target.exists()
    assert not ({"train", "trainer", "model", "torch"} & (set(sys.modules) - before))
    assert cfg["trainer"]["handler"] == handler
    assert cfg["trainer"]["args"]["do_eval"] is True
    if operation == "unlearning":
        assert cfg["forget_split"] == "forget10"
        assert cfg["retain_split"] == "retain90"
        assert "tofu_" in cfg["model"]["model_args"]["pretrained_model_name_or_path"]
    if operation == "inject":
        assert (
            "test.json"
            in cfg["eval"]["inject_metrics"]["task_accuracy"]["eval_data_path"]
        )
    if operation == "edit":
        assert cfg["trainer"]["method_args"]["strategy"] == "memit_are"


def test_preserves_callers_hydra_context():
    with initialize_config_dir(config_dir=str(config_dir()), version_base=None):
        with pytest.raises(RuntimeError, match="Hydra"):
            run_surgery(
                {"operation": "edit", "experiment": "edit/unke/anyedit"}, preview=True
            )
        assert GlobalHydra.instance().is_initialized()


def test_explicit_recipe_and_overrides_support_other_models(tmp_path, monkeypatch):
    # This checks recipe selection, independently of a developer's model cache.
    from know_surgery import preflight

    monkeypatch.setattr(preflight, "_local_model", lambda *args: None)
    result = run_surgery(
        {
            "operation": "edit",
            "experiment": "edit/counterfact/gpt2_ft_workbench",
            "overrides": ["max_edits=2", "trainer.method_args.num_steps=1"],
            "output_dir": tmp_path / "custom",
        },
        preview=True,
    )
    cfg = result["resolved_config"]
    assert (
        cfg["model"]["model_args"]["pretrained_model_name_or_path"]
        == "openai-community/gpt2"
    )
    assert cfg["max_edits"] == 2
    assert cfg["trainer"]["method_args"]["num_steps"] == 1


def test_unicode_working_and_output_paths_are_preserved(
    tmp_path, monkeypatch, counterfact_file
):
    working_dir = tmp_path / "论文 工作区"
    working_dir.mkdir()
    monkeypatch.chdir(working_dir)
    output_dir = working_dir / "结果"
    result = run_surgery(_edit_config(output_dir, counterfact_file), preview=True)
    assert result["output_dir"] == str(output_dir)
    assert result["resolved_config"]["paths"]["work_dir"] == str(working_dir)
    assert not output_dir.exists()


def test_multimodal_directs_to_existing_cli():
    with pytest.raises(ValueError, match="CLI for multimodal"):
        run_surgery({"operation": "unlearning", "modality": "multimodal"}, preview=True)


def test_train_only_disables_all_evaluation_triggers():
    result = run_surgery(
        {
            "operation": "unlearning",
            "model": "Llama-3.2-1B",
            "dataset": "TOFU",
            "method": "NPO",
        },
        evaluate=False,
        preview=True,
    )
    args = result["resolved_config"]["trainer"]["args"]
    assert args["do_eval"] is False
    assert args["eval_on_start"] is False
    assert args["eval_strategy"] == "no"
    with pytest.raises(ValueError, match="Independent"):
        run_surgery(
            {"operation": "edit", "experiment": "edit/counterfact/workbench"},
            evaluate=False,
            preview=True,
        )


@pytest.mark.parametrize(
    "config",
    [
        {"operation": "delete"},
        {"operation": "edit", "model": "gpt2", "dataset": "UnKE", "method": "NPO"},
        {"operation": "edit", "experiment": "edit/unke/anyedit", "method": "FT"},
        {
            "operation": "edit",
            "experiment": "edit/unke/anyedit",
            "overrides": ["operation=inject"],
        },
    ],
)
def test_invalid_or_ambiguous_selections_fail_before_execution(config):
    with pytest.raises(ValueError):
        run_surgery(config, preview=True)


def test_missing_injection_eval_input_fails_before_training(tmp_path, monkeypatch):
    monkeypatch.setattr(
        api.subprocess, "run", lambda *a, **k: pytest.fail("Training started")
    )
    with pytest.raises(FileNotFoundError, match="Evaluation input"):
        run_surgery(
            {
                "operation": "inject",
                "model": "Qwen2.5-3B",
                "dataset": "RuleTaker",
                "method": "LoRA",
                "output_dir": tmp_path / "run",
                "overrides": [
                    f"eval.inject_metrics.task_accuracy.eval_data_path={tmp_path}/missing.json"
                ],
            }
        )
    assert not (tmp_path / "run").exists()


def test_inline_injection_eval_inputs_use_native_evaluator_contract(
    tmp_path, monkeypatch
):
    target = tmp_path / "inline"
    train_file = tmp_path / "rules.json"
    train_file.write_text(
        json.dumps(
            [
                {
                    "instruction": "All blue shapes are round. This shape is blue. Is it round?",
                    "input": "",
                    "output": "Yes",
                }
            ]
        ),
        encoding="utf-8",
    )

    def execute(*args, **kwargs):
        location = target / "checkpoint-0/evals"
        location.mkdir(parents=True)
        (location / "inject_accuracy_SUMMARY.json").write_text('{"task_accuracy": 0.5}')

    monkeypatch.setattr(api.subprocess, "run", execute)
    result = _execute_reviewed(
        {
            "operation": "inject",
            "model": "Qwen2.5-3B",
            "dataset": "RuleTaker",
            "method": "LoRA",
            "output_dir": target,
            "overrides": [
                "data.train.RuleTaker_train.args.data_path="
                + json.dumps(str(train_file)),
                "eval.inject_metrics.task_accuracy.eval_data_path=null",
                "eval.inject_metrics.knowledge_retention.benchmark_data_path=null",
                "++eval.inject_metrics.task_accuracy.eval_data=[{prompt:Q,answer:A}]",
                "++eval.inject_metrics.knowledge_retention.benchmark_data=[{prompt:Q,answer:A}]",
            ],
        }
    )
    assert result["status"] == "completed"


def _edit_config(target, counterfact_file):
    model = target.parent / "local_test_model"
    model.mkdir(exist_ok=True, parents=True)
    metadata = model / "config.json"
    if not metadata.exists():
        metadata.write_text('{"model_type":"gpt2","n_layer":12}')
    return {
        "operation": "edit",
        "experiment": "edit/counterfact/gpt2_ft_workbench",
        "output_dir": target,
        "overrides": [
            "edit_type=single",
            f"model.model_args.pretrained_model_name_or_path='{model}'",
            "++data.edit.CounterFact_edit.args.data_path="
            + json.dumps(str(counterfact_file)),
        ],
    }


def _execute_reviewed(config, **kwargs):
    """Simulate an explicit user confirmation in execution-focused tests."""
    preview = run_surgery(config, preview=True, **kwargs)
    assert preview["preflight"]["valid"], preview["preflight"]["errors"]
    return run_surgery(
        config, reviewed_config=preview["preflight"]["review_hash"], **kwargs
    )


def test_execution_collects_native_final_metrics_and_preserves_null(
    tmp_path, monkeypatch, counterfact_file
):
    target = tmp_path / "run"

    def execute(command, *, check):
        assert command[1:3] == ["-m", "know_surgery"] and check
        (target / "trainer_state.json").write_text('{"global_step": 2}')
        for step, value in [(1, 0.1), (2, 0.8)]:
            location = target / f"checkpoint-{step}/evals"
            location.mkdir(parents=True)
            (location / "tofu_SUMMARY.json").write_text(
                json.dumps({"MU": value, "FQ": None})
            )
        (target / "edit_inline_SUMMARY.json").write_text('{"reliability": 0.75}')
        (target / "edit_results.json").write_text(
            '{"metrics": {"fake_diagnostic": 99}}'
        )

    monkeypatch.setattr(api.subprocess, "run", execute)
    result = _execute_reviewed(_edit_config(target, counterfact_file))
    assert result["status"] == "completed"
    assert set(result["metrics"]) == {"edit_inline", "checkpoint-2/evals/tofu"}
    assert result["metrics"]["checkpoint-2/evals/tofu"] == {"MU": 0.8, "FQ": None}
    assert json.loads((target / "python_api.json").read_text())["status"] == "completed"
    with pytest.raises(ValueError, match="not empty"):
        _execute_reviewed(_edit_config(target, counterfact_file))


def test_eval_without_training_collects_checkpoint_zero(
    tmp_path, monkeypatch, counterfact_file
):
    target = tmp_path / "run"

    def execute(*args, **kwargs):
        location = target / "checkpoint-0/evals"
        location.mkdir(parents=True)
        (location / "inject_accuracy_SUMMARY.json").write_text('{"task_accuracy": 0.5}')

    monkeypatch.setattr(api.subprocess, "run", execute)
    result = _execute_reviewed(_edit_config(target, counterfact_file))
    assert (
        result["metrics"]["checkpoint-0/evals/inject_accuracy"]["task_accuracy"] == 0.5
    )


def test_backend_failure_propagates_and_is_recorded(
    tmp_path, monkeypatch, counterfact_file
):
    def execute(command, **kwargs):
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(api.subprocess, "run", execute)
    target = tmp_path / "failed"
    with pytest.raises(subprocess.CalledProcessError):
        _execute_reviewed(_edit_config(target, counterfact_file))
    assert json.loads((target / "python_api.json").read_text())["status"] == "failed"


def test_no_eval_never_reads_summaries(tmp_path, monkeypatch, counterfact_file):
    monkeypatch.setattr(api.subprocess, "run", lambda *a, **k: None)
    monkeypatch.setattr(api, "_collect_metrics", lambda *a: pytest.fail("Read metrics"))
    result = _execute_reviewed(
        _edit_config(tmp_path / "no_eval", counterfact_file), evaluate=False
    )
    assert result["metrics"] == {} and result["summary_files"] == []


def test_exit_zero_without_evaluation_is_not_success(
    tmp_path, monkeypatch, counterfact_file
):
    monkeypatch.setattr(api.subprocess, "run", lambda *a, **k: None)
    with pytest.raises(RuntimeError, match="no summary"):
        _execute_reviewed(_edit_config(tmp_path / "missing_results", counterfact_file))
