"""Hydra entry point for text knowledge injection, unlearning and editing."""

import copy as copy
import logging
import os
from typing import Any

import hydra
from omegaconf import DictConfig, OmegaConf

from data import get_collators, get_data
from evals import get_evaluators
from evals.runtime import EvaluationRuntime
from know_surgery.run_trace import (
    _edit_output_dir,
    _finish_edit_run_trace,
    _record_evaluation_inputs,
    _record_model_placement,
    _record_training_scope,
    _start_edit_run_trace,
    _require_successful_edit_execution as _require_successful_edit_execution,
    _write_edit_input_manifest,
    _write_injection_input_manifest,
    _write_unlearning_input_manifest,
)
from model import get_model
from model.checkpoint import write_training_artifact
from trainer import load_trainer
from trainer.edit.artifacts import save_edit_artifacts as save_edit_runtime_artifacts  # noqa: F401 -- compatibility import
from trainer.edit.pipeline import (
    build_edit_requests as build_edit_requests,
    execute_edit_requests as execute_edit_requests,
    save_edit_artifacts as save_edit_artifacts,
)
from trainer.edit.evaluation import (
    _prepare_edit_evaluation_requests as _prepare_edit_evaluation_requests,
    _run_inline_edit_evaluation,
    _summarize_edit_eval as _summarize_edit_eval,
    _to_jsonable as _to_jsonable,
)
from trainer.edit.reference_model import (
    _clone_original_model,
    _clone_original_model_on_cpu as _clone_original_model_on_cpu,
    _materialize_original_model as _materialize_original_model,
    _snapshot_original_model as _snapshot_original_model,
)
from trainer.edit.runner import (
    _aggregate_independent_summaries as _aggregate_independent_summaries,
    _edit_history_checkpoints as _edit_history_checkpoints,
    _make_edit_history_callback as _history_callback,
    _reset_independent_editor_state as _reset_independent_editor_state,
    _restore_independent_model as _restore_independent_model,
    _run_independent_edit_benchmark as _independent_benchmark,
    run_edit,
)
from trainer.utils import seed_everything

logger = logging.getLogger(__name__)


def _make_edit_history_callback(
    *,
    checkpoints,
    trainer,
    tokenizer,
    template_args,
    eval_cfgs,
    output_dir,
    original_model,
):
    """Retain the entry point's evaluator hook for sequential history as well."""
    return _history_callback(
        checkpoints=checkpoints,
        trainer=trainer,
        tokenizer=tokenizer,
        template_args=template_args,
        eval_cfgs=eval_cfgs,
        output_dir=output_dir,
        original_model=original_model,
        evaluate=_run_inline_edit_evaluation,
    )


def _run_independent_edit_benchmark(
    *,
    trainer,
    model,
    tokenizer,
    template_args,
    requests,
    eval_cfgs,
    output_dir,
    base_snapshot,
    reference_device="cpu",
) -> dict[str, Any]:
    """Run independent cases with the evaluator selected by this entry point."""
    return _independent_benchmark(
        trainer=trainer,
        model=model,
        tokenizer=tokenizer,
        template_args=template_args,
        requests=requests,
        eval_cfgs=eval_cfgs,
        output_dir=output_dir,
        base_snapshot=base_snapshot,
        reference_device=reference_device,
        evaluate=_run_inline_edit_evaluation,
    )


def _load_data(cfg, mode, tokenizer):
    data_args = {"tokenizer": tokenizer, "template_args": cfg.model.template_args}
    for key in ("max_train_samples", "max_eval_samples"):
        if cfg.get(key) is not None:
            data_args[key] = cfg[key]
    data = get_data(cfg.data, mode=mode, **data_args)
    output_dir = _edit_output_dir(cfg)
    if mode == "edit":
        method_args = OmegaConf.to_container(
            cfg.trainer.get("method_args", {}), resolve=True
        )
        _write_edit_input_manifest(
            output_dir, data.get("edit"), method_args=method_args
        )
    elif mode == "unlearn" and int(os.environ.get("RANK", "0")) == 0:
        _write_unlearning_input_manifest(output_dir, cfg)
    elif mode == "inject" and int(os.environ.get("RANK", "0")) == 0:
        _write_injection_input_manifest(output_dir, cfg)
    _record_training_scope(output_dir, data)
    if cfg.trainer.args.get("do_eval", False):
        _record_evaluation_inputs(output_dir, cfg.get("eval"))
    return data


def _load_trainer(cfg, mode, model, tokenizer, data):
    collator = get_collators(cfg.collator, tokenizer=tokenizer)
    trainer_cfg = cfg.trainer
    assert trainer_cfg is not None, ValueError("Please set trainer")
    eval_cfgs = cfg.get("eval")
    evaluators = None
    if eval_cfgs and mode != "edit":
        evaluators = get_evaluators(
            eval_cfgs=eval_cfgs,
            template_args=cfg.model.template_args,
            model=model,
            tokenizer=tokenizer,
        )
    trainer, args = load_trainer(
        trainer_cfg=trainer_cfg,
        model=model,
        train_dataset=data.get("train"),
        eval_dataset=data.get("eval"),
        tokenizer=tokenizer,
        data_collator=collator,
        evaluators=evaluators,
        template_args=cfg.model.template_args,
    )
    _record_model_placement(_edit_output_dir(cfg), trainer.model)
    return trainer, args


@hydra.main(version_base=None, config_path="../configs", config_name="train.yaml")
def main(cfg: DictConfig):
    """Review the edit configuration, initialize the runtime and execute the selected route."""
    seed_everything(cfg.trainer.args.seed)
    mode = cfg.get("mode", "train")
    if mode == "edit":
        from know_surgery.preflight import (
            inspect_configuration,
            prepare_config,
            require_review,
        )

        prepare_config(cfg)
        require_review(inspect_configuration(cfg), cfg.get("reviewed_config_hash"))
    started_at = _start_edit_run_trace(cfg)
    assert cfg.model is not None, "Invalid model yaml passed in train config."
    model, tokenizer = get_model(cfg.model)
    original_model = None
    if mode == "edit":
        from know_surgery.preflight import validate_model_modules

        validate_model_modules(cfg, model)
        # Adapter editors replace modules during the update. Clone the pristine
        # architecture before constructing their trainer for locality evaluation.
        if (
            str(cfg.get("edit_type", "single")).lower() != "independent"
            and cfg.trainer.args.get("do_eval", False)
            and cfg.get("eval")
        ):
            reference_device = str(cfg.get("edit_reference_device", "cpu"))
            original_model = _clone_original_model(model, reference_device)
            logger.info(
                "Cloned pristine model to %s for locality evaluation.", reference_device
            )

    data = _load_data(cfg, mode, tokenizer)
    trainer, trainer_args = _load_trainer(cfg, mode, model, tokenizer, data)
    if mode == "edit":
        run_edit(
            cfg,
            trainer,
            trainer_args,
            model,
            tokenizer,
            data,
            original_model,
            started_at,
            evaluate=_run_inline_edit_evaluation,
        )
        return

    trainer.evaluation_runtime = EvaluationRuntime(cfg.model)
    try:
        _run_training_and_evaluation(trainer, trainer_args, cfg)
    except Exception:
        _finish_edit_run_trace(_edit_output_dir(cfg), started_at, status="failed")
        raise
    finally:
        trainer.evaluation_runtime.close()
    _finish_edit_run_trace(_edit_output_dir(cfg), started_at, status="success")


def _run_training_and_evaluation(trainer, trainer_args, cfg):
    """Run a training route and save a reloadable inference checkpoint."""
    if trainer_args.do_train:
        # 开始训练循环
        # 训练过程中会：
        #   1. 从 ForgetRetainDataset 采样 batch
        #   2. 调用 trainer.compute_loss() 计算损失
        #   3. 反向传播更新模型参数
        #   4. 定期评估和保存模型
        # TrainingArguments stores this option, but Trainer.train does not
        # consume it unless the caller forwards it explicitly.
        resume = getattr(trainer_args, "resume_from_checkpoint", None)
        if resume is None:
            trainer.train()
        else:
            trainer.train(resume_from_checkpoint=resume)

        # Save Trainer's progress metadata. Optimizer/scheduler recovery
        # additionally requires a full Trainer checkpoint.
        trainer.save_state()

        # 保存最终模型权重
        trainer.save_model(trainer_args.output_dir)
        if trainer.is_world_process_zero():
            write_training_artifact(trainer_args.output_dir, cfg)

    # ==================== 步骤9: 执行评估 ====================
    if trainer_args.do_eval:
        # 在评估集上评估模型性能
        # 返回评估指标（如 loss、ROUGE、准确率等）
        trainer.evaluate(metric_key_prefix="eval")


if __name__ == "__main__":
    main()
