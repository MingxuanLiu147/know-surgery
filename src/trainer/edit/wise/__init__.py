"""Shared WISE lifecycle for merge and multimodal editors."""

import copy
import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Union

import torch
import torch.nn as nn

from trainer.edit.base import EditRequest, EditTrainer
from trainer.edit.checkpoint_identity import (
    build_base_model_identity,
    validate_base_model_identity,
)
from trainer.edit.utils.nethook import get_module, replace_module

from .adapter import WISEAdapter, _activation_distance

logger = logging.getLogger(__name__)

__all__ = ["WISEAdapter", "WISEEditor", "_activation_distance"]


class WISEEditor(EditTrainer, ABC):
    """Shared adapter lifecycle. Subclasses supply the update rule."""

    variant = "native_sharded_routing_v3"
    adapter_class = WISEAdapter

    def __init__(
        self,
        layers: Optional[List[int]] = None,
        inner_params: Union[str, List[str]] = "auto",
        edit_lr: float = 1e-4,
        n_iter: int = 70,
        merge_strategy: Literal["slerp", "ties", "linear"] = "slerp",
        merge_freq: int = 5,
        save_freq: int = 1,
        mask_ratio: float = 0.5,
        norm_constraint: Optional[float] = None,
        merge_weight: float = 0.5,
        density: float = 0.5,
        act_ratio: float = 1.0,
        gamma: float = 5.0,
        alpha: float = 20.0,
        beta: float = 5.0,
        *args,
        **kwargs,
    ):
        """
        Args:
            layers: 编辑的目标层索引列表（兼容基类接口）
            inner_params: 目标层路径，如 ``"model.layers.9.mlp.down_proj"``
            edit_lr: 新权重优化学习率
            n_iter: 每次编辑的训练迭代次数
            merge_strategy: 权重合并策略 (``"slerp"`` | ``"ties"`` | ``"linear"``)
            merge_freq: 每隔多少次编辑执行一次合并
            save_freq: 每隔多少次编辑保存权重快照
            mask_ratio: 梯度掩码中被激活的比例
            norm_constraint: 权重更新的范数约束（None 表示不约束）
            merge_weight: 合并时新权重的插值系数
            density: TIES 合并的密度参数
            act_ratio: 激活距离阈值缩放因子
            gamma: margin loss 间隔参数
            alpha: out-of-scope 距离上界
            beta: in-scope 距离下界
        """
        super().__init__(layers=layers, *args, **kwargs)

        if isinstance(inner_params, list):
            if len(inner_params) != 1:
                raise ValueError("WISE supports exactly one inner parameter")
            inner_params = inner_params[0]
        self.inner_params = inner_params
        self.edit_lr = edit_lr
        self.n_iter = n_iter
        self.merge_strategy = merge_strategy
        self.merge_freq = merge_freq
        self.save_freq = save_freq
        self.mask_ratio = mask_ratio
        self.norm_constraint = norm_constraint
        self.merge_weight = merge_weight
        self.density = density
        self.act_ratio = act_ratio
        self.gamma = gamma
        self.alpha = alpha
        self.beta = beta
        if n_iter <= 0:
            raise ValueError("WISE n_iter must be positive")

        self.target_layer = self._resolve_target_layer(inner_params)

        self._adapter_installed = False
        self._original_layer = None
        self._requires_grad_state: Dict[str, bool] = {}
        self._edit_history: List[Dict[str, torch.Tensor]] = []
        self._attention_mask_hook = None
        self._base_model_identity = None

    def _resolve_target_layer(self, inner_params: str) -> str:
        """Resolve one editable MLP projection across GPT/Qwen/Llama layouts."""
        if inner_params != "auto":
            normalized = inner_params.replace("[", ".").replace("]", "")
            suffixes = (".weight", ".bias")
            return (
                normalized.rsplit(".", 1)[0]
                if normalized.endswith(suffixes)
                else normalized
            )

        layer_idx = self._resolve_layer_indices(self.layers)[-1]
        if hasattr(self.model, "transformer") and hasattr(self.model.transformer, "h"):
            return f"transformer.h.{layer_idx}.mlp.c_fc"
        if hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            return f"model.layers.{layer_idx}.mlp.down_proj"
        if hasattr(self.model, "gpt_neox"):
            return f"gpt_neox.layers.{layer_idx}.mlp.dense_4h_to_h"
        raise ValueError(
            "Cannot auto-resolve a WISE target for this model architecture; "
            "set trainer.method_args.inner_params explicitly"
        )

    # Adapter lifecycle

    def _ensure_adapter(self):
        if self._adapter_installed:
            return

        model = self.model
        try:
            target = get_module(model, self.target_layer)
        except LookupError:
            raise ValueError(f"Target layer '{self.target_layer}' not found")

        if not isinstance(target, WISEAdapter):
            from transformers.pytorch_utils import Conv1D

            if not hasattr(target, "weight"):
                raise TypeError(
                    f"WISE target '{self.target_layer}' has no weight parameter"
                )
            self._base_model_identity = build_base_model_identity(model)
            transpose = not isinstance(target, Conv1D)
            adapter = self.adapter_class(
                layer=target,
                merge_strategy=self.merge_strategy,
                merge_freq=self.merge_freq,
                save_freq=self.save_freq,
                mask_ratio=self.mask_ratio,
                act_ratio=self.act_ratio,
                merge_weight=self.merge_weight,
                density=self.density,
                transpose=transpose,
            ).to(target.weight.device)

            self._original_layer = copy.deepcopy(target).cpu()
            self._requires_grad_state = {
                name: parameter.requires_grad
                for name, parameter in model.named_parameters()
            }
            for parameter in model.parameters():
                parameter.requires_grad_(False)
            replace_module(model, self.target_layer, adapter)

            def capture_attention_mask(module, args, kwargs):
                del module, args
                adapter.attention_mask = kwargs.get("attention_mask")

            self._attention_mask_hook = model.register_forward_pre_hook(
                capture_attention_mask, with_kwargs=True
            )

        self._adapter_installed = True

    def _get_adapter(self) -> WISEAdapter:
        adapter = get_module(self.model, self.target_layer)
        assert isinstance(adapter, WISEAdapter)
        return adapter

    @staticmethod
    def _clone_optional_tensor(value: Optional[torch.Tensor]):
        return None if value is None else value.detach().clone()

    def _snapshot_transaction_state(
        self,
        adapter: WISEAdapter,
    ) -> Dict[str, Any]:
        """Capture every state component one WISE request can mutate."""
        return {
            "layer_state": {
                name: value.detach().clone()
                for name, value in adapter.layer.state_dict().items()
            },
            "layer_weight_requires_grad": adapter.layer.weight.requires_grad,
            "original_layer_state": {
                name: value.detach().clone()
                for name, value in adapter.original_layer.state_dict().items()
            },
            "original_weight_cpu": adapter._original_weight_cpu.detach().clone(),
            "new_weight": adapter.new_weight.detach().clone(),
            "new_weight_requires_grad": adapter.new_weight.requires_grad,
            "new_weight_grad": self._clone_optional_tensor(adapter.new_weight.grad),
            "memory_weight": [
                weight.detach().clone() for weight in adapter.memory_weight
            ],
            "editing": adapter.editing,
            "editing_total_cnt": adapter.editing_total_cnt,
            "weight_mask": self._clone_optional_tensor(adapter.weight_mask),
            "min_act": adapter._min_act,
            "attention_mask": self._clone_optional_tensor(adapter.attention_mask),
            "positive_rows": getattr(adapter, "positive_rows", 1),
            "original_layer_output": self._clone_optional_tensor(
                adapter.original_layer_output
            ),
            "new_weight_layer_output": self._clone_optional_tensor(
                adapter.new_weight_layer_output
            ),
            "edit_history": [
                {name: value.detach().clone() for name, value in entry.items()}
                for entry in self._edit_history
            ],
        }

    def _restore_transaction_state(
        self,
        adapter: WISEAdapter,
        state: Dict[str, Any],
    ) -> None:
        """Roll back a failed WISE request without disturbing prior edits."""
        adapter.layer.load_state_dict(state["layer_state"])
        adapter.layer.weight.requires_grad_(state["layer_weight_requires_grad"])
        adapter.weight = adapter.layer.weight
        adapter.original_layer.load_state_dict(state["original_layer_state"])
        adapter._original_weight_cpu = state["original_weight_cpu"]
        adapter.new_weight = nn.Parameter(
            state["new_weight"],
            requires_grad=state["new_weight_requires_grad"],
        )
        if state["new_weight_grad"] is not None:
            adapter.new_weight.grad = state["new_weight_grad"]
        adapter.memory_weight = state["memory_weight"]
        adapter.editing = state["editing"]
        adapter.editing_total_cnt = state["editing_total_cnt"]
        adapter.weight_mask = state["weight_mask"]
        adapter._min_act = state["min_act"]
        adapter.attention_mask = state["attention_mask"]
        if hasattr(adapter, "positive_rows"):
            adapter.positive_rows = state["positive_rows"]
        adapter.original_layer_output = state["original_layer_output"]
        adapter.new_weight_layer_output = state["new_weight_layer_output"]
        self._edit_history = state["edit_history"]

    def reset_layer(self):
        """Restore the original layer, removing the WISE adapter."""
        if self._adapter_installed and self._original_layer is not None:
            adapter = self._get_adapter()
            restored = copy.deepcopy(self._original_layer).to(
                adapter.layer.weight.device
            )
            replace_module(self.model, self.target_layer, restored)
            for name, parameter in self.model.named_parameters():
                if name in self._requires_grad_state:
                    parameter.requires_grad_(self._requires_grad_state[name])
            self._adapter_installed = False
            self._edit_history.clear()
            if self._attention_mask_hook is not None:
                self._attention_mask_hook.remove()
                self._attention_mask_hook = None

    def _state_config(self) -> Dict[str, Any]:
        return {
            name: getattr(self, name)
            for name in (
                "target_layer",
                "act_ratio",
                "merge_strategy",
                "merge_freq",
                "save_freq",
                "merge_weight",
                "density",
                "mask_ratio",
                "edit_lr",
                "n_iter",
                "norm_constraint",
                "alpha",
                "beta",
                "gamma",
            )
        }

    def save_adapter(self, path: Union[str, Path]) -> Path:
        """Persist WISE shards, merged weight, routing state, and mask."""
        adapter = self._get_adapter()
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        memory_weight = (
            torch.stack([weight.detach().cpu() for weight in adapter.memory_weight])
            if adapter.memory_weight
            else torch.empty(
                (0, *adapter.new_weight.shape), dtype=adapter.new_weight.dtype
            )
        )
        payload = {
            "format_version": 2,
            "variant": self.variant,
            "config": self._state_config(),
            "base_model_identity": self._base_model_identity,
            "target_layer": self.target_layer,
            "transpose": adapter.transpose,
            "base_weight": adapter.original_layer.weight.detach().cpu(),
            "merged_weight": adapter.layer.weight.detach().cpu(),
            "new_weight": adapter.new_weight.detach().cpu(),
            "memory_weight": memory_weight,
            "weight_mask": (
                adapter.weight_mask.detach().cpu()
                if adapter.weight_mask is not None
                else torch.empty(0)
            ),
            "min_activation_distance": torch.tensor(adapter._min_act),
            "editing_total_count": adapter.editing_total_cnt,
        }
        torch.save(payload, destination)
        return destination

    def load_adapter(self, path: Union[str, Path]) -> None:
        """Load WISE runtime state into an editor created from the base model."""
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:  # pragma: no cover - older supported PyTorch releases
            payload = torch.load(path, map_location="cpu")
        if payload.get("format_version") != 2 or payload.get("variant") != self.variant:
            raise ValueError("Unsupported WISE adapter format")
        if payload.get("config") != self._state_config():
            raise ValueError(
                "WISE adapter routing/training configuration is incompatible"
            )
        if self._adapter_installed:
            if payload.get("base_model_identity") != self._base_model_identity:
                raise ValueError("WISE adapter base-model identity is incompatible")
        else:
            validate_base_model_identity(
                self.model, payload.get("base_model_identity"), checkpoint_label="WISE"
            )
        if payload.get("target_layer") != self.target_layer:
            raise ValueError(
                "WISE target mismatch: "
                f"checkpoint={payload.get('target_layer')!r}, "
                f"editor={self.target_layer!r}"
            )

        self._ensure_adapter()
        adapter = self._get_adapter()
        if bool(payload.get("transpose")) != adapter.transpose:
            raise ValueError("WISE checkpoint projection orientation is incompatible")
        device = adapter.layer.weight.device
        dtype = adapter.layer.weight.dtype
        expected_shape = adapter.layer.weight.shape
        for name in ("base_weight", "merged_weight", "new_weight"):
            if payload[name].shape != expected_shape:
                raise ValueError(
                    f"WISE {name} shape {tuple(payload[name].shape)} does not match "
                    f"target shape {tuple(expected_shape)}"
                )
        memory_weight = payload["memory_weight"]
        if memory_weight.ndim != len(expected_shape) + 1 or tuple(
            memory_weight.shape[1:]
        ) != tuple(expected_shape):
            raise ValueError("WISE memory shard dimensions are incompatible")

        adapter.original_layer.weight.data.copy_(
            payload["base_weight"].to(device=device, dtype=dtype)
        )
        adapter._original_weight_cpu = payload["base_weight"].detach().cpu().clone()
        adapter.layer.weight = nn.Parameter(
            payload["merged_weight"].to(device=device, dtype=dtype),
            requires_grad=False,
        )
        adapter.weight = adapter.layer.weight
        adapter.new_weight = nn.Parameter(
            payload["new_weight"].to(device=device, dtype=dtype),
            requires_grad=True,
        )
        adapter.memory_weight = [
            weight.to(device=device, dtype=dtype) for weight in memory_weight
        ]
        weight_mask = payload["weight_mask"]
        adapter.weight_mask = (
            weight_mask.to(device=device) if weight_mask.numel() else None
        )
        adapter._min_act = float(payload["min_activation_distance"].item())
        adapter.editing_total_cnt = int(payload["editing_total_count"])

    def save_model(self, output_dir=None, _internal_call=False):
        """Save a loadable base checkpoint plus the WISE runtime memory."""
        if not self._adapter_installed:
            return super().save_model(output_dir, _internal_call=_internal_call)

        output_path = Path(output_dir or self.args.output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        self.save_adapter(output_path / "wise_adapter.pt")

        adapter = self._get_adapter()
        base_layer = copy.deepcopy(self._original_layer).to(adapter.layer.weight.device)
        replace_module(self.model, self.target_layer, base_layer)
        try:
            return super().save_model(output_path, _internal_call=_internal_call)
        finally:
            replace_module(self.model, self.target_layer, adapter)

    # Edit interface

    def edit(
        self, requests: Union[EditRequest, List[EditRequest]], **kwargs
    ) -> Dict[str, Any]:
        if isinstance(requests, EditRequest):
            requests = [requests]

        self._ensure_adapter()

        results: Dict[str, Any] = {
            "success": True,
            "variant": self.variant,
            "edited_count": 0,
            "successful_request_indices": [],
            "metrics": {},
        }

        for request_index, request in enumerate(requests):
            adapter = self._get_adapter()
            transaction_state = self._snapshot_transaction_state(adapter)
            try:
                scope_metrics = self._apply_wise_edit(request)
                results["edited_count"] += 1
                results["successful_request_indices"].append(request_index)
                if scope_metrics is not None:
                    results["metrics"].setdefault("scope_training", []).append(
                        scope_metrics
                    )
            except Exception as e:
                self._restore_transaction_state(adapter, transaction_state)
                logger.error(
                    "WISE edit failed for '%s': %s", request.prompt, e, exc_info=True
                )
                results["success"] = False

        return results

    @staticmethod
    def _scope_training_negatives(request: EditRequest) -> List[str]:
        """Validate explicit training negatives while keeping probes held out."""

        def normalize(prompt):
            from know_surgery.edit_data import scope_key

            return scope_key(prompt)

        def probe_prompts(value):
            if isinstance(value, str):
                yield value
            elif isinstance(value, list):
                for item in value:
                    yield from probe_prompts(item)
            elif isinstance(value, dict):
                if "prompt" in value:
                    yield from probe_prompts(value["prompt"])
                else:
                    for group in value.values():
                        yield from probe_prompts(group)

        negatives = request.scope_training_negatives or []
        if not isinstance(negatives, list) or any(
            not isinstance(prompt, str) or not prompt.strip() for prompt in negatives
        ):
            raise ValueError("WISE scope_training_negatives must be non-empty strings")
        held_out = {
            normalize(prompt)
            for group in (
                request.locality_inputs,
                request.rephrase_prompts,
                request.portability_inputs,
            )
            for prompt in probe_prompts(group)
        }
        training = {normalize(prompt) for prompt in negatives}
        if training & held_out:
            raise ValueError(
                "WISE scope training negatives overlap held-out evaluation probes"
            )
        if normalize(request.prompt) in training:
            raise ValueError("WISE scope training negatives overlap the edit prompt")
        return list(dict.fromkeys(negatives))

    @abstractmethod
    def _apply_wise_edit(self, request: EditRequest):
        """Apply one request with the concrete editor's training protocol."""
