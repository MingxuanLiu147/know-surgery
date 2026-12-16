"""Weight memory, merging and activation routing shared by WISE editors."""

import copy
import logging
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

logger = logging.getLogger(__name__)
# ---------------------------------------------------------------------------
# Merge strategies
# ---------------------------------------------------------------------------


def _slerp(
    t: float,
    v0: torch.Tensor,
    v1: torch.Tensor,
    dot_threshold: float = 0.9995,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Spherical linear interpolation between two weight tensors."""
    v0_np = v0.detach().cpu().float().numpy()
    v1_np = v1.detach().cpu().float().numpy()
    v0_copy, v1_copy = np.copy(v0_np), np.copy(v1_np)

    norm0, norm1 = np.linalg.norm(v0_np), np.linalg.norm(v1_np)
    if norm0 > eps:
        v0_np = v0_np / norm0
    if norm1 > eps:
        v1_np = v1_np / norm1

    dot = np.sum(v0_np * v1_np)
    if np.abs(dot) > dot_threshold:
        return torch.from_numpy((1 - t) * v0_copy + t * v1_copy).to(
            device=v0.device,
            dtype=v0.dtype,
        )

    theta_0 = np.arccos(np.clip(dot, -1, 1))
    sin_theta_0 = np.sin(theta_0)
    theta_t = theta_0 * t
    s0 = np.sin(theta_0 - theta_t) / sin_theta_0
    s1 = np.sin(theta_t) / sin_theta_0
    return torch.from_numpy(s0 * v0_copy + s1 * v1_copy).to(
        device=v0.device,
        dtype=v0.dtype,
    )


def _ties_merge(
    weights: List[float],
    base: torch.Tensor,
    tensors: List[torch.Tensor],
    density: float = 0.5,
) -> torch.Tensor:
    """TIES merge: magnitude pruning + sign consensus + weighted sum."""
    deltas = [t - base for t in tensors]

    pruned = []
    for d in deltas:
        flat = d.abs().view(-1)
        threshold = torch.quantile(flat.float(), 1.0 - density)
        pruned.append(d * (d.abs() >= threshold))

    stacked = torch.stack(pruned)
    weight_t = torch.tensor(weights, dtype=stacked.dtype, device=stacked.device)
    while weight_t.dim() < stacked.dim():
        weight_t = weight_t.unsqueeze(-1)

    weighted = stacked * weight_t
    sign_sum = stacked.sign().sum(dim=0)
    majority = (sign_sum >= 0).to(stacked.dtype) * 2 - 1
    mask = (stacked.sign() == majority).to(stacked.dtype)

    mixed = (weighted * mask).sum(dim=0)
    divisor = (weight_t * mask).sum(dim=0)
    divisor[divisor == 0] = 1
    return (base + mixed / divisor).to(base.dtype)


def _linear_merge(t: float, base: torch.Tensor, new: torch.Tensor) -> torch.Tensor:
    return (1.0 - t) * base + t * new


def _activation_distance(
    a: torch.Tensor,
    b: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    *,
    per_sample: bool = False,
) -> torch.Tensor:
    distances = torch.norm(a - b, p=2, dim=-1)
    if distances.ndim > 1:
        if attention_mask is None:
            distances = distances.mean(dim=-1)
        else:
            mask = attention_mask[:, -distances.shape[-1] :].to(distances)
            if mask.shape != distances.shape:
                raise ValueError(
                    "WISE attention mask must match the hidden-state batch"
                )
            distances = (distances * mask).sum(-1) / mask.sum(-1).clamp_min(1)
    return distances if per_sample else distances.mean()


# ---------------------------------------------------------------------------
# WISEAdapter
# ---------------------------------------------------------------------------


class WISEAdapter(nn.Module):
    """Knowledge-sharding adapter that wraps a single linear layer.

    Maintains a trainable ``new_weight`` matrix that is optimised during editing.
    Accumulated edits are periodically merged into the base layer using a
    configurable strategy (slerp / ties / linear).
    """

    def __init__(
        self,
        layer: nn.Module,
        merge_strategy: str = "slerp",
        merge_freq: int = 5,
        save_freq: int = 1,
        mask_ratio: float = 0.5,
        act_ratio: float = 1.0,
        merge_weight: float = 0.5,
        density: float = 0.5,
        transpose: bool = True,
    ):
        super().__init__()
        self.layer = layer
        self.weight = layer.weight
        self.device = layer.weight.device
        self.merge_strategy = merge_strategy
        self.merge_freq = merge_freq
        self.save_freq = save_freq
        self.mask_ratio = mask_ratio
        self.act_ratio = act_ratio
        self.merge_weight_factor = merge_weight
        self.density = density
        self.transpose = transpose

        if merge_strategy not in {"slerp", "ties", "linear"}:
            raise ValueError(f"Unknown WISE merge strategy: {merge_strategy}")
        if not 0.0 < mask_ratio <= 1.0:
            raise ValueError("WISE mask_ratio must be in (0, 1]")
        if merge_freq <= 0 or save_freq <= 0:
            raise ValueError("WISE merge_freq and save_freq must be positive")

        self._original_weight_cpu = self.weight.detach().cpu().clone()
        # WISE routing compares candidates against an immutable base branch.
        # Sharing this object with ``layer`` makes merges silently mutate the
        # supposed base and collapses the activation-distance signal.
        self.original_layer = copy.deepcopy(layer).requires_grad_(False)
        torch.cuda.empty_cache()
        self.new_weight = torch.nn.Parameter(self.weight.detach().clone())
        self.memory_weight: List[torch.Tensor] = []

        if transpose:
            self.key_shape = layer.weight.shape[1]
            self.value_shape = layer.weight.shape[0]
        else:
            self.key_shape = layer.weight.shape[0]
            self.value_shape = layer.weight.shape[1]

        self.editing: bool = False
        self.editing_total_cnt: int = 0
        self.weight_mask: Optional[torch.Tensor] = None
        self._min_act: float = float("inf")

        self.original_layer_output: Optional[torch.Tensor] = None
        self.new_weight_layer_output: Optional[torch.Tensor] = None
        self.attention_mask: Optional[torch.Tensor] = None

    def set_parameter_tunable(self):
        self.new_weight.requires_grad = True

    def generate_activation_mask(self):
        flat_size = self.new_weight.reshape(-1).size()[0]
        mask_np = np.random.choice(
            [1, 0],
            size=flat_size,
            p=[self.mask_ratio, 1 - self.mask_ratio],
        )
        self.weight_mask = torch.from_numpy(mask_np).to(self.device)

    def mask_new_weight_gradient(self):
        if self.new_weight.grad is None or self.weight_mask is None:
            return
        p_size = self.new_weight.grad.size()
        self.new_weight.grad = (
            (self.new_weight.grad.reshape(-1) * self.weight_mask)
            .view(p_size)
            .to(self.new_weight.grad.dtype)
        )

    def _weight_forward(self, x: Tensor, weight: torch.Tensor) -> Tensor:
        """Apply an nn.Linear or GPT-2 Conv1D-shaped weight with its bias."""
        bias = getattr(self.layer, "bias", None)
        if self.transpose:
            return F.linear(x, weight, bias)
        # transformers.pytorch_utils.Conv1D stores [in_features, out_features].
        output = torch.matmul(x, weight)
        return output if bias is None else output + bias

    def _new_weight_forward(self, x: Tensor) -> Tensor:
        return self._weight_forward(x, self.new_weight)

    def save_weight(self):
        self.memory_weight.append(self.new_weight.detach().clone())
        self.new_weight = torch.nn.Parameter(
            self._original_weight_cpu.clone().to(self.device)
        )

    def save_editing_activation(self):
        if self.original_layer_output is None or self.new_weight_layer_output is None:
            return
        # The edit request is always the first batch item; any following rows
        # are locality probes and must not lower the in-scope routing threshold.
        dist = _activation_distance(
            self.original_layer_output[:1],
            self.new_weight_layer_output[:1],
            self.attention_mask[:1] if self.attention_mask is not None else None,
        )
        self._min_act = min(self._min_act, dist.item())

    def merge_weight(self):
        """Merge shards into the latest merged branch, preserving prior rounds."""
        base = self.layer.weight.detach()
        # A merge can occur between saves (e.g. save=3, merge=5). Include the
        # unsaved active shard before resetting it, without adding an empty one.
        original = self._original_weight_cpu.to(self.new_weight)
        if self.memory_weight and not torch.equal(self.new_weight.detach(), original):
            self.memory_weight.append(self.new_weight.detach().clone())
        if not self.memory_weight:
            merged = self._apply_merge(
                self.merge_weight_factor,
                base,
                [self.new_weight.data],
            )
            self.layer.weight = nn.Parameter(merged, requires_grad=False)
            self.weight = self.layer.weight
            self.new_weight = torch.nn.Parameter(
                self._original_weight_cpu.clone().to(self.device)
            )
            return

        weights = [
            self.merge_weight_factor / len(self.memory_weight)
            for _ in self.memory_weight
        ]
        merged = self._apply_merge(
            weights,
            base,
            self.memory_weight,
        )
        self.layer.weight = nn.Parameter(merged.to(self.device), requires_grad=False)
        self.weight = self.layer.weight
        self.new_weight = torch.nn.Parameter(
            self._original_weight_cpu.clone().to(self.device)
        )
        self.memory_weight.clear()

    def _apply_merge(self, weights, base, tensors):
        if not tensors:
            return base.detach().clone()

        if isinstance(weights, (float, int)):
            coefficients = [float(weights) / len(tensors) for _ in tensors]
        else:
            coefficients = [float(weight) for weight in weights]
            if len(coefficients) != len(tensors):
                raise ValueError(
                    "WISE merge weights must align one-to-one with memory shards"
                )

        if self.merge_strategy == "slerp":
            total_weight = sum(coefficients)
            if total_weight == 0:
                return base.detach().clone()
            target = torch.zeros_like(base)
            for coefficient, tensor in zip(coefficients, tensors):
                target.add_(tensor.to(base), alpha=coefficient / total_weight)
            return _slerp(total_weight, base, target)
        elif self.merge_strategy == "ties":
            return _ties_merge(coefficients, base, tensors, density=self.density)
        elif self.merge_strategy == "linear":
            merged = base.detach().clone()
            for coefficient, tensor in zip(coefficients, tensors):
                merged.add_(tensor.to(base) - base, alpha=coefficient)
            return merged
        else:
            raise ValueError(f"Unknown merge strategy: {self.merge_strategy}")

    def forward(self, *args):
        if len(args) != 1 or not isinstance(args[0], torch.Tensor):
            raise TypeError("WISEAdapter expects one hidden-state tensor input")
        if self.editing:
            layer_out = self._new_weight_forward(*args)
            self.new_weight_layer_output = layer_out
            self.original_layer_output = self.original_layer(*args)
        else:
            original_out = self.original_layer(*args)
            merged_out = self.layer(*args)
            new_out = self._new_weight_forward(*args)
            candidates = [merged_out, new_out]
            distances = [
                _activation_distance(
                    original_out, candidate, self.attention_mask, per_sample=True
                )
                for candidate in candidates
            ]

            for mem_w in self.memory_weight:
                mem_out = self._weight_forward(args[0], mem_w)
                candidates.append(mem_out)
                distances.append(
                    _activation_distance(
                        original_out, mem_out, self.attention_mask, per_sample=True
                    )
                )

            threshold = (
                self._min_act * self.act_ratio if self._min_act < float("inf") else 0.0
            )
            best_distance, best_index = torch.stack(distances).max(dim=0)
            layer_out = original_out
            for index, candidate in enumerate(candidates):
                select = (best_index == index) & (best_distance >= threshold)
                select = select.reshape(-1, *([1] * (candidate.ndim - 1)))
                layer_out = torch.where(select, candidate, layer_out)

        return layer_out
