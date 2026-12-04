"""Create pristine model copies and tensor snapshots for locality evaluation."""

import copy
import logging

import torch


logger = logging.getLogger(__name__)


def _snapshot_original_model(model):
    """CPU state-dict snapshot used to restore a pre-edit reference model."""
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _materialize_original_model(model, state_snapshot, device="cpu"):
    """Clone ``model`` architecture and load the pre-edit snapshot."""
    # IKE/SERAC attach a non-parametric runtime to the edited model.  Detach it
    # while cloning so the locality reference remains genuinely pre-edit and
    # deepcopy does not traverse the trainer -> model cycle.
    runtime = getattr(model, "_edit_runtime", None)
    if runtime is not None:
        delattr(model, "_edit_runtime")
    try:
        original = _clone_original_model(model, device)
    finally:
        if runtime is not None:
            model._edit_runtime = runtime
    original.load_state_dict(state_snapshot, strict=True)
    original.eval()
    for p in original.parameters():
        p.requires_grad = False
    return original


def _clone_original_model(model, device: str | torch.device = "cpu"):
    """Clone the pristine pre-edit model onto an explicit evaluation device.

    GRACE and WISE replace a projection with an adapter at edit time.  Cloning
    the model afterwards and loading a plain pre-edit state dict therefore
    produces incompatible keys. The default CPU placement avoids holding a
    second full model on the editing GPU; multi-GPU runs may explicitly place
    the reference on another visible device to avoid prohibitively slow CPU
    locality evaluation.
    """
    reference_device = torch.device(device)
    if reference_device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "edit_reference_device requests CUDA but CUDA is unavailable"
            )
        if reference_device.index is None:
            raise ValueError(
                "edit_reference_device must name an explicit CUDA index, "
                "for example cuda:1"
            )
        if reference_device.index >= torch.cuda.device_count():
            raise ValueError(
                f"edit_reference_device={reference_device} is not visible; "
                f"visible CUDA device count is {torch.cuda.device_count()}"
            )

    # Copy weights directly to the reference device. Deepcopy followed by
    # ``.cpu()`` first duplicates the entire model on the source GPU, which can
    # OOM a 7B edit even when the final CPU reference would fit comfortably.
    memo = {}
    for parameter in model.parameters():
        memo[id(parameter)] = torch.nn.Parameter(
            parameter.detach().to(device=reference_device, copy=True),
            requires_grad=False,
        )
    for buffer in model.buffers():
        if id(buffer) not in memo:
            memo[id(buffer)] = buffer.detach().to(device=reference_device, copy=True)
    original = copy.deepcopy(model, memo)
    if getattr(model, "hf_device_map", None) is not None or any(
        hasattr(module, "_hf_hook") for module in model.modules()
    ):
        from accelerate.hooks import remove_hook_from_module

        remove_hook_from_module(original, recurse=True)
        for module in original.modules():
            if hasattr(module, "hf_device_map"):
                delattr(module, "hf_device_map")
        # Accelerate also wraps movement methods in functions closing over the
        # source model. Deepcopy preserves those closures; restore class methods
        # on the copy before moving it, leaving the live edited model untouched.
        for name in ("to", "cuda", "cpu", "half", "float", "bfloat16"):
            method = original.__dict__.get(name)
            if method is not None and hasattr(method, "__wrapped__"):
                delattr(original, name)
    if reference_device.type == "cpu":
        flash_modules = [
            module
            for module in original.modules()
            if str(
                getattr(getattr(module, "config", None), "_attn_implementation", "")
            ).startswith("flash_attention")
        ]
        if flash_modules:
            # Change only the copy: the edited model can keep its CUDA kernels.
            # Use the model API so composite configs are updated consistently.
            set_attention = getattr(original, "set_attn_implementation", None)
            if callable(set_attention):
                set_attention("eager")
            if any(
                str(module.config._attn_implementation).startswith("flash_attention")
                for module in flash_modules
            ):
                raise ValueError(
                    "CPU locality reference requires a model that supports "
                    "set_attn_implementation('eager'). Use a compatible model "
                    "or set edit_reference_device to an explicit CUDA device. "
                    "/ CPU 局部性参考模型需要支持切换到 eager attention；"
                    "请使用兼容模型，或将 edit_reference_device 设为明确的 CUDA 设备。"
                )
            logger.info("Using eager attention for the CPU locality reference")
    original.to(reference_device)
    original.eval()
    for parameter in original.parameters():
        parameter.requires_grad = False
    return original


def _clone_original_model_on_cpu(model):
    """Backward-compatible CPU reference helper used by unit tests."""
    return _clone_original_model(model, "cpu")
