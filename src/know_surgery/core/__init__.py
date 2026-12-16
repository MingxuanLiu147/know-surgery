"""Shared task routes, sample parsing and device selection."""

import logging
import re
from typing import Literal, get_args

Operation = Literal["unlearning", "inject", "edit"]
Modality = Literal["text", "multimodal"]

OPERATION_DIR = {"unlearning": "unlearn", "inject": "inject", "edit": "edit"}
PUBLIC_OPERATIONS = get_args(Operation)
MODALITIES = get_args(Modality)
DATASET_ROLES = {
    "unlearning": ("forget", "retain"),
    "inject": ("train",),
    "edit": ("edit",),
}
REQUIRED_ROLES = {
    operation: frozenset(roles) for operation, roles in DATASET_ROLES.items()
}


_SAMPLE_COUNT = re.compile(
    r"(?<![\d,])(\d{1,3}(?:,\d{3})+|\d+)\s*"
    r"(?:(?:independent|sequential|batch(?:ed)?|(?:zsre|counterfact)(?:_edit)?)\s+)*"
    r"(?:(?:edits?|cases?|samples?|records?|facts?)\b|条|个\s*(?:样本|记录|事实))",
    re.IGNORECASE,
)


def requested_sample_count(intent: str) -> int | None:
    """Return a stated number of examples separately from training steps."""
    match = _SAMPLE_COUNT.search(intent)
    return int(match.group(1).replace(",", "")) if match else None


def resolve_device(cfg) -> str:
    """Require the requested CUDA device unless CPU fallback is explicit."""
    import torch

    device = str(cfg.get("device", "cuda"))
    require_cuda = bool(cfg.get("require_cuda", device.startswith("cuda")))
    if device.startswith("cuda") and not torch.cuda.is_available():
        message = (
            "CUDA is unavailable. Check your PyTorch installation and visible GPUs, "
            "or select device=cpu require_cuda=false for CPU execution."
        )
        if require_cuda:
            raise RuntimeError(message)
        logging.getLogger(__name__).warning(message)
        return "cpu"
    return device
