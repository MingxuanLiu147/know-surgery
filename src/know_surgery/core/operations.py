"""Public routes and dataset roles shared by the CLI, extensions and workbench."""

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
