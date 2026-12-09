"""Device fallback must be explicit and shared across multimodal entrypoints."""

import ast
from pathlib import Path

import pytest
import torch

from know_surgery.runtime import resolve_device


def test_missing_cuda_does_not_silently_start_cpu_training(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        resolve_device({})
    assert resolve_device({"require_cuda": False}) == "cpu"
    assert resolve_device({"device": "cpu"}) == "cpu"


def test_available_cuda_preserves_the_selected_device(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_device({"device": "cuda:2"}) == "cuda:2"


def test_all_multimodal_routes_use_the_shared_resolver():
    root = Path(__file__).resolve().parents[1] / "src"
    for entrypoint in ("mm_train.py", "mm_eval.py", "mm_edit.py"):
        tree = ast.parse((root / entrypoint).read_text())
        assert any(
            isinstance(node, ast.ImportFrom)
            and node.module == "know_surgery.runtime"
            and any(alias.name == "resolve_device" for alias in node.names)
            for node in tree.body
        ), entrypoint
