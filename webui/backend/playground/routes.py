"""Expose playground discovery and the isolated worker through FastAPI."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter

from ..catalog import RepositoryCatalog
from .discovery import CheckpointCatalog
from .manager import PlaygroundManager


def create_playground(root: Path, catalog: RepositoryCatalog):
    manager = PlaygroundManager(CheckpointCatalog(root, catalog))
    router = APIRouter(prefix="/api/v1/playground", tags=["model compare"])
    router.add_api_route("/checkpoints", manager.discovery.snapshot, methods=["GET"])
    router.add_api_route("/status", manager.status, methods=["GET"])
    router.add_api_route("/load", manager.load, methods=["POST"])
    router.add_api_route("/unload", manager.unload, methods=["POST"])
    router.add_api_route("/generate", manager.generate, methods=["POST"])
    router.add_api_route("/stop", manager.stop, methods=["POST"])
    return router, manager
