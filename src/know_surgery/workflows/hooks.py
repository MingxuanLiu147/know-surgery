"""Resolve legacy CLI hooks per invocation, including dynamically loaded facades."""

from contextvars import ContextVar
from functools import wraps
from pathlib import Path

from ..resources import resource_root

_facade = ContextVar("skill_runtime_facade", default=None)


def checkout_root() -> Path:
    namespace = _facade.get()
    return namespace["ROOT"] if namespace is not None else resource_root()


def resolve_hook(default):
    namespace = _facade.get()
    return default if namespace is None else namespace.get(default.__name__, default)


def bind_facade(function, namespace):
    """Scope overrides to one facade call without changing shared module globals."""

    @wraps(function)
    def dispatch(*args, **kwargs):
        token = _facade.set(namespace)
        try:
            return function(*args, **kwargs)
        finally:
            _facade.reset(token)

    return dispatch
