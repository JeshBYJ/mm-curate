"""Filter registry + protocol.

A filter is a callable with signature `f(row: dict) -> bool`. True keeps
the row, False drops it. Filters may hold state (e.g. dedup tables); the
pipeline calls them in registration order on a single pass through the
data. This is *not* a general DAG engine — just a chain.
"""
from __future__ import annotations

from typing import Callable, Dict, Protocol


class Filter(Protocol):
    name: str

    def __call__(self, row: dict) -> bool: ...

    @property
    def stats(self) -> dict: ...


_REGISTRY: Dict[str, Callable[..., Filter]] = {}


def register(name: str):
    """Decorator: register a filter class under `name`."""

    def deco(cls):
        if name in _REGISTRY:
            raise ValueError(f"filter already registered: {name}")
        _REGISTRY[name] = cls
        cls.name = name
        return cls

    return deco


def build(name: str, **kwargs) -> Filter:
    if name not in _REGISTRY:
        raise KeyError(f"unknown filter: {name}  (known: {sorted(_REGISTRY)})")
    return _REGISTRY[name](**kwargs)


def available() -> list[str]:
    return sorted(_REGISTRY)
