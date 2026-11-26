"""Extensible registries for prediction models and dataset/simulator adapters."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


class Registry:
    """Simple name-to-factory registry."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._items: dict[str, Callable[..., Any]] = {}

    def register(self, name: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        key = name.strip().lower()

        def decorator(cls_or_fn: Callable[..., Any]) -> Callable[..., Any]:
            if key in self._items:
                raise KeyError(f"{self.kind} {key!r} is already registered.")
            self._items[key] = cls_or_fn
            return cls_or_fn

        return decorator

    def build(self, name: str, **kwargs: Any) -> Any:
        key = name.strip().lower()
        if key not in self._items:
            available = ", ".join(sorted(self._items.keys()))
            raise KeyError(f"Unknown {self.kind} {name!r}. Available: [{available}]")
        return self._items[key](**kwargs)

    def names(self) -> list[str]:
        return sorted(self._items.keys())


MODEL_REGISTRY = Registry("model")
ADAPTER_REGISTRY = Registry("adapter")
