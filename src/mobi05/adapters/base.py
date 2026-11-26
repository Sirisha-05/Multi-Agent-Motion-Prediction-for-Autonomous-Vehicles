"""Base adapter interface shared by Studio, Argoverse 2, and CARLA adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from mobi05.core.schemas import CanonicalScene, DatasetSource, RawScene


class BaseSceneAdapter(ABC):
    """Abstract adapter producing RawScene and CanonicalScene objects."""

    source: DatasetSource
    is_synthetic: bool

    @abstractmethod
    def load_raw_scenes(self, **kwargs: Any) -> list[RawScene]:
        """Load or generate unnormalized RawScene objects."""

    @abstractmethod
    def load_canonical_scenes(self, **kwargs: Any) -> list[CanonicalScene]:
        """Load or generate focal-frame CanonicalScene objects."""
