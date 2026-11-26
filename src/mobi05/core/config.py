"""Hierarchical YAML configuration loading with clean experiment overrides."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file into a dictionary."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Config file not found: {file_path}")
    with file_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping at root of {file_path}, got {type(data).__name__}")
    return data


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge two dictionaries without mutating inputs."""
    merged = deepcopy(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def load_experiment_config(
    base_config: str | Path = "configs/base.yaml",
    dataset_config: str | Path | None = None,
    model_config: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compose base, dataset, model, and ad-hoc override configs cleanly."""
    cfg = load_yaml(base_config)
    if dataset_config is not None:
        cfg = deep_merge(cfg, load_yaml(dataset_config))
    if model_config is not None:
        cfg = deep_merge(cfg, load_yaml(model_config))
    if overrides:
        cfg = deep_merge(cfg, overrides)
    return cfg
