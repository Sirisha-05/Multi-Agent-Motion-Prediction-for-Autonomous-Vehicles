"""Device resolution (CPU/CUDA), deterministic seeding, and 4 GB VRAM monitoring."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass

import numpy as np
import torch


def resolve_device(preference: str = "auto") -> torch.device:
    """Resolve PyTorch compute device while guarding invalid CUDA requests."""
    pref = preference.lower().strip()
    if pref == "cpu":
        return torch.device("cpu")
    if pref == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested explicitly, but torch.cuda.is_available() is False.")
        return torch.device("cuda")
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raise ValueError(f"Unsupported device preference: {preference!r}")


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy, and PyTorch (CPU + CUDA) for reproducible experiments."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


@dataclass(frozen=True)
class GPUMemoryInfo:
    """Snapshot of CUDA device memory usage in megabytes."""

    available: bool
    device_name: str
    total_mb: float
    allocated_mb: float
    reserved_mb: float
    peak_allocated_mb: float


def get_gpu_memory_info(device: torch.device | None = None) -> GPUMemoryInfo:
    """Return current and peak GPU memory telemetry in MiB."""
    if not torch.cuda.is_available() or (device is not None and device.type != "cuda"):
        return GPUMemoryInfo(
            available=False,
            device_name="CPU",
            total_mb=0.0,
            allocated_mb=0.0,
            reserved_mb=0.0,
            peak_allocated_mb=0.0,
        )
    idx = 0 if device is None or device.index is None else device.index
    props = torch.cuda.get_device_properties(idx)
    mb = 1024.0 * 1024.0
    return GPUMemoryInfo(
        available=True,
        device_name=props.name,
        total_mb=props.total_memory / mb,
        allocated_mb=torch.cuda.memory_allocated(idx) / mb,
        reserved_mb=torch.cuda.memory_reserved(idx) / mb,
        peak_allocated_mb=torch.cuda.max_memory_allocated(idx) / mb,
    )


class VRAMMonitor:
    """Context helper to track peak VRAM against a configurable 4 GB GPU budget."""

    def __init__(self, device: torch.device, budget_mb: float = 3500.0) -> None:
        self.device = device
        self.budget_mb = budget_mb
        self.peak_mb: float = 0.0

    def reset(self) -> None:
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)
        self.peak_mb = 0.0

    def sample(self) -> float:
        info = get_gpu_memory_info(self.device)
        self.peak_mb = max(self.peak_mb, info.peak_allocated_mb)
        return info.peak_allocated_mb

    def within_budget(self) -> bool:
        return self.sample() <= self.budget_mb
