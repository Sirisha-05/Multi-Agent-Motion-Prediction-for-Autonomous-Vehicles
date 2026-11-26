"""MOBI-05 Inference latency measurement and parameter counting utilities."""

from __future__ import annotations

import time
from typing import Any

import torch
import torch.nn as nn

from mobi05.core.schemas import SceneBatch


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Return total and trainable parameter counts for *model*."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


def measure_inference_latency(
    model: nn.Module,
    batch: SceneBatch,
    n_warmup: int = 5,
    n_runs: int = 50,
    device: torch.device | str = "cpu",
    use_amp: bool = False,
) -> dict[str, float]:
    """Measure mean ± std forward-pass latency in milliseconds.

    Parameters
    ----------
    model    : Any MOBI-05 predictor (inherits BaseMotionPredictor)
    batch    : SceneBatch (will be moved to *device*)
    n_warmup : Number of discarded warm-up runs
    n_runs   : Number of timed runs
    device   : Target device
    use_amp  : Whether to wrap inference in torch.cuda.amp.autocast

    Returns
    -------
    dict with keys: mean_ms, std_ms, min_ms, max_ms, n_runs, device
    """
    device = torch.device(device)
    model = model.to(device).eval()
    batch = batch.to(device)

    def _forward():
        with torch.no_grad():
            if use_amp and device.type == "cuda":
                with torch.cuda.amp.autocast():
                    model(batch)
            else:
                model(batch)

    # Warm-up
    for _ in range(n_warmup):
        _forward()
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    # Timed runs
    timings: list[float] = []
    for _ in range(n_runs):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        _forward()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t1 = time.perf_counter()
        timings.append((t1 - t0) * 1000.0)  # ms

    import numpy as np
    arr = np.array(timings)
    return {
        "mean_ms": float(arr.mean()),
        "std_ms": float(arr.std()),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
        "n_runs": n_runs,
        "device": str(device),
    }
