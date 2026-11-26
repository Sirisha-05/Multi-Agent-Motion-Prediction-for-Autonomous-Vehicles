"""MOBI-05 Research Evaluation Engine — Trajectory forecasting metrics.

All metrics are properly masked: padded agents and timesteps are excluded
from every computation.  Results are always plain Python floats / dicts so
they can be serialised to JSON without further conversion.

Conventions
-----------
pred_traj : np.ndarray  [A, K, T, 2]  or  [B, A, K, T, 2]
target     : np.ndarray  [A, T, 2]    or  [B, A, T, 2]
mask       : np.ndarray  [A, T] bool  or  [B, A, T] bool
              True  = this agent/timestep has valid ground-truth
mode_probs : np.ndarray  [A, K]       or  [B, A, K]   (summing to 1)

Returned scalars are always averaged over all *valid* agent-timestep pairs.
"""

from __future__ import annotations

from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _l2(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Euclidean distance.  Works on arbitrary leading dims, last dim = 2."""
    return np.linalg.norm(pred - target, axis=-1)


def _assert_matching(pred_shape, target_shape, mask_shape) -> None:
    if target_shape != mask_shape:
        raise ValueError(
            f"target shape {target_shape} != mask shape {mask_shape}"
        )
    if pred_shape[:-3] != target_shape[:-2]:  # leading batch dims
        raise ValueError(
            f"pred leading dims {pred_shape[:-3]} != target {target_shape[:-2]}"
        )


# ---------------------------------------------------------------------------
# Single-mode (baseline CV / LSTM) metrics
# ---------------------------------------------------------------------------

def ade(pred: np.ndarray, target: np.ndarray, mask: np.ndarray) -> float:
    """Average Displacement Error over all valid future timesteps.

    pred   : [A, T, 2]
    target : [A, T, 2]
    mask   : [A, T] bool
    """
    err = _l2(pred, target)          # [A, T]
    valid_err = err[mask]
    if valid_err.size == 0:
        return float("nan")
    return float(valid_err.mean())


def fde(pred: np.ndarray, target: np.ndarray, mask: np.ndarray) -> float:
    """Final Displacement Error — L2 at the last valid future timestep.

    pred   : [A, T, 2]
    target : [A, T, 2]
    mask   : [A, T] bool
    """
    a, t, _ = target.shape
    errors: list[float] = []
    for ai in range(a):
        valid_t = np.flatnonzero(mask[ai])
        if valid_t.size == 0:
            continue
        last_t = int(valid_t[-1])
        errors.append(float(_l2(pred[ai, last_t], target[ai, last_t])))
    if not errors:
        return float("nan")
    return float(np.mean(errors))


# ---------------------------------------------------------------------------
# Multi-modal (K-mode) metrics
# ---------------------------------------------------------------------------

def min_ade_k(
    pred_k: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
) -> float:
    """minADE@K — best-of-K ADE per agent, averaged across valid agents.

    pred_k : [A, K, T, 2]
    target : [A, T, 2]
    mask   : [A, T] bool
    """
    a, k, t, _ = pred_k.shape
    per_agent: list[float] = []
    for ai in range(a):
        valid_t = np.flatnonzero(mask[ai])
        if valid_t.size == 0:
            continue
        # ADE for each mode
        mode_ades = []
        for ki in range(k):
            err = _l2(pred_k[ai, ki], target[ai])  # [T]
            mode_ades.append(float(err[valid_t].mean()))
        per_agent.append(float(min(mode_ades)))
    if not per_agent:
        return float("nan")
    return float(np.mean(per_agent))


def min_fde_k(
    pred_k: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
) -> float:
    """minFDE@K — best-of-K FDE per agent, averaged across valid agents.

    pred_k : [A, K, T, 2]
    target : [A, T, 2]
    mask   : [A, T] bool
    """
    a, k, t, _ = pred_k.shape
    per_agent: list[float] = []
    for ai in range(a):
        valid_t = np.flatnonzero(mask[ai])
        if valid_t.size == 0:
            continue
        last_t = int(valid_t[-1])
        mode_fdes = []
        for ki in range(k):
            mode_fdes.append(float(_l2(pred_k[ai, ki, last_t], target[ai, last_t])))
        per_agent.append(float(min(mode_fdes)))
    if not per_agent:
        return float("nan")
    return float(np.mean(per_agent))


def miss_rate_k(
    pred_k: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    threshold_m: float = 2.0,
) -> float:
    """Miss Rate@K — fraction of agents whose best-of-K FDE > threshold_m.

    An agent is NOT a miss if its best-of-K FDE is <= threshold_m (inclusive).
    threshold_m default = 2.0 metres (standard Argoverse 2 protocol).

    pred_k : [A, K, T, 2]
    target : [A, T, 2]
    mask   : [A, T] bool
    """
    a, k, t, _ = pred_k.shape
    total = 0
    misses = 0
    for ai in range(a):
        valid_t = np.flatnonzero(mask[ai])
        if valid_t.size == 0:
            continue
        last_t = int(valid_t[-1])
        best_fde = min(
            float(_l2(pred_k[ai, ki, last_t], target[ai, last_t]))
            for ki in range(k)
        )
        total += 1
        if best_fde > threshold_m:
            misses += 1
    if total == 0:
        return float("nan")
    return float(misses / total)


# ---------------------------------------------------------------------------
# Per-agent and per-scene aggregation
# ---------------------------------------------------------------------------

def per_agent_metrics(
    pred_k: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    agent_ids: list[str] | None = None,
    mode_probs: np.ndarray | None = None,
) -> dict[str, dict[str, float]]:
    """Return per-agent ADE, FDE (most-probable mode), minADE@K, minFDE@K.

    pred_k     : [A, K, T, 2]
    target     : [A, T, 2]
    mask       : [A, T] bool
    agent_ids  : optional list of length A
    mode_probs : optional [A, K] probabilities; selects argmax mode for ade/fde
    """
    a, k, t, _ = pred_k.shape
    result: dict[str, dict[str, float]] = {}
    for ai in range(a):
        aid = agent_ids[ai] if agent_ids else str(ai)
        valid_t = np.flatnonzero(mask[ai])
        if valid_t.size == 0:
            result[aid] = {"ade": float("nan"), "fde": float("nan"),
                           "min_ade_k": float("nan"), "min_fde_k": float("nan")}
            continue
        last_t = int(valid_t[-1])
        top_k = int(np.argmax(mode_probs[ai])) if mode_probs is not None else 0
        mode_errors_ade = []
        mode_errors_fde = []
        for ki in range(k):
            err_all = _l2(pred_k[ai, ki], target[ai])  # [T]
            mode_errors_ade.append(float(err_all[valid_t].mean()))
            mode_errors_fde.append(float(err_all[last_t]))
        result[aid] = {
            "ade": mode_errors_ade[top_k],
            "fde": mode_errors_fde[top_k],
            "min_ade_k": float(min(mode_errors_ade)),
            "min_fde_k": float(min(mode_errors_fde)),
        }
    return result


def per_scene_metrics(
    pred_k: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    scene_id: str = "scene",
) -> dict[str, Any]:
    """Aggregate min ADE/FDE and miss rate for a single scene.

    pred_k : [A, K, T, 2]
    target : [A, T, 2]
    mask   : [A, T] bool
    """
    return {
        "scene_id": scene_id,
        "min_ade_k": min_ade_k(pred_k, target, mask),
        "min_fde_k": min_fde_k(pred_k, target, mask),
        "miss_rate_k": miss_rate_k(pred_k, target, mask),
        "n_valid_agents": int(mask.any(axis=-1).sum()),
    }


def scenario_metrics(
    outputs_by_tag: dict[str, list[dict[str, float]]],
) -> dict[str, dict[str, float]]:
    """Group per-scene metric dicts by scenario tag and average each metric.

    outputs_by_tag : {"straight": [{"min_ade_k": 1.2, ...}, ...], ...}
    """
    result: dict[str, dict[str, float]] = {}
    for tag, scenes in outputs_by_tag.items():
        if not scenes:
            continue
        keys = [k for k in scenes[0] if isinstance(scenes[0][k], (int, float))
                and not (isinstance(scenes[0][k], float) and np.isnan(scenes[0][k]))]
        agg: dict[str, float] = {}
        for key in keys:
            vals = [s[key] for s in scenes
                    if isinstance(s.get(key), (int, float))
                    and not (isinstance(s[key], float) and np.isnan(s[key]))]
            agg[key] = float(np.mean(vals)) if vals else float("nan")
        result[tag] = agg
    return result
