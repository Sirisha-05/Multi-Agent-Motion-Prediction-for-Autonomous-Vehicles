"""MOBI-05 Safety analysis — trajectory conflict detection and failure export.

IMPORTANT DISCLAIMER
--------------------
All outputs from this module are **proximity alerts**, not confirmed collision
predictions.  The module detects geometric closeness between predicted
trajectory ellipses; it does NOT model vehicle dynamics, reaction time, road
physics or driver behaviour.  Results must NOT be reported as collision
probability without additional validation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Proximity / conflict detection
# ---------------------------------------------------------------------------

def detect_trajectory_conflicts(
    pred_trajectories: np.ndarray,
    agent_ids: list[str],
    agent_dims: np.ndarray | None = None,
    threshold_m: float = 1.5,
) -> list[dict[str, Any]]:
    """Detect spatial proximity events between pairs of predicted trajectories.

    Parameters
    ----------
    pred_trajectories : [A, T, 2]  — single-mode (top-mode) predicted positions
    agent_ids         : list of length A
    agent_dims        : [A, 2]  (length, width); if None uses 4.5×1.9 m default
    threshold_m       : Centre-to-centre distance threshold that triggers a
                        PROXIMITY ALERT (not a collision prediction).

    Returns
    -------
    List of proximity event dicts, each containing:
        agent_i, agent_j : str
        timestep         : int
        distance_m       : float
        is_proximity_alert : bool (always True for returned events)
    """
    a, t, _ = pred_trajectories.shape
    if agent_dims is None:
        agent_dims = np.full((a, 2), [4.5, 1.9], dtype=np.float32)

    # Effective radius = half diagonal of bounding box
    radii = 0.5 * np.linalg.norm(agent_dims, axis=-1)  # [A]

    events: list[dict[str, Any]] = []
    for i in range(a):
        for j in range(i + 1, a):
            combined_radius = float(radii[i] + radii[j])
            eff_threshold = max(threshold_m, combined_radius)
            pos_i = pred_trajectories[i]  # [T, 2]
            pos_j = pred_trajectories[j]  # [T, 2]
            dists = np.linalg.norm(pos_i - pos_j, axis=-1)  # [T]
            conflict_steps = np.flatnonzero(dists <= eff_threshold)
            for ti in conflict_steps:
                events.append({
                    "agent_i":           agent_ids[i],
                    "agent_j":           agent_ids[j],
                    "timestep":          int(ti),
                    "distance_m":        float(dists[ti]),
                    "threshold_m":       eff_threshold,
                    "is_proximity_alert": True,
                })
    return events


def time_to_conflict(
    pred_i: np.ndarray,
    pred_j: np.ndarray,
    threshold_m: float,
    dt: float = 0.1,
) -> float | None:
    """Estimate time (seconds) until two agents enter the conflict zone.

    Returns None if trajectories never come within threshold_m of each other.
    Returns 0.0 if they start within the threshold.

    pred_i, pred_j : [T, 2]
    """
    dists = np.linalg.norm(pred_i - pred_j, axis=-1)  # [T]
    conflict_steps = np.flatnonzero(dists <= threshold_m)
    if conflict_steps.size == 0:
        return None
    return float(conflict_steps[0]) * dt


def export_failure_cases(
    evaluator_results: dict[str, Any],
    output_dir: str | Path,
    top_k: int = 20,
) -> Path:
    """Export the top_k worst scenes by minFDE@6 to a JSON file.

    Parameters
    ----------
    evaluator_results : Output of ModelEvaluator.evaluate()
    output_dir        : Directory to write failures JSON
    top_k             : Number of worst scenes to export

    Returns
    -------
    Path to the written JSON file
    """
    import json

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    per_scene: list[dict[str, Any]] = evaluator_results.get("per_scene", [])
    if not per_scene:
        raise ValueError("evaluator_results has no 'per_scene' entries.")

    # Sort by minFDE@6 descending (largest error first; NaN → sort last)
    def sort_key(s: dict) -> float:
        v = s.get("min_fde_k", float("nan"))
        return float(v) if not (isinstance(v, float) and np.isnan(v)) else float("-inf")

    ranked = sorted(per_scene, key=sort_key, reverse=True)[:top_k]

    out_path = output_dir / "failure_cases.json"
    with open(out_path, "w") as f:
        json.dump(
            {
                "description": f"Top-{top_k} worst scenes by minFDE@6 (PROXIMITY ALERTS — not confirmed collisions)",
                "cases": ranked,
            },
            f,
            indent=2,
            default=float,
        )
    print(f"[Safety] Failure cases exported → {out_path}")
    return out_path
