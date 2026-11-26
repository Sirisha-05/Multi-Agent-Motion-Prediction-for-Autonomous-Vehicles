"""Modular CARLA prediction visualization interface (visualization only).

Converts focal-frame PredictionOutput trajectories [B, A, K, T_pred, 2] back into
world coordinates via ``focal_to_world_points`` and optionally renders observed
histories and all K=6 predicted modes with mode probabilities via CARLA DebugHelper.

NOTE: This module provides visualization only. It does NOT implement closed-loop
autonomous vehicle control or an MPC/PID controller.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from mobi05.core.geometry import focal_to_world_points
from mobi05.core.schemas import PredictionOutput


def prediction_to_world_trajectories(
    output: PredictionOutput,
    origin_xy: np.ndarray,
    origin_yaw: float,
    batch_idx: int = 0,
    agent_idx: int = 0,
    obs_history_focal: np.ndarray | None = None,
) -> dict[str, Any]:
    """Transform one agent's K-mode PredictionOutput (and optional history) to world XY.

    Returns
    -------
    dict with:
      - ``modes_world``: np.ndarray [K, T_pred, 2]
      - ``mode_probs``: np.ndarray [K]
      - ``history_world``: np.ndarray [T_obs, 2] or None
    """
    traj_k = output.trajectories[batch_idx, agent_idx].detach().cpu().float().numpy()  # [K, T, 2]
    probs = output.mode_probs[batch_idx, agent_idx].detach().cpu().float().numpy()  # [K]
    k, t_pred, _ = traj_k.shape

    modes_world = np.zeros_like(traj_k)
    for ki in range(k):
        modes_world[ki] = focal_to_world_points(traj_k[ki], origin_xy, origin_yaw)

    hist_world = None
    if obs_history_focal is not None:
        hist_world = focal_to_world_points(obs_history_focal, origin_xy, origin_yaw)

    return {
        "modes_world": modes_world,
        "mode_probs": probs,
        "history_world": hist_world,
    }


def draw_prediction_in_carla(
    world: Any,
    output: PredictionOutput,
    origin_xy: np.ndarray,
    origin_yaw: float,
    batch_idx: int = 0,
    agent_idx: int = 0,
    obs_history_focal: np.ndarray | None = None,
    z_height: float = 0.5,
    life_time: float = 0.2,
    convert_rh_to_lh: bool = True,
) -> dict[str, Any]:
    """Render observed history + all K=6 predicted modes in a live CARLA world.

    Uses lazy ``import carla`` so MOBI-05 runs without CARLA installed.
    """
    import carla  # type: ignore[import-not-found]

    vis = prediction_to_world_trajectories(
        output,
        origin_xy=origin_xy,
        origin_yaw=origin_yaw,
        batch_idx=batch_idx,
        agent_idx=agent_idx,
        obs_history_focal=obs_history_focal,
    )
    debug = world.debug
    y_sign = -1.0 if convert_rh_to_lh else 1.0

    def _loc(pt: np.ndarray) -> Any:
        return carla.Location(x=float(pt[0]), y=float(pt[1]) * y_sign, z=z_height)

    # Draw observed history in cyan
    if vis["history_world"] is not None and len(vis["history_world"]) >= 2:
        hw = vis["history_world"]
        for i in range(len(hw) - 1):
            debug.draw_line(_loc(hw[i]), _loc(hw[i + 1]), thickness=0.08,
                            color=carla.Color(0, 200, 255), life_time=life_time)

    # Draw K predicted modes (top mode green, others amber/orange)
    top_k = int(np.argmax(vis["mode_probs"]))
    for ki, mode_xy in enumerate(vis["modes_world"]):
        prob = float(vis["mode_probs"][ki])
        color = carla.Color(0, 255, 80) if ki == top_k else carla.Color(255, int(180 * prob + 60), 0)
        for i in range(len(mode_xy) - 1):
            debug.draw_line(_loc(mode_xy[i]), _loc(mode_xy[i + 1]), thickness=0.06,
                            color=color, life_time=life_time)
        debug.draw_string(_loc(mode_xy[-1]), f"M{ki}:{prob:.2f}", draw_shadow=False,
                          color=color, life_time=life_time)

    return vis
