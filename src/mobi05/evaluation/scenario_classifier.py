"""Defensible kinematic and traffic-density scenario labeling for evaluation.

Used purely for post-hoc evaluation grouping (never leaked into model inputs).
Labels are derived deterministically from focal-agent kinematics in the
focal-centric coordinate frame and valid neighbor count.
"""

from __future__ import annotations

import numpy as np


def classify_av2_scene_kinematics(
    agent_hist: np.ndarray,       # [A, T_obs, 9]
    agent_hist_mask: np.ndarray,  # [A, T_obs]
    agent_future: np.ndarray,     # [A, T_pred, 2]
    agent_future_mask: np.ndarray,  # [A, T_pred]
    focal_index: int,
) -> list[str]:
    """Return defensible kinematic and density tags for an Argoverse 2 scene.

    Kinematic regime (focal agent over 6.0 s future):
      - ``stationary_or_low_speed``: net future displacement < 3.0 m
      - ``turning``: displacement >= 3.0 m and |net heading change| >= 0.45 rad (~26 deg)
      - ``lateral_maneuver``: displacement >= 3.0 m, |Δθ| < 0.45 rad, |Δy_focal| >= 2.0 m
      - ``straight_cruising``: displacement >= 3.0 m, |Δθ| < 0.45 rad, |Δy_focal| < 2.0 m

    Traffic density:
      - ``dense_traffic``: >= 10 valid agents observed in history
      - ``moderate_traffic``: 4..9 valid agents
      - ``sparse_traffic``: <= 3 valid agents
    """
    tags: list[str] = []

    n_valid_agents = int(agent_hist_mask.any(axis=-1).sum())
    if n_valid_agents >= 10:
        tags.append("dense_traffic")
    elif n_valid_agents >= 4:
        tags.append("moderate_traffic")
    else:
        tags.append("sparse_traffic")

    f_mask = agent_future_mask[focal_index]
    f_fut = agent_future[focal_index]
    valid_steps = np.flatnonzero(f_mask)
    if valid_steps.size < 2:
        tags.append("unclassified_kinematics")
        return tags

    start_xy = f_fut[valid_steps[0]]
    end_xy = f_fut[valid_steps[-1]]
    disp = float(np.linalg.norm(end_xy - start_xy))

    if disp < 3.0:
        tags.append("stationary_or_low_speed")
        return tags

    # Estimate heading change from first-second vs last-second velocity vector
    early_idx = valid_steps[min(5, len(valid_steps) - 1)]
    late_prev_idx = valid_steps[max(0, len(valid_steps) - 6)]
    v_start = f_fut[early_idx] - start_xy
    v_end = end_xy - f_fut[late_prev_idx]
    if np.linalg.norm(v_start) > 0.3 and np.linalg.norm(v_end) > 0.3:
        h0 = float(np.arctan2(v_start[1], v_start[0]))
        h1 = float(np.arctan2(v_end[1], v_end[0]))
        dtheta = abs((h1 - h0 + np.pi) % (2.0 * np.pi) - np.pi)
    else:
        dtheta = 0.0

    # Focal frame at t_obs-1 has +x along focal heading, +y lateral
    dy_lat = abs(float(end_xy[1]))

    if dtheta >= 0.45:
        tags.append("turning")
    elif dy_lat >= 2.0:
        tags.append("lateral_maneuver")
    else:
        tags.append("straight_cruising")

    return tags
