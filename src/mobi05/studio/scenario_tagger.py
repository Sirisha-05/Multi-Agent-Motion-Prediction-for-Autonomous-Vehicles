"""Deterministic rule-based scenario tagger for synthetic, Argoverse 2, and CARLA scenes."""

from __future__ import annotations

import numpy as np

from mobi05.core.geometry import wrap_angle
from mobi05.core.schemas import AgentType, RawScene


def tag_scene(scene: RawScene) -> list[str]:
    """Infer standardized scenario tags from agent kinematics and road topology."""
    tags: set[str] = set(scene.scenario_tags)
    focal = next((a for a in scene.agents if a.agent_id == scene.focal_agent_id), None)
    if focal is None:
        return sorted(tags)

    valid_idx = np.flatnonzero(focal.valid_mask)
    if len(valid_idx) >= 4:
        start_yaw = float(focal.headings[valid_idx[0]])
        end_yaw = float(focal.headings[valid_idx[-1]])
        delta_yaw_deg = float(np.rad2deg(wrap_angle(end_yaw - start_yaw)))
        if delta_yaw_deg > 35.0:
            tags.add("left_turn")
        elif delta_yaw_deg < -35.0:
            tags.add("right_turn")
        elif abs(delta_yaw_deg) < 12.0:
            tags.add("straight_driving")

        speeds = np.linalg.norm(focal.velocities[valid_idx], axis=1)
        if len(speeds) >= 3:
            accels = np.diff(speeds) / max(scene.dt, 1e-3)
            if float(np.min(accels)) <= -3.5:
                tags.add("sudden_braking")

    if any(a.agent_type == AgentType.PEDESTRIAN for a in scene.agents):
        tags.add("pedestrian_interaction")

    if len(scene.agents) >= 8 and any(seg.is_intersection for seg in scene.road_network.lanes.values()):
        tags.add("dense_intersection")

    return sorted(tags)
