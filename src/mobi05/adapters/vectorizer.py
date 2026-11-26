"""Trajectory and map vectorizer converting RawScene -> CanonicalScene -> SceneBatch."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from mobi05.core.geometry import (
    focal_to_world_points,
    resample_polyline,
    world_to_focal_headings,
    world_to_focal_points,
    world_to_focal_vectors,
)
from mobi05.core.schemas import (
    AgentTrack,
    AgentType,
    CanonicalScene,
    RawScene,
    SceneBatch,
)


@dataclass(frozen=True)
class VectorizerConfig:
    """Tensor shape and ROI bounds for canonical scene vectorization."""

    t_obs: int = 50
    t_pred: int = 60
    max_agents: int = 32
    max_lanes: int = 64
    lane_points: int = 10
    roi_x_min: float = -60.0
    roi_x_max: float = 90.0
    roi_y_min: float = -60.0
    roi_y_max: float = 60.0

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> VectorizerConfig:
        h = cfg.get("horizon", {})
        s = cfg.get("scene_tensor", {})
        return cls(
            t_obs=int(h.get("t_obs", 50)),
            t_pred=int(h.get("t_pred", 60)),
            max_agents=int(s.get("max_agents", 32)),
            max_lanes=int(s.get("max_lanes", 64)),
            lane_points=int(s.get("lane_points", 10)),
            roi_x_min=float(s.get("roi_x_min", -60.0)),
            roi_x_max=float(s.get("roi_x_max", 90.0)),
            roi_y_min=float(s.get("roi_y_min", -60.0)),
            roi_y_max=float(s.get("roi_y_max", 60.0)),
        )


class TrajectoryVectorizer:
    """Converts world-frame RawScene objects into focal-agent SE(2) CanonicalScenes."""

    def __init__(self, config: VectorizerConfig | None = None) -> None:
        self.cfg = config or VectorizerConfig()

    def _find_anchor(self, focal: AgentTrack, t_obs: int) -> tuple[int, np.ndarray, float]:
        obs_valid = np.flatnonzero(focal.valid_mask[:t_obs])
        if len(obs_valid) == 0:
            raise ValueError(f"Focal agent {focal.agent_id!r} has no valid observations in [0, {t_obs}).")
        anchor_idx = int(obs_valid[-1])
        origin_xy = np.asarray(focal.positions[anchor_idx], dtype=np.float32)
        origin_yaw = float(focal.headings[anchor_idx])
        return anchor_idx, origin_xy, origin_yaw

    def _select_agents(
        self,
        agents: list[AgentTrack],
        focal_id: str,
        origin_xy: np.ndarray,
        anchor_idx: int,
        t_obs: int,
    ) -> list[AgentTrack]:
        focal = next((a for a in agents if a.agent_id == focal_id), None)
        if focal is None:
            raise ValueError(f"Focal agent {focal_id!r} not found in scene agents.")

        neighbors: list[tuple[float, AgentTrack]] = []
        for agent in agents:
            if agent.agent_id == focal_id:
                continue
            obs_valid = np.flatnonzero(agent.valid_mask[:t_obs])
            if len(obs_valid) == 0:
                continue
            ref_idx = anchor_idx if agent.valid_mask[anchor_idx] else int(obs_valid[-1])
            dist = float(np.linalg.norm(agent.positions[ref_idx] - origin_xy))
            neighbors.append((dist, agent))

        neighbors.sort(key=lambda item: (item[0], item[1].agent_id))
        selected = [focal] + [item[1] for item in neighbors[: max(0, self.cfg.max_agents - 1)]]
        return selected

    def vectorize(self, scene: RawScene) -> CanonicalScene:
        """Transform a RawScene into a fixed-shape focal-centric CanonicalScene on CPU."""
        t_obs = self.cfg.t_obs
        t_pred = self.cfg.t_pred
        t_total = t_obs + t_pred
        if scene.t_obs != t_obs or scene.t_pred != t_pred:
            raise ValueError(
                f"Scene horizon ({scene.t_obs}, {scene.t_pred}) mismatches vectorizer ({t_obs}, {t_pred})."
            )

        focal = next((a for a in scene.agents if a.agent_id == scene.focal_agent_id), None)
        if focal is None:
            raise ValueError(f"Focal agent {scene.focal_agent_id!r} missing from scene {scene.scene_id!r}.")

        anchor_idx, origin_xy, origin_yaw = self._find_anchor(focal, t_obs)
        selected_agents = self._select_agents(scene.agents, scene.focal_agent_id, origin_xy, anchor_idx, t_obs)

        a_max = self.cfg.max_agents
        agent_hist = np.zeros((a_max, t_obs, 9), dtype=np.float32)
        agent_type = np.full((a_max,), int(AgentType.PAD), dtype=np.int64)
        agent_hist_mask = np.zeros((a_max, t_obs), dtype=bool)
        agent_future = np.zeros((a_max, t_pred, 2), dtype=np.float32)
        agent_future_mask = np.zeros((a_max, t_pred), dtype=bool)
        agent_ids: list[str] = [""] * a_max

        for slot, track in enumerate(selected_agents):
            if len(track.positions) < t_total:
                raise ValueError(f"Agent {track.agent_id!r} length {len(track.positions)} < {t_total}")
            agent_type[slot] = int(track.agent_type)
            agent_ids[slot] = track.agent_id

            obs_mask = np.asarray(track.valid_mask[:t_obs], dtype=bool)
            fut_mask = np.asarray(track.valid_mask[t_obs:t_total], dtype=bool)

            pos_obs = world_to_focal_points(track.positions[:t_obs], origin_xy, origin_yaw)
            vel_obs = world_to_focal_vectors(track.velocities[:t_obs], origin_yaw)
            yaw_obs = np.asarray(world_to_focal_headings(track.headings[:t_obs], origin_yaw), dtype=np.float32)

            # Mask out invalid observations strictly
            pos_obs = np.where(obs_mask[:, None], pos_obs, 0.0)
            vel_obs = np.where(obs_mask[:, None], vel_obs, 0.0)
            cos_h = np.where(obs_mask, np.cos(yaw_obs), 0.0).astype(np.float32)
            sin_h = np.where(obs_mask, np.sin(yaw_obs), 0.0).astype(np.float32)
            len_arr = np.where(obs_mask, np.float32(track.length), 0.0).astype(np.float32)
            wid_arr = np.where(obs_mask, np.float32(track.width), 0.0).astype(np.float32)
            val_arr = obs_mask.astype(np.float32)

            agent_hist[slot] = np.stack(
                [
                    pos_obs[:, 0],
                    pos_obs[:, 1],
                    vel_obs[:, 0],
                    vel_obs[:, 1],
                    cos_h,
                    sin_h,
                    len_arr,
                    wid_arr,
                    val_arr,
                ],
                axis=-1,
            ).astype(np.float32)
            agent_hist_mask[slot] = obs_mask

            pos_fut = world_to_focal_points(track.positions[t_obs:t_total], origin_xy, origin_yaw)
            agent_future[slot] = np.where(fut_mask[:, None], pos_fut, 0.0).astype(np.float32)
            agent_future_mask[slot] = fut_mask

        # Vectorize local lane polylines within ROI
        l_max = self.cfg.max_lanes
        p_pts = self.cfg.lane_points
        lane_polylines = np.zeros((l_max, p_pts, 8), dtype=np.float32)
        lane_mask = np.zeros((l_max, p_pts), dtype=bool)
        lane_center = np.zeros((l_max, 2), dtype=np.float32)
        lane_heading = np.zeros((l_max,), dtype=np.float32)
        lane_ids: list[str] = [""] * l_max

        cand_lanes: list[tuple[float, str, np.ndarray, Any]] = []
        for lid, seg in scene.road_network.lanes.items():
            pts_local = world_to_focal_points(seg.centerline, origin_xy, origin_yaw)
            in_x = (pts_local[:, 0] >= self.cfg.roi_x_min) & (pts_local[:, 0] <= self.cfg.roi_x_max)
            in_y = (pts_local[:, 1] >= self.cfg.roi_y_min) & (pts_local[:, 1] <= self.cfg.roi_y_max)
            if not np.any(in_x & in_y):
                continue
            resampled = resample_polyline(pts_local, p_pts)
            mid_pt = resampled[p_pts // 2]
            dist = float(np.hypot(mid_pt[0], mid_pt[1]))
            cand_lanes.append((dist, lid, resampled, seg))

        cand_lanes.sort(key=lambda item: (item[0], item[1]))
        for idx, (_, lid, pts, seg) in enumerate(cand_lanes[:l_max]):
            lane_ids[idx] = lid
            tangents = np.zeros_like(pts)
            if p_pts >= 2:
                tangents[1:-1] = pts[2:] - pts[:-2]
                tangents[0] = pts[1] - pts[0]
                tangents[-1] = pts[-1] - pts[-2]
            norms = np.linalg.norm(tangents, axis=1, keepdims=True)
            tangents = (tangents / np.maximum(norms, 1e-6)).astype(np.float32)

            is_inter = np.full((p_pts,), float(seg.is_intersection), dtype=np.float32)
            has_stop = np.full((p_pts,), float(seg.has_stop_sign), dtype=np.float32)
            tl_norm = np.full((p_pts,), float(int(seg.traffic_light_state)) / 3.0, dtype=np.float32)
            is_cw = np.full((p_pts,), float(seg.is_crosswalk), dtype=np.float32)

            lane_polylines[idx] = np.stack(
                [
                    pts[:, 0],
                    pts[:, 1],
                    tangents[:, 0],
                    tangents[:, 1],
                    is_inter,
                    has_stop,
                    tl_norm,
                    is_cw,
                ],
                axis=-1,
            ).astype(np.float32)
            lane_mask[idx] = True
            mid_idx = p_pts // 2
            lane_center[idx] = pts[mid_idx]
            lane_heading[idx] = float(np.arctan2(tangents[mid_idx, 1], tangents[mid_idx, 0]))

        meta = dict(scene.metadata)
        meta["anchor_obs_index"] = anchor_idx
        meta["dt"] = scene.dt

        return CanonicalScene(
            scene_id=scene.scene_id,
            source=scene.source,
            is_synthetic=scene.is_synthetic,
            origin_xy=origin_xy,
            origin_yaw=origin_yaw,
            agent_hist=agent_hist,
            agent_type=agent_type,
            agent_hist_mask=agent_hist_mask,
            agent_future=agent_future,
            agent_future_mask=agent_future_mask,
            focal_index=0,
            lane_polylines=lane_polylines,
            lane_mask=lane_mask,
            lane_center=lane_center,
            lane_heading=lane_heading,
            agent_ids=agent_ids,
            lane_ids=lane_ids,
            scenario_tags=list(scene.scenario_tags),
            metadata=meta,
        )

    @staticmethod
    def inverse_transform_points(scene: CanonicalScene, local_points: np.ndarray) -> np.ndarray:
        """Transform focal-frame coordinates back into original world coordinates."""
        return focal_to_world_points(local_points, scene.origin_xy, scene.origin_yaw)


def collate_canonical_scenes(scenes: list[CanonicalScene]) -> SceneBatch:
    """Stack a list of CanonicalScene objects into a validated CPU SceneBatch."""
    if not scenes:
        raise ValueError("Cannot collate an empty list of CanonicalScene objects.")
    batch = SceneBatch(
        agent_hist=torch.from_numpy(np.stack([s.agent_hist for s in scenes], axis=0)),
        agent_type=torch.from_numpy(np.stack([s.agent_type for s in scenes], axis=0)),
        agent_hist_mask=torch.from_numpy(np.stack([s.agent_hist_mask for s in scenes], axis=0)),
        agent_future=torch.from_numpy(np.stack([s.agent_future for s in scenes], axis=0)),
        agent_future_mask=torch.from_numpy(np.stack([s.agent_future_mask for s in scenes], axis=0)),
        focal_index=torch.tensor([s.focal_index for s in scenes], dtype=torch.long),
        lane_polylines=torch.from_numpy(np.stack([s.lane_polylines for s in scenes], axis=0)),
        lane_mask=torch.from_numpy(np.stack([s.lane_mask for s in scenes], axis=0)),
        lane_center=torch.from_numpy(np.stack([s.lane_center for s in scenes], axis=0)),
        lane_heading=torch.from_numpy(np.stack([s.lane_heading for s in scenes], axis=0)),
        scene_ids=[s.scene_id for s in scenes],
        sources=[s.source for s in scenes],
        agent_ids=[list(s.agent_ids) for s in scenes],
        scenario_tags=[list(s.scenario_tags) for s in scenes],
    )
    batch.validate()
    return batch
