"""Deterministic IDM + path-following multi-agent kinematic simulator for Scenario Lab."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from mobi05.core.geometry import wrap_angle
from mobi05.core.schemas import AgentTrack, AgentType, RoadNetwork

DEFAULT_DIMENSIONS: dict[AgentType, tuple[float, float]] = {
    AgentType.VEHICLE: (4.5, 1.9),
    AgentType.PEDESTRIAN: (0.6, 0.6),
    AgentType.CYCLIST: (1.8, 0.7),
    AgentType.HEAVY_VEHICLE: (8.5, 2.5),
}


@dataclass
class LanePath:
    """Continuous arc-length parameterized path across connected LaneSegments."""

    points: np.ndarray  # [M, 2]
    cum_s: np.ndarray  # [M]
    tangents: np.ndarray  # [M, 2]
    headings: np.ndarray  # [M]
    total_length: float

    @classmethod
    def from_lane_ids(cls, network: RoadNetwork, lane_ids: list[str]) -> LanePath:
        if not lane_ids:
            raise ValueError("lane_ids cannot be empty")
        chunks: list[np.ndarray] = []
        for idx, lid in enumerate(lane_ids):
            pts = network.lanes[lid].centerline
            if idx > 0 and np.linalg.norm(chunks[-1][-1] - pts[0]) < 0.75:
                pts = pts[1:]
            chunks.append(pts)
        points = np.concatenate(chunks, axis=0).astype(np.float32)
        deltas = np.diff(points, axis=0)
        seg_lens = np.linalg.norm(deltas, axis=1)
        cum_s = np.concatenate([[0.0], np.cumsum(seg_lens)]).astype(np.float32)

        tangents = np.zeros_like(points)
        tangents[1:-1] = points[2:] - points[:-2]
        tangents[0] = points[1] - points[0]
        tangents[-1] = points[-1] - points[-2]
        norms = np.linalg.norm(tangents, axis=1, keepdims=True)
        tangents = (tangents / np.maximum(norms, 1e-6)).astype(np.float32)
        headings = np.arctan2(tangents[:, 1], tangents[:, 0]).astype(np.float32)
        return cls(
            points=points,
            cum_s=cum_s,
            tangents=tangents,
            headings=headings,
            total_length=float(cum_s[-1]),
        )

    def sample(self, s: float) -> tuple[np.ndarray, np.ndarray, float]:
        """Evaluate (position, tangent, heading) at arc-length s (clamped to path)."""
        s_clamped = float(np.clip(s, 0.0, self.total_length))
        x = float(np.interp(s_clamped, self.cum_s, self.points[:, 0]))
        y = float(np.interp(s_clamped, self.cum_s, self.points[:, 1]))
        tx = float(np.interp(s_clamped, self.cum_s, self.tangents[:, 0]))
        ty = float(np.interp(s_clamped, self.cum_s, self.tangents[:, 1]))
        norm = max(float(np.hypot(tx, ty)), 1e-6)
        tangent = np.array([tx / norm, ty / norm], dtype=np.float32)
        heading = float(np.arctan2(tangent[1], tangent[0]))
        return np.array([x, y], dtype=np.float32), tangent, heading


@dataclass
class AgentSimSpec:
    """Declarative specification for one simulated agent in a Scenario Lab rollout."""

    agent_id: str
    agent_type: AgentType
    lane_ids: list[str]
    s_init: float
    v_init: float
    v_target: float
    is_focal: bool = False
    lateral_offset_init: float = 0.0
    lateral_offset_target: float = 0.0
    lane_change_t_start: float | None = None
    lane_change_t_end: float | None = None
    brake_t_start: float | None = None
    brake_t_end: float | None = None
    brake_decel: float = -5.5
    stop_at_s: float | None = None
    stop_t_release: float | None = None
    lead_agent_id: str | None = None
    lead_s_offset: float = 0.0
    conflict_point_xy: np.ndarray | None = None
    conflict_yield_to_id: str | None = None
    conflict_stop_s: float | None = None
    conflict_clear_radius_m: float = 16.0
    active_t_start: int = 0
    active_t_end: int | None = None
    dimensions: tuple[float, float] | None = None
    extra_waypoints: np.ndarray | None = None
    meta: dict[str, float] = field(default_factory=dict)


def _lateral_offset_and_rate(spec: AgentSimSpec, t_sec: float) -> tuple[float, float]:
    d0 = spec.lateral_offset_init
    d1 = spec.lateral_offset_target
    if spec.lane_change_t_start is None or spec.lane_change_t_end is None or abs(d1 - d0) < 1e-5:
        return d0, 0.0
    t0, t1 = spec.lane_change_t_start, spec.lane_change_t_end
    if t_sec <= t0:
        return d0, 0.0
    if t_sec >= t1:
        return d1, 0.0
    dur = max(t1 - t0, 1e-4)
    u = (t_sec - t0) / dur
    d = d0 + (d1 - d0) * 0.5 * (1.0 - np.cos(np.pi * u))
    d_dot = (d1 - d0) * 0.5 * (np.pi / dur) * np.sin(np.pi * u)
    return float(d), float(d_dot)


def _idm_accel(
    v: float,
    v_target: float,
    gap: float | None = None,
    v_lead: float | None = None,
    a_max: float = 2.2,
    b_comf: float = 2.8,
    s0: float = 2.5,
    time_headway: float = 1.4,
) -> float:
    """Compute longitudinal Intelligent Driver Model acceleration."""
    v_safe = max(v, 0.0)
    v_des = max(v_target, 0.5)
    free_term = 1.0 - (v_safe / v_des) ** 4
    if gap is None or v_lead is None:
        return float(np.clip(a_max * free_term, -7.5, a_max))
    dv = v_safe - max(v_lead, 0.0)
    s_star = s0 + max(0.0, v_safe * time_headway + (v_safe * dv) / (2.0 * np.sqrt(a_max * b_comf)))
    eff_gap = max(gap, 0.35)
    accel = a_max * (free_term - (s_star / eff_gap) ** 2)
    return float(np.clip(accel, -7.5, a_max))


def rollout_agents(
    network: RoadNetwork,
    specs: list[AgentSimSpec],
    dt: float = 0.1,
    t_obs: int = 50,
    t_pred: int = 60,
    rng: np.random.Generator | None = None,
    obs_noise_std_m: float = 0.0,
) -> list[AgentTrack]:
    """Simulate a coherent multi-agent rollout across T_total = t_obs + t_pred steps."""
    t_total = t_obs + t_pred
    paths: dict[str, LanePath] = {}
    for spec in specs:
        if spec.extra_waypoints is not None:
            pts = np.asarray(spec.extra_waypoints, dtype=np.float32)
            deltas = np.diff(pts, axis=0)
            cum_s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(deltas, axis=1))]).astype(np.float32)
            tangents = np.zeros_like(pts)
            tangents[1:-1] = pts[2:] - pts[:-2]
            tangents[0] = pts[1] - pts[0]
            tangents[-1] = pts[-1] - pts[-2]
            tangents /= np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-6)
            headings = np.arctan2(tangents[:, 1], tangents[:, 0]).astype(np.float32)
            paths[spec.agent_id] = LanePath(pts, cum_s, tangents, headings, float(cum_s[-1]))
        else:
            paths[spec.agent_id] = LanePath.from_lane_ids(network, spec.lane_ids)

    s_state = {sp.agent_id: float(sp.s_init) for sp in specs}
    v_state = {sp.agent_id: float(sp.v_init) for sp in specs}

    pos_hist = {sp.agent_id: np.zeros((t_total, 2), dtype=np.float32) for sp in specs}
    vel_hist = {sp.agent_id: np.zeros((t_total, 2), dtype=np.float32) for sp in specs}
    yaw_hist = {sp.agent_id: np.zeros((t_total,), dtype=np.float32) for sp in specs}
    mask_hist = {sp.agent_id: np.zeros((t_total,), dtype=bool) for sp in specs}

    spec_by_id = {sp.agent_id: sp for sp in specs}

    for step in range(t_total):
        t_sec = step * dt
        # 1. Record current states at step
        for sp in specs:
            aid = sp.agent_id
            end_step = t_total if sp.active_t_end is None else sp.active_t_end
            active = sp.active_t_start <= step < end_step
            mask_hist[aid][step] = active

            p_c, tan, yaw_c = paths[aid].sample(s_state[aid])
            left_n = np.array([-tan[1], tan[0]], dtype=np.float32)
            d_lat, d_dot = _lateral_offset_and_rate(sp, t_sec)
            pos = (p_c + d_lat * left_n).astype(np.float32)
            vel = (v_state[aid] * tan + d_dot * left_n).astype(np.float32)
            speed = float(np.linalg.norm(vel))
            yaw = float(np.arctan2(vel[1], vel[0])) if speed > 0.25 else yaw_c

            pos_hist[aid][step] = pos
            vel_hist[aid][step] = vel
            yaw_hist[aid][step] = float(wrap_angle(yaw))

        # 2. Compute accelerations & advance kinematics to step + 1
        next_s: dict[str, float] = {}
        next_v: dict[str, float] = {}
        for sp in specs:
            aid = sp.agent_id
            s_cur = s_state[aid]
            v_cur = v_state[aid]

            if sp.brake_t_start is not None and sp.brake_t_end is not None and sp.brake_t_start <= t_sec <= sp.brake_t_end:
                accel = sp.brake_decel
            else:
                gap: float | None = None
                v_lead: float | None = None

                # Following lead vehicle on same/mapped path
                if sp.lead_agent_id is not None and sp.lead_agent_id in s_state:
                    lead_sp = spec_by_id[sp.lead_agent_id]
                    lead_len = (lead_sp.dimensions or DEFAULT_DIMENSIONS[lead_sp.agent_type])[0]
                    ego_len = (sp.dimensions or DEFAULT_DIMENSIONS[sp.agent_type])[0]
                    cand_gap = (s_state[sp.lead_agent_id] + sp.lead_s_offset) - s_cur - 0.5 * (lead_len + ego_len)
                    if cand_gap > -1.0:
                        gap = cand_gap
                        v_lead = v_state[sp.lead_agent_id]

                # Static stop line (stop sign / red light / planned yield)
                if sp.stop_at_s is not None and (sp.stop_t_release is None or t_sec < sp.stop_t_release):
                    stop_gap = sp.stop_at_s - s_cur
                    if 0.0 <= stop_gap < (gap if gap is not None else 1e9):
                        gap = stop_gap
                        v_lead = 0.0

                # Dynamic conflict yielding (e.g., unprotected left turn or pedestrian crossing)
                if (
                    sp.conflict_point_xy is not None
                    and sp.conflict_yield_to_id is not None
                    and sp.conflict_stop_s is not None
                ):
                    other_pos = pos_hist[sp.conflict_yield_to_id][step]
                    if np.linalg.norm(other_pos - sp.conflict_point_xy) < sp.conflict_clear_radius_m:
                        c_gap = sp.conflict_stop_s - s_cur
                        if -0.5 < c_gap < (gap if gap is not None else 1e9):
                            gap = max(c_gap, 0.2)
                            v_lead = 0.0

                a_max = 1.2 if sp.agent_type == AgentType.PEDESTRIAN else 2.2
                accel = _idm_accel(v_cur, sp.v_target, gap=gap, v_lead=v_lead, a_max=a_max)

            v_new = max(0.0, v_cur + accel * dt)
            s_new = min(paths[aid].total_length, s_cur + 0.5 * (v_cur + v_new) * dt)
            next_v[aid] = v_new
            next_s[aid] = s_new

        s_state = next_s
        v_state = next_v

    tracks: list[AgentTrack] = []
    for sp in specs:
        aid = sp.agent_id
        positions = pos_hist[aid]
        if obs_noise_std_m > 0.0 and rng is not None:
            noise = rng.normal(0.0, obs_noise_std_m, size=(t_obs, 2)).astype(np.float32)
            positions[:t_obs] = np.where(mask_hist[aid][:t_obs, None], positions[:t_obs] + noise, 0.0)
        length, width = sp.dimensions or DEFAULT_DIMENSIONS[sp.agent_type]
        tracks.append(
            AgentTrack(
                agent_id=aid,
                agent_type=sp.agent_type,
                positions=positions,
                velocities=vel_hist[aid],
                headings=yaw_hist[aid],
                valid_mask=mask_hist[aid],
                length=length,
                width=width,
                is_focal=sp.is_focal,
            )
        )
    return tracks
