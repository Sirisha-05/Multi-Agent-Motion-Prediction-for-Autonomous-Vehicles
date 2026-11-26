"""Canonical data schemas shared across datasets, simulators, models, evaluation, and UI."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Any, Literal

import numpy as np
import torch

DatasetSource = Literal["synthetic", "argoverse2", "carla"]


class AgentType(IntEnum):
    """Standardized agent taxonomy across Studio, Argoverse 2, and CARLA."""

    PAD = 0
    VEHICLE = 1
    PEDESTRIAN = 2
    CYCLIST = 3
    HEAVY_VEHICLE = 4


class LaneMarkingType(str, Enum):
    """Road lane and crosswalk marking types."""

    SOLID_WHITE = "solid_white"
    DASHED_WHITE = "dashed_white"
    DOUBLE_YELLOW = "double_yellow"
    CURB = "curb"
    CROSSWALK = "crosswalk"
    NONE = "none"


class TrafficLightState(IntEnum):
    """Traffic signal phase states."""

    NONE = 0
    GREEN = 1
    YELLOW = 2
    RED = 3


@dataclass
class LaneSegment:
    """Directed vectorized road lane segment or crosswalk geometry in world coordinates."""

    lane_id: str
    centerline: np.ndarray  # [N, 2] float32
    left_boundary: np.ndarray | None = None  # [N, 2] float32
    right_boundary: np.ndarray | None = None  # [N, 2] float32
    left_marking: LaneMarkingType = LaneMarkingType.DASHED_WHITE
    right_marking: LaneMarkingType = LaneMarkingType.DASHED_WHITE
    is_intersection: bool = False
    is_crosswalk: bool = False
    has_stop_sign: bool = False
    traffic_light_state: TrafficLightState = TrafficLightState.NONE
    speed_limit_mps: float = 13.89  # ~50 km/h
    predecessors: list[str] = field(default_factory=list)
    successors: list[str] = field(default_factory=list)
    left_neighbor_id: str | None = None
    right_neighbor_id: str | None = None


@dataclass
class TrafficControl:
    """Point/line traffic control entity (traffic light, stop sign, crosswalk region)."""

    control_id: str
    control_type: Literal["traffic_light", "stop_sign", "crosswalk"]
    position: np.ndarray  # [2] (x, y)
    heading: float = 0.0
    state: TrafficLightState = TrafficLightState.NONE
    polygon: np.ndarray | None = None  # [M, 2] for crosswalks/stop zones


@dataclass
class RoadNetwork:
    """Vector map container produced by Studio, Argoverse 2, or CARLA adapters."""

    layout_name: str
    lanes: dict[str, LaneSegment] = field(default_factory=dict)
    controls: list[TrafficControl] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentTrack:
    """Single agent state history and future ground truth in world coordinates."""

    agent_id: str
    agent_type: AgentType
    positions: np.ndarray  # [T_total, 2] float32 (x, y)
    velocities: np.ndarray  # [T_total, 2] float32 (vx, vy)
    headings: np.ndarray  # [T_total] float32 (radians)
    valid_mask: np.ndarray  # [T_total] bool
    length: float = 4.5
    width: float = 1.9
    is_focal: bool = False


@dataclass
class RawScene:
    """Unnormalized multi-agent traffic scene emitted by any dataset or simulator adapter."""

    scene_id: str
    source: DatasetSource
    is_synthetic: bool
    dt: float
    t_obs: int
    t_pred: int
    focal_agent_id: str
    road_network: RoadNetwork
    agents: list[AgentTrack]
    scenario_tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CanonicalScene:
    """Focal-agent-centric vectorized scene ready for storage, batching, and training."""

    scene_id: str
    source: DatasetSource
    is_synthetic: bool
    origin_xy: np.ndarray  # [2] float32 focal position at t_obs - 1
    origin_yaw: float  # focal heading (rad) at t_obs - 1
    agent_hist: np.ndarray  # [A, T_obs, 9] float32
    agent_type: np.ndarray  # [A] int64
    agent_hist_mask: np.ndarray  # [A, T_obs] bool
    agent_future: np.ndarray  # [A, T_pred, 2] float32
    agent_future_mask: np.ndarray  # [A, T_pred] bool
    focal_index: int
    lane_polylines: np.ndarray  # [L, P, 8] float32
    lane_mask: np.ndarray  # [L, P] bool
    lane_center: np.ndarray  # [L, 2] float32
    lane_heading: np.ndarray  # [L] float32
    agent_ids: list[str] = field(default_factory=list)
    lane_ids: list[str] = field(default_factory=list)
    scenario_tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SceneBatch:
    """Batched PyTorch tensor contract consumed identically by all prediction models."""

    agent_hist: torch.Tensor  # [B, A, T_obs, 9] float32
    agent_type: torch.Tensor  # [B, A] int64
    agent_hist_mask: torch.Tensor  # [B, A, T_obs] bool
    agent_future: torch.Tensor  # [B, A, T_pred, 2] float32
    agent_future_mask: torch.Tensor  # [B, A, T_pred] bool
    focal_index: torch.Tensor  # [B] int64
    lane_polylines: torch.Tensor  # [B, L, P, 8] float32
    lane_mask: torch.Tensor  # [B, L, P] bool
    lane_center: torch.Tensor  # [B, L, 2] float32
    lane_heading: torch.Tensor  # [B, L] float32
    scene_ids: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    agent_ids: list[list[str]] = field(default_factory=list)
    scenario_tags: list[list[str]] = field(default_factory=list)

    def to(self, device: torch.device | str, non_blocking: bool = False) -> SceneBatch:
        """Move all tensor fields to the target CPU/CUDA device."""
        return SceneBatch(
            agent_hist=self.agent_hist.to(device, non_blocking=non_blocking),
            agent_type=self.agent_type.to(device, non_blocking=non_blocking),
            agent_hist_mask=self.agent_hist_mask.to(device, non_blocking=non_blocking),
            agent_future=self.agent_future.to(device, non_blocking=non_blocking),
            agent_future_mask=self.agent_future_mask.to(device, non_blocking=non_blocking),
            focal_index=self.focal_index.to(device, non_blocking=non_blocking),
            lane_polylines=self.lane_polylines.to(device, non_blocking=non_blocking),
            lane_mask=self.lane_mask.to(device, non_blocking=non_blocking),
            lane_center=self.lane_center.to(device, non_blocking=non_blocking),
            lane_heading=self.lane_heading.to(device, non_blocking=non_blocking),
            scene_ids=self.scene_ids,
            sources=self.sources,
            agent_ids=self.agent_ids,
            scenario_tags=self.scenario_tags,
        )

    def validate(self) -> None:
        """Assert consistent batch dimensions and tensor ranks."""
        b, a, t_obs, f_a = self.agent_hist.shape
        if f_a != 9:
            raise ValueError(f"Expected 9 agent history features, got {f_a}")
        if self.agent_type.shape != (b, a):
            raise ValueError(f"agent_type shape mismatch: {self.agent_type.shape} vs {(b, a)}")
        if self.agent_hist_mask.shape != (b, a, t_obs):
            raise ValueError("agent_hist_mask shape mismatch")
        if self.agent_future.ndim != 4 or self.agent_future.shape[:2] != (b, a) or self.agent_future.shape[3] != 2:
            raise ValueError(f"agent_future invalid shape: {self.agent_future.shape}")
        t_pred = self.agent_future.shape[2]
        if self.agent_future_mask.shape != (b, a, t_pred):
            raise ValueError("agent_future_mask shape mismatch")
        if self.focal_index.shape != (b,):
            raise ValueError("focal_index shape mismatch")
        if self.lane_polylines.ndim != 4 or self.lane_polylines.shape[0] != b or self.lane_polylines.shape[3] != 8:
            raise ValueError(f"lane_polylines invalid shape: {self.lane_polylines.shape}")
        l_max, p_pts = self.lane_polylines.shape[1], self.lane_polylines.shape[2]
        if self.lane_mask.shape != (b, l_max, p_pts):
            raise ValueError("lane_mask shape mismatch")
        if self.lane_center.shape != (b, l_max, 2) or self.lane_heading.shape != (b, l_max):
            raise ValueError("lane_center or lane_heading shape mismatch")


@dataclass
class PredictionOutput:
    """Unified multi-agent K-mode probabilistic trajectory prediction output."""

    trajectories: torch.Tensor  # [B, A, K, T_pred, 2]
    mode_probs: torch.Tensor  # [B, A, K]
    valid_mask: torch.Tensor | None = None  # [B, A, T_pred] bool
    uncertainty: torch.Tensor | None = None  # [B, A, K, T_pred, 3] -> (sigma_x, sigma_y, rho)
    attention_weights: dict[str, torch.Tensor] | None = None

    def focal_view(self, focal_index: torch.Tensor) -> PredictionOutput:
        """Extract focal-agent predictions [B, 1, K, ...] using batch focal indices."""
        b = self.trajectories.shape[0]
        idx = torch.arange(b, device=self.trajectories.device)
        traj = self.trajectories[idx, focal_index].unsqueeze(1)
        probs = self.mode_probs[idx, focal_index].unsqueeze(1)
        vmask = self.valid_mask[idx, focal_index].unsqueeze(1) if self.valid_mask is not None else None
        unc = self.uncertainty[idx, focal_index].unsqueeze(1) if self.uncertainty is not None else None
        return PredictionOutput(
            trajectories=traj,
            mode_probs=probs,
            valid_mask=vmask,
            uncertainty=unc,
            attention_weights=self.attention_weights,
        )

    def validate(self) -> None:
        """Verify batch/agent/mode/time shapes, probability simplex, and positive sigmas."""
        if self.trajectories.ndim != 5 or self.trajectories.shape[4] != 2:
            raise ValueError(f"Expected trajectories [B, A, K, T, 2], got {self.trajectories.shape}")
        b, a, k, t_pred, _ = self.trajectories.shape
        if self.mode_probs.shape != (b, a, k):
            raise ValueError(f"Invalid mode_probs shape: {self.mode_probs.shape} vs {(b, a, k)}")
        if self.valid_mask is not None and self.valid_mask.shape != (b, a, t_pred):
            raise ValueError(f"Invalid valid_mask shape: {self.valid_mask.shape} vs {(b, a, t_pred)}")
        if self.uncertainty is not None and self.uncertainty.shape != (b, a, k, t_pred, 3):
            raise ValueError(f"Invalid uncertainty shape: {self.uncertainty.shape}")
        if not torch.isfinite(self.trajectories).all():
            raise ValueError("Non-finite values in predicted trajectories")
        if not torch.isfinite(self.mode_probs).all():
            raise ValueError("Non-finite values in mode_probs")
        if (self.mode_probs < -1e-6).any():
            raise ValueError("Negative probabilities in mode_probs")
        prob_sums = self.mode_probs.sum(dim=-1)
        if not torch.allclose(prob_sums, torch.ones_like(prob_sums), atol=1e-3):
            raise ValueError(f"mode_probs must sum to 1.0 per agent, got min={prob_sums.min()}, max={prob_sums.max()}")
        if self.uncertainty is not None:
            if not torch.isfinite(self.uncertainty).all():
                raise ValueError("Non-finite values in uncertainty")
            if (self.uncertainty[..., :2] <= 0).any():
                raise ValueError("sigma_x and sigma_y must be strictly positive")
            if (self.uncertainty[..., 2].abs() >= 1.0).any():
                raise ValueError("Correlation rho must lie strictly in (-1, 1)")


@dataclass
class SafetyReport:
    """Per-scene trajectory conflict and collision-risk diagnostics."""

    scene_id: str
    min_clearance_m: float
    min_ttc_sec: float | None
    min_pet_sec: float | None
    expected_collision_risk: float
    max_mode_collision_risk: float
    off_road_rate: float
    conflict_agents: list[str] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)
