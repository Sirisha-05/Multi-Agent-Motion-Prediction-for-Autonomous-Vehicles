"""Versioned offline CARLA trace schema and atomic JSON serialization.

Sampling protocol:
  - Default 10 Hz (dt = 0.1 s), 50 observation steps + 60 future steps (110 total).
  - Coordinates are stored in right-handed 2D world meters (x, y) with counter-clockwise
    yaw in radians, matching MOBI-05 RoadNetwork / AgentTrack conventions.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

CARLA_TRACE_SCHEMA_VERSION = "1.0.0"


@dataclass
class CarlaTraceActor:
    """Recorded actor trajectory and physical dimensions in a CARLA trace."""

    actor_id: str
    actor_type: str  # "vehicle" | "pedestrian" | "cyclist" | "heavy_vehicle"
    positions: list[list[float]]  # [T_total, 2] (x, y) in meters
    velocities: list[list[float]]  # [T_total, 2] (vx, vy) in m/s
    headings: list[float]  # [T_total] radians
    valid_mask: list[bool]  # [T_total]
    length: float = 4.5
    width: float = 1.9
    is_focal: bool = False
    yaw_rate: list[float | None] | None = None  # [T_total] rad/s; None if unavailable


@dataclass
class CarlaTraceLane:
    """Recorded lane segment geometry and topology in a CARLA trace."""

    lane_id: str
    centerline: list[list[float]]  # [N, 2]
    left_boundary: list[list[float]] | None = None
    right_boundary: list[list[float]] | None = None
    is_intersection: bool = False
    speed_limit_mps: float = 13.89
    predecessors: list[str] = field(default_factory=list)
    successors: list[str] = field(default_factory=list)
    left_neighbor_id: str | None = None
    right_neighbor_id: str | None = None


@dataclass
class CarlaTrace:
    """Self-contained, versioned offline CARLA simulation trace."""

    scenario_id: str
    scenario_type: str
    town_name: str
    timestamps: list[float]  # [T_total] seconds
    focal_actor_id: str
    actors: list[CarlaTraceActor]
    lanes: list[CarlaTraceLane] = field(default_factory=list)
    dt: float = 0.1
    sampling_hz: float = 10.0
    t_obs: int = 50
    t_pred: int = 60
    seed: int = 42
    scenario_config: dict[str, Any] = field(default_factory=dict)
    coordinate_system: str = "right_handed_xy_meters"
    units: str = "meters"
    schema_version: str = CARLA_TRACE_SCHEMA_VERSION

    def validate(self) -> None:
        """Strictly validate schema version, timestamps, actors, and finite coordinates."""
        if not self.schema_version:
            raise ValueError("Missing schema_version in CarlaTrace.")
        if not self.scenario_id or not self.town_name:
            raise ValueError("scenario_id and town_name must be non-empty.")
        if self.dt <= 0 or not np.isfinite(self.dt):
            raise ValueError(f"Invalid dt: {self.dt}")
        if self.sampling_hz <= 0 or abs((1.0 / self.dt) - self.sampling_hz) > 1e-2:
            raise ValueError(f"dt={self.dt} inconsistent with sampling_hz={self.sampling_hz}")

        t_total = self.t_obs + self.t_pred
        if len(self.timestamps) != t_total:
            raise ValueError(f"Expected {t_total} timestamps, got {len(self.timestamps)}")
        ts = np.asarray(self.timestamps, dtype=np.float64)
        if not np.isfinite(ts).all():
            raise ValueError("Non-finite values in timestamps.")
        if t_total > 1 and np.any(np.diff(ts) <= 0):
            raise ValueError("Timestamps must be strictly increasing.")

        if not self.actors:
            raise ValueError("CarlaTrace must contain at least one actor.")
        actor_ids = [a.actor_id for a in self.actors]
        if len(set(actor_ids)) != len(actor_ids):
            raise ValueError("Duplicate actor_id entries in CarlaTrace.")
        if self.focal_actor_id not in actor_ids:
            raise ValueError(f"focal_actor_id {self.focal_actor_id!r} not found in actors.")

        for actor in self.actors:
            if len(actor.positions) != t_total or len(actor.velocities) != t_total:
                raise ValueError(f"Actor {actor.actor_id!r} position/velocity length != {t_total}")
            if len(actor.headings) != t_total or len(actor.valid_mask) != t_total:
                raise ValueError(f"Actor {actor.actor_id!r} heading/mask length != {t_total}")
            vm = np.asarray(actor.valid_mask, dtype=bool)
            pos = np.asarray(actor.positions, dtype=np.float32)
            vel = np.asarray(actor.velocities, dtype=np.float32)
            hdg = np.asarray(actor.headings, dtype=np.float32)
            if pos.shape != (t_total, 2) or vel.shape != (t_total, 2):
                raise ValueError(f"Actor {actor.actor_id!r} invalid coordinate shape.")
            if vm.any():
                if not (np.isfinite(pos[vm]).all() and np.isfinite(vel[vm]).all() and np.isfinite(hdg[vm]).all()):
                    raise ValueError(f"Actor {actor.actor_id!r} has non-finite values on valid frames.")
            if actor.yaw_rate is not None:
                if len(actor.yaw_rate) != t_total:
                    raise ValueError(f"Actor {actor.actor_id!r} yaw_rate length != {t_total}")
                for idx, yr in enumerate(actor.yaw_rate):
                    if yr is not None and not np.isfinite(float(yr)):
                        raise ValueError(f"Actor {actor.actor_id!r} has non-finite yaw_rate at step {idx}.")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "schema_version": self.schema_version,
            "scenario_id": self.scenario_id,
            "scenario_type": self.scenario_type,
            "town_name": self.town_name,
            "dt": self.dt,
            "sampling_hz": self.sampling_hz,
            "t_obs": self.t_obs,
            "t_pred": self.t_pred,
            "timestamps": self.timestamps,
            "focal_actor_id": self.focal_actor_id,
            "seed": self.seed,
            "scenario_config": self.scenario_config,
            "coordinate_system": self.coordinate_system,
            "units": self.units,
            "actors": [
                {
                    "actor_id": a.actor_id,
                    "actor_type": a.actor_type,
                    "positions": a.positions,
                    "velocities": a.velocities,
                    "headings": a.headings,
                    "valid_mask": a.valid_mask,
                    "length": a.length,
                    "width": a.width,
                    "is_focal": a.is_focal,
                    **({"yaw_rate": a.yaw_rate} if a.yaw_rate is not None else {}),
                }
                for a in self.actors
            ],
            "lanes": [
                {
                    "lane_id": ln.lane_id,
                    "centerline": ln.centerline,
                    "left_boundary": ln.left_boundary,
                    "right_boundary": ln.right_boundary,
                    "is_intersection": ln.is_intersection,
                    "speed_limit_mps": ln.speed_limit_mps,
                    "predecessors": ln.predecessors,
                    "successors": ln.successors,
                    "left_neighbor_id": ln.left_neighbor_id,
                    "right_neighbor_id": ln.right_neighbor_id,
                }
                for ln in self.lanes
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CarlaTrace:
        required = {"schema_version", "scenario_id", "scenario_type", "town_name", "timestamps", "focal_actor_id", "actors"}
        missing = required - set(data.keys())
        if missing:
            raise ValueError(f"Malformed CarlaTrace JSON, missing keys: {sorted(missing)}")

        actors = [
            CarlaTraceActor(
                actor_id=str(a["actor_id"]),
                actor_type=str(a.get("actor_type", "vehicle")),
                positions=a["positions"],
                velocities=a["velocities"],
                headings=a["headings"],
                valid_mask=a["valid_mask"],
                length=float(a.get("length", 4.5)),
                width=float(a.get("width", 1.9)),
                is_focal=bool(a.get("is_focal", str(a["actor_id"]) == str(data["focal_actor_id"]))),
                yaw_rate=list(a["yaw_rate"]) if a.get("yaw_rate") is not None else None,
            )
            for a in data["actors"]
        ]
        lanes = [
            CarlaTraceLane(
                lane_id=str(ln["lane_id"]),
                centerline=ln["centerline"],
                left_boundary=ln.get("left_boundary"),
                right_boundary=ln.get("right_boundary"),
                is_intersection=bool(ln.get("is_intersection", False)),
                speed_limit_mps=float(ln.get("speed_limit_mps", 13.89)),
                predecessors=[str(p) for p in ln.get("predecessors", [])],
                successors=[str(s) for s in ln.get("successors", [])],
                left_neighbor_id=ln.get("left_neighbor_id"),
                right_neighbor_id=ln.get("right_neighbor_id"),
            )
            for ln in data.get("lanes", [])
        ]
        trace = cls(
            schema_version=str(data["schema_version"]),
            scenario_id=str(data["scenario_id"]),
            scenario_type=str(data["scenario_type"]),
            town_name=str(data["town_name"]),
            dt=float(data.get("dt", 0.1)),
            sampling_hz=float(data.get("sampling_hz", 10.0)),
            t_obs=int(data.get("t_obs", 50)),
            t_pred=int(data.get("t_pred", 60)),
            timestamps=list(data["timestamps"]),
            focal_actor_id=str(data["focal_actor_id"]),
            seed=int(data.get("seed", 42)),
            scenario_config=dict(data.get("scenario_config", {})),
            coordinate_system=str(data.get("coordinate_system", "right_handed_xy_meters")),
            units=str(data.get("units", "meters")),
            actors=actors,
            lanes=lanes,
        )
        trace.validate()
        return trace


def save_carla_trace(trace: CarlaTrace, path: str | Path) -> Path:
    """Atomically write a validated CarlaTrace to JSON using a .tmp file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(trace.to_dict(), indent=2)
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    tmp_path.write_text(payload, encoding="utf-8")
    os.replace(tmp_path, target)
    return target


def load_carla_trace(path: str | Path) -> CarlaTrace:
    """Load and validate a CarlaTrace JSON file."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"CARLA trace file not found: {target}")
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in CARLA trace {target}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in CARLA trace {target}")
    return CarlaTrace.from_dict(data)
