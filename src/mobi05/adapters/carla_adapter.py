"""MOBI-05 CARLA Simulator adapter (offline trace replay + live availability hook).

Loads versioned offline CARLA traces from ``data/raw/carla_traces/`` and
converts them into MOBI-05 ``RawScene`` and ``CanonicalScene`` objects using
``TrajectoryVectorizer``.

Strict data separation:
  - ``source = "carla"``
  - ``is_synthetic = False`` (simulator domain, kept separate from both
    ``"synthetic"`` Studio scenes and ``"argoverse2"`` real-world logs).
"""

from __future__ import annotations

import importlib
import warnings
from pathlib import Path
from typing import Any

import numpy as np

from mobi05.adapters.base import BaseSceneAdapter
from mobi05.adapters.carla_trace import CarlaTrace, load_carla_trace
from mobi05.adapters.vectorizer import TrajectoryVectorizer, VectorizerConfig
from mobi05.core.registry import ADAPTER_REGISTRY
from mobi05.core.schemas import (
    AgentTrack,
    AgentType,
    CanonicalScene,
    LaneMarkingType,
    LaneSegment,
    RawScene,
    RoadNetwork,
)

_CARLA_TYPE_MAP: dict[str, AgentType] = {
    "vehicle": AgentType.VEHICLE,
    "car": AgentType.VEHICLE,
    "pedestrian": AgentType.PEDESTRIAN,
    "walker": AgentType.PEDESTRIAN,
    "cyclist": AgentType.CYCLIST,
    "bicycle": AgentType.CYCLIST,
    "motorcycle": AgentType.CYCLIST,
    "heavy_vehicle": AgentType.HEAVY_VEHICLE,
    "truck": AgentType.HEAVY_VEHICLE,
    "bus": AgentType.HEAVY_VEHICLE,
}


def is_carla_available() -> bool:
    """Return True if the 'carla' Python package is importable."""
    try:
        importlib.import_module("carla")
        return True
    except ImportError:
        return False


def _trace_to_road_network(trace: CarlaTrace) -> RoadNetwork:
    lanes: dict[str, LaneSegment] = {}
    for ln in trace.lanes:
        cl = np.asarray(ln.centerline, dtype=np.float32)
        if cl.ndim != 2 or len(cl) < 2:
            continue
        lb = np.asarray(ln.left_boundary, dtype=np.float32) if ln.left_boundary else None
        rb = np.asarray(ln.right_boundary, dtype=np.float32) if ln.right_boundary else None
        lanes[ln.lane_id] = LaneSegment(
            lane_id=ln.lane_id,
            centerline=cl,
            left_boundary=lb,
            right_boundary=rb,
            left_marking=LaneMarkingType.DASHED_WHITE,
            right_marking=LaneMarkingType.DASHED_WHITE,
            is_intersection=ln.is_intersection,
            speed_limit_mps=ln.speed_limit_mps,
            predecessors=list(ln.predecessors),
            successors=list(ln.successors),
            left_neighbor_id=ln.left_neighbor_id,
            right_neighbor_id=ln.right_neighbor_id,
        )
    return RoadNetwork(
        layout_name=f"carla_{trace.town_name}",
        lanes=lanes,
        metadata={"source": "carla", "town_name": trace.town_name},
    )


def _trace_to_raw_scene(trace: CarlaTrace, trace_path: Path | None = None) -> RawScene:
    trace.validate()
    road_network = _trace_to_road_network(trace)

    agents: list[AgentTrack] = []
    for actor in trace.actors:
        atype = _CARLA_TYPE_MAP.get(actor.actor_type.strip().lower(), AgentType.VEHICLE)
        pos = np.asarray(actor.positions, dtype=np.float32)
        vel = np.asarray(actor.velocities, dtype=np.float32)
        hdg = np.asarray(actor.headings, dtype=np.float32)
        vm = np.asarray(actor.valid_mask, dtype=bool)
        # Zero-out invalid frames safely while preserving valid_mask
        pos = np.where(vm[:, None], pos, 0.0).astype(np.float32)
        vel = np.where(vm[:, None], vel, 0.0).astype(np.float32)
        hdg = np.where(vm, hdg, 0.0).astype(np.float32)

        agents.append(
            AgentTrack(
                agent_id=actor.actor_id,
                agent_type=atype,
                positions=pos,
                velocities=vel,
                headings=hdg,
                valid_mask=vm,
                length=actor.length,
                width=actor.width,
                is_focal=(actor.actor_id == trace.focal_actor_id),
            )
        )

    return RawScene(
        scene_id=f"carla_{trace.scenario_id}",
        source="carla",
        is_synthetic=False,
        dt=trace.dt,
        t_obs=trace.t_obs,
        t_pred=trace.t_pred,
        focal_agent_id=trace.focal_actor_id,
        road_network=road_network,
        agents=agents,
        scenario_tags=["carla", trace.scenario_type, f"town_{trace.town_name}"],
        metadata={
            "source": "carla",
            "scenario_id": trace.scenario_id,
            "scenario_type": trace.scenario_type,
            "town_name": trace.town_name,
            "seed": trace.seed,
            "schema_version": trace.schema_version,
            "coordinate_system": trace.coordinate_system,
            "trace_path": str(trace_path) if trace_path else None,
        },
    )


@ADAPTER_REGISTRY.register("carla")
class CarlaAdapter(BaseSceneAdapter):
    """Adapter for CARLA simulator traces (offline replay + live server check).

    Parameters
    ----------
    trace_dir : Directory containing offline CARLA trace JSON files
    max_scenarios : Optional cap on number of traces to load
    vectorizer_config : VectorizerConfig (defaults to t_obs=50, t_pred=60)
    """

    source = "carla"
    is_synthetic = False

    def __init__(
        self,
        trace_dir: str | Path = "data/raw/carla_traces",
        max_scenarios: int | None = None,
        vectorizer_config: VectorizerConfig | None = None,
        host: str = "localhost",
        port: int = 2000,
        map_name: str = "Town01",
        **kwargs: Any,
    ) -> None:
        self.trace_dir = Path(trace_dir)
        self.max_scenarios = max_scenarios
        self.host = host
        self.port = port
        self.map_name = map_name
        cfg = vectorizer_config or VectorizerConfig(t_obs=50, t_pred=60)
        self.vectorizer = TrajectoryVectorizer(config=cfg)

    def _discover_trace_files(self) -> list[Path]:
        if not self.trace_dir.exists():
            raise FileNotFoundError(
                f"CARLA trace directory not found: {self.trace_dir}\n"
                "Record offline traces via CarlaScenarioRecorder or stage trace_*.json files."
            )
        files = sorted(self.trace_dir.glob("*.json"))
        if not files:
            raise FileNotFoundError(
                f"No CARLA trace JSON files found in: {self.trace_dir}"
            )
        if self.max_scenarios is not None:
            files = files[: self.max_scenarios]
        return files

    def load_raw_scenes(self, **kwargs: Any) -> list[RawScene]:
        """Load and validate offline CARLA traces into RawScene objects."""
        files = self._discover_trace_files()
        scenes: list[RawScene] = []
        for path in files:
            trace = load_carla_trace(path)
            scenes.append(_trace_to_raw_scene(trace, trace_path=path))
        return scenes

    def load_canonical_scenes(self, **kwargs: Any) -> list[CanonicalScene]:
        """Load offline CARLA traces and vectorize into CanonicalScene objects."""
        raw_scenes = self.load_raw_scenes(**kwargs)
        canonical: list[CanonicalScene] = []
        for raw in raw_scenes:
            try:
                canonical.append(self.vectorizer.vectorize(raw))
            except Exception as exc:
                warnings.warn(f"[CARLA] Vectorization failed for {raw.scene_id}: {exc}")
        return canonical
