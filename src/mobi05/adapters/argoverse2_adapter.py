"""MOBI-05 Argoverse 2 Motion Forecasting adapter.

Reads the Argoverse 2 Parquet-based scenario format and converts each scenario
into our canonical RawScene and CanonicalScene schemas.

Genuine AV2 scenario directory layout:
    {split_root}/{scenario_id}/scenario_{scenario_id}.parquet
    {split_root}/{scenario_id}/log_map_archive_{scenario_id}.json
    (also supports {scenario_id}/map/log_map_archive_*.json)

For the official ``test`` split (which stores timesteps 0..49 in scenario
Parquets), optional ``test_annotations_path`` (e.g.
``av2_mf_multi_test_annotations.parquet`` or ``av2_mf_focal_test_annotations.parquet``)
provides the 60-step future ground-truth trajectories (timesteps 50..109).

IMPORTANT: This adapter labels all scenes as source="argoverse2", is_synthetic=False.
Synthetic data must NEVER mix with Argoverse 2 data in the same DataLoader.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd

from mobi05.adapters.base import BaseSceneAdapter
from mobi05.adapters.vectorizer import TrajectoryVectorizer, VectorizerConfig
from mobi05.core.registry import ADAPTER_REGISTRY
from mobi05.core.schemas import (
    AgentTrack,
    AgentType,
    CanonicalScene,
    LaneSegment,
    RawScene,
    RoadNetwork,
)

# ---------------------------------------------------------------------------
# Category mapping (AV2 lowercase/uppercase object_type -> AgentType)
# ---------------------------------------------------------------------------

_AV2_CATEGORY_MAP: dict[str, AgentType] = {
    "VEHICLE": AgentType.VEHICLE,
    "PEDESTRIAN": AgentType.PEDESTRIAN,
    "MOTORCYCLIST": AgentType.CYCLIST,
    "CYCLIST": AgentType.CYCLIST,
    "BUS": AgentType.HEAVY_VEHICLE,
    "LARGE_VEHICLE": AgentType.HEAVY_VEHICLE,
    "TRUCK": AgentType.HEAVY_VEHICLE,
    "TRUCK_CAB": AgentType.HEAVY_VEHICLE,
    "VEHICULAR_TRAILER": AgentType.HEAVY_VEHICLE,
    "WHEELED_DEVICE": AgentType.CYCLIST,
    "WHEELCHAIR": AgentType.PEDESTRIAN,
    "STROLLER": AgentType.PEDESTRIAN,
    "RIDDEN_HORSE": AgentType.PEDESTRIAN,
    "DOG": AgentType.PEDESTRIAN,
    # Static / non-traffic objects -> PAD (skipped)
    "STATIC": AgentType.PAD,
    "BACKGROUND": AgentType.PAD,
    "CONSTRUCTION": AgentType.PAD,
    "RIDERLESS_BICYCLE": AgentType.PAD,
    "UNKNOWN": AgentType.PAD,
    "TRAFFIC_CONE": AgentType.PAD,
    "CONSTRUCTION_CONE": AgentType.PAD,
    "SIGN": AgentType.PAD,
    "BOLLARD": AgentType.PAD,
    "CONSTRUCTION_BARREL": AgentType.PAD,
    "STOP_SIGN": AgentType.PAD,
}


def _map_category(cat: str) -> AgentType:
    return _AV2_CATEGORY_MAP.get(str(cat).strip().upper(), AgentType.PAD)


def _parse_polyline(pts_raw: Any) -> np.ndarray | None:
    if not pts_raw:
        return None
    if isinstance(pts_raw[0], dict):
        return np.array([[p["x"], p["y"]] for p in pts_raw], dtype=np.float32)
    return np.asarray(pts_raw, dtype=np.float32)[:, :2]


# ---------------------------------------------------------------------------
# Map extraction helpers
# ---------------------------------------------------------------------------

def _extract_road_network(map_json_path: Path, log_id: str) -> RoadNetwork:
    """Parse AV2 vector map JSON and extract lane segments."""
    if not map_json_path.exists():
        return RoadNetwork(layout_name=f"av2_{log_id}", lanes={})

    with open(map_json_path, "r", encoding="utf-8") as f:
        map_data = json.load(f)

    lane_segments_raw = map_data.get("lane_segments", {})
    if isinstance(lane_segments_raw, list):
        lane_segments_raw = {str(seg.get("id", i)): seg for i, seg in enumerate(lane_segments_raw)}

    lanes_dict: dict[str, LaneSegment] = {}
    for lane_id, seg in lane_segments_raw.items():
        try:
            cl = _parse_polyline(seg.get("centerline", seg.get("lane_centerline", [])))
            if cl is None or len(cl) < 2:
                continue
            left_b = _parse_polyline(seg.get("left_lane_boundary"))
            right_b = _parse_polyline(seg.get("right_lane_boundary"))
            successors = [str(s) for s in (seg.get("successors") or [])]
            predecessors = [str(p) for p in (seg.get("predecessors") or [])]
            left_nb = seg.get("left_neighbor_id")
            right_nb = seg.get("right_neighbor_id")

            lanes_dict[str(lane_id)] = LaneSegment(
                lane_id=str(lane_id),
                centerline=cl,
                left_boundary=left_b,
                right_boundary=right_b,
                is_intersection=bool(seg.get("is_intersection", False)),
                predecessors=predecessors,
                successors=successors,
                left_neighbor_id=str(left_nb) if left_nb is not None else None,
                right_neighbor_id=str(right_nb) if right_nb is not None else None,
            )
        except Exception:
            continue

    return RoadNetwork(
        layout_name=f"av2_{log_id}",
        lanes=lanes_dict,
        metadata={"source": "argoverse2"},
    )


def _load_test_annotations(
    annotations_path: Path | None,
) -> dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]:
    """Load AV2 test future trajectory annotations indexed by (scenario_id, track_id)."""
    if annotations_path is None or not annotations_path.exists():
        return {}
    df = pd.read_parquet(annotations_path)
    lookup: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    for sid, tid, gx, gy in zip(
        df["scenario_id"].astype(str),
        df["track_id"].astype(str),
        df["gt_trajectory_x"],
        df["gt_trajectory_y"],
    ):
        lookup[(sid, tid)] = (
            np.asarray(gx, dtype=np.float32),
            np.asarray(gy, dtype=np.float32),
        )
    return lookup


# ---------------------------------------------------------------------------
# Argoverse 2 Adapter
# ---------------------------------------------------------------------------

@ADAPTER_REGISTRY.register("argoverse2")
@ADAPTER_REGISTRY.register("av2")
class Argoverse2Adapter(BaseSceneAdapter):
    """Load Argoverse 2 Motion Forecasting scenarios into CanonicalScene objects.

    Parameters
    ----------
    data_root : Path to the AV2 split directory (e.g. ``data/raw/argoverse2/train``)
    max_scenarios : Maximum number of scenarios to load (None = all)
    vectorizer_config : VectorizerConfig for normalisation; defaults to t_obs=50, t_pred=60
    official_split : Provenance label (e.g. ``"train"``, ``"val"``, ``"test"``)
    test_annotations_path : Optional path to ``av2_mf_multi_test_annotations.parquet``
                            or ``av2_mf_focal_test_annotations.parquet`` for official test futures.
    """

    source = "argoverse2"
    is_synthetic = False
    AV2_T_OBS = 50
    AV2_T_TOTAL = 110  # 50 obs + 60 pred at 10 Hz

    def __init__(
        self,
        data_root: str | Path,
        max_scenarios: int | None = None,
        vectorizer_config: VectorizerConfig | None = None,
        official_split: str | None = None,
        test_annotations_path: str | Path | None = None,
    ) -> None:
        self.data_root = Path(data_root)
        self.max_scenarios = max_scenarios
        cfg = vectorizer_config or VectorizerConfig(t_obs=50, t_pred=60)
        self.vectorizer = TrajectoryVectorizer(config=cfg)
        self.official_split = official_split or self.data_root.name
        self.test_annotations_path = Path(test_annotations_path) if test_annotations_path else None
        self._scenario_dirs: list[Path] | None = None
        self._test_ann_lookup: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] | None = None

    def _get_test_ann_lookup(self) -> dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]:
        if self._test_ann_lookup is None:
            self._test_ann_lookup = _load_test_annotations(self.test_annotations_path)
        return self._test_ann_lookup

    def _get_scenario_dirs(self) -> list[Path]:
        if self._scenario_dirs is not None:
            return self._scenario_dirs
        dirs: list[Path] = []
        for child in sorted(self.data_root.iterdir()):
            if child.is_dir() and any(child.glob("scenario_*.parquet")):
                dirs.append(child)
        if self.max_scenarios is not None:
            dirs = dirs[: self.max_scenarios]
        self._scenario_dirs = dirs
        return dirs

    def __len__(self) -> int:
        return len(self._get_scenario_dirs())

    def _find_map_json(self, scenario_dir: Path) -> Path | None:
        direct = sorted(scenario_dir.glob("log_map_archive_*.json"))
        if direct:
            return direct[0]
        nested = sorted((scenario_dir / "map").glob("log_map_archive_*.json")) if (scenario_dir / "map").exists() else []
        return nested[0] if nested else None

    def _load_one_raw(self, scenario_dir: Path) -> RawScene | None:
        """Parse a single AV2 scenario directory into a RawScene."""
        scenario_id = scenario_dir.name
        parquet_files = sorted(scenario_dir.glob("scenario_*.parquet"))
        if not parquet_files:
            return None

        try:
            df = pd.read_parquet(parquet_files[0])
        except Exception as exc:
            warnings.warn(f"[AV2] Failed to read {parquet_files[0]}: {exc}")
            return None

        required_cols = {"track_id", "object_type", "timestep", "position_x", "position_y"}
        missing = required_cols - set(df.columns)
        if missing:
            warnings.warn(f"[AV2] Scenario {scenario_id} missing columns: {missing}")
            return None

        if "focal_track_id" in df.columns:
            focal_id = str(df["focal_track_id"].iloc[0])
        else:
            obs_df = df[df["observed"] == True] if "observed" in df.columns else df  # noqa: E712
            at_obs_end = obs_df[obs_df["timestep"] == (self.AV2_T_OBS - 1)]
            if at_obs_end.empty:
                return None
            focal_id = str(at_obs_end["track_id"].iloc[0])

        ann_lookup = self._get_test_ann_lookup()
        t_total = self.AV2_T_TOTAL
        agents: list[AgentTrack] = []

        has_vx = "velocity_x" in df.columns
        has_vy = "velocity_y" in df.columns
        has_hdg = "heading" in df.columns

        for tid, group in df.groupby("track_id", sort=False):
            tid_str = str(tid)
            category = str(group["object_type"].iloc[0])
            agent_type = _map_category(category)
            if agent_type == AgentType.PAD and tid_str != focal_id:
                continue
            if agent_type == AgentType.PAD and tid_str == focal_id:
                agent_type = AgentType.VEHICLE

            steps = group["timestep"].to_numpy(dtype=np.int64)
            in_bounds = (steps >= 0) & (steps < t_total)
            steps = steps[in_bounds]
            if steps.size == 0:
                continue

            positions = np.zeros((t_total, 2), dtype=np.float32)
            velocities = np.zeros((t_total, 2), dtype=np.float32)
            headings = np.zeros(t_total, dtype=np.float32)
            valid_mask = np.zeros(t_total, dtype=bool)

            positions[steps, 0] = group["position_x"].to_numpy(dtype=np.float32)[in_bounds]
            positions[steps, 1] = group["position_y"].to_numpy(dtype=np.float32)[in_bounds]
            if has_vx:
                velocities[steps, 0] = np.nan_to_num(group["velocity_x"].to_numpy(dtype=np.float32)[in_bounds], nan=0.0)
            if has_vy:
                velocities[steps, 1] = np.nan_to_num(group["velocity_y"].to_numpy(dtype=np.float32)[in_bounds], nan=0.0)
            if has_hdg:
                headings[steps] = np.nan_to_num(group["heading"].to_numpy(dtype=np.float32)[in_bounds], nan=0.0)
            valid_mask[steps] = True

            # Inject official test future annotations for timesteps 50..109 if present
            if ann_lookup:
                fut = ann_lookup.get((scenario_id, tid_str))
                if fut is not None:
                    gx, gy = fut
                    n_fut = min(len(gx), t_total - self.AV2_T_OBS)
                    positions[self.AV2_T_OBS:self.AV2_T_OBS + n_fut, 0] = gx[:n_fut]
                    positions[self.AV2_T_OBS:self.AV2_T_OBS + n_fut, 1] = gy[:n_fut]
                    valid_mask[self.AV2_T_OBS:self.AV2_T_OBS + n_fut] = True

            agents.append(AgentTrack(
                agent_id=tid_str,
                agent_type=agent_type,
                positions=positions,
                velocities=velocities,
                headings=headings,
                valid_mask=valid_mask,
                is_focal=(tid_str == focal_id),
            ))

        if not agents or not any(a.is_focal for a in agents):
            warnings.warn(f"[AV2] No focal agent found in {scenario_id}")
            return None

        map_json = self._find_map_json(scenario_dir)
        road_network = (
            _extract_road_network(map_json, scenario_id)
            if map_json is not None
            else RoadNetwork(layout_name=f"av2_{scenario_id}", lanes={})
        )
        city = str(df["city"].iloc[0]) if "city" in df.columns else "unknown"

        return RawScene(
            scene_id=f"av2_{scenario_id}",
            source="argoverse2",
            is_synthetic=False,
            dt=0.1,
            t_obs=self.AV2_T_OBS,
            t_pred=self.AV2_T_TOTAL - self.AV2_T_OBS,
            focal_agent_id=focal_id,
            road_network=road_network,
            agents=agents,
            scenario_tags=["argoverse2", f"av2_{self.official_split}", f"city_{city}"],
            metadata={
                "scenario_id": scenario_id,
                "log_id": scenario_id,
                "official_split": self.official_split,
                "city": city,
                "parquet": str(parquet_files[0]),
            },
        )

    def load_raw_scenes(self) -> list[RawScene]:
        """Load all discovered scenarios as RawScene objects."""
        raw_scenes: list[RawScene] = []
        for d in self._get_scenario_dirs():
            raw = self._load_one_raw(d)
            if raw is not None:
                raw_scenes.append(raw)
        return raw_scenes

    def load_canonical_scenes(self) -> list[CanonicalScene]:
        """Load and vectorize all scenarios into CanonicalScene objects."""
        canonical: list[CanonicalScene] = []
        for scene in self.iter_canonical_scenes():
            canonical.append(scene)
        return canonical

    def iter_canonical_scenes(self) -> Iterator[CanonicalScene]:
        """Iterate over canonical scenes one at a time (memory-efficient)."""
        for d in self._get_scenario_dirs():
            raw = self._load_one_raw(d)
            if raw is None:
                continue
            try:
                yield self.vectorizer.vectorize(raw)
            except Exception as exc:
                warnings.warn(f"[AV2] Vectorization failed for {raw.scene_id}: {exc}")
