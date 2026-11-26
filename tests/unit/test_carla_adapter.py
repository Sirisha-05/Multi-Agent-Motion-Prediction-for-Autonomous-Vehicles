"""Phase 6 unit tests for CARLA trace schema, map converter, adapter, visualizer, and eval guard.

All tests run completely offline without the ``carla`` package installed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch

from mobi05.adapters.carla_adapter import CarlaAdapter, is_carla_available
from mobi05.adapters.carla_map import convert_carla_map_to_road_network
from mobi05.adapters.carla_recorder import CarlaRecorderConfig, CarlaScenarioRecorder
from mobi05.adapters.carla_trace import (
    CARLA_TRACE_SCHEMA_VERSION,
    CarlaTrace,
    CarlaTraceActor,
    CarlaTraceLane,
    load_carla_trace,
    save_carla_trace,
)
from mobi05.adapters.carla_visualizer import prediction_to_world_trajectories
from mobi05.core.registry import ADAPTER_REGISTRY
from mobi05.core.schemas import AgentType, PredictionOutput


def _make_sample_trace(
    scenario_id: str = "town01_test_01",
    n_actors: int = 3,
    missing_obs_on_actor1: bool = False,
) -> CarlaTrace:
    t_obs, t_pred = 50, 60
    t_total = t_obs + t_pred
    ts = [round(i * 0.1, 4) for i in range(t_total)]

    actors: list[CarlaTraceActor] = []
    for idx in range(n_actors):
        vx = 5.0 + idx
        pos = [[float(idx * 10.0 + vx * t), float(idx * 3.5)] for t in ts]
        vel = [[float(vx), 0.0] for _ in ts]
        hdg = [0.0 for _ in ts]
        vm = [True for _ in ts]
        if missing_obs_on_actor1 and idx == 1:
            for k in range(5, 15):
                vm[k] = False
                pos[k] = [float("nan"), float("nan")]  # masked invalid frames
        actors.append(
            CarlaTraceActor(
                actor_id=f"actor_{idx}",
                actor_type="pedestrian" if idx == 2 else "vehicle",
                positions=pos,
                velocities=vel,
                headings=hdg,
                valid_mask=vm,
                length=0.6 if idx == 2 else 4.5,
                width=0.6 if idx == 2 else 1.9,
                is_focal=(idx == 0),
            )
        )

    lanes = [
        CarlaTraceLane(
            lane_id="lane_0",
            centerline=[[0.0, 0.0], [50.0, 0.0], [100.0, 0.0]],
            left_boundary=[[0.0, 1.75], [50.0, 1.75], [100.0, 1.75]],
            right_boundary=[[0.0, -1.75], [50.0, -1.75], [100.0, -1.75]],
            is_intersection=False,
            speed_limit_mps=13.89,
            successors=["lane_1"],
        ),
        CarlaTraceLane(
            lane_id="lane_1",
            centerline=[[100.0, 0.0], [150.0, 0.0]],
            predecessors=["lane_0"],
        ),
    ]
    return CarlaTrace(
        scenario_id=scenario_id,
        scenario_type="straight_driving",
        town_name="Town01",
        timestamps=ts,
        focal_actor_id="actor_0",
        actors=actors,
        lanes=lanes,
        seed=42,
    )


class TestCarlaTraceSchemaAndIO:
    def test_atomic_save_and_load_roundtrip(self, tmp_path: Path):
        trace = _make_sample_trace()
        out_path = tmp_path / "trace_01.json"
        saved = save_carla_trace(trace, out_path)
        assert saved.exists()
        assert not saved.with_suffix(".json.tmp").exists()
        loaded = load_carla_trace(saved)
        assert loaded.schema_version == CARLA_TRACE_SCHEMA_VERSION
        assert loaded.scenario_id == "town01_test_01"
        assert loaded.town_name == "Town01"
        assert len(loaded.actors) == 3

    def test_invalid_timestamps_rejected(self):
        trace = _make_sample_trace()
        trace.timestamps[10] = trace.timestamps[9]  # non-increasing
        with pytest.raises(ValueError, match="strictly increasing"):
            trace.validate()

    def test_missing_and_malformed_files_raise(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError):
            load_carla_trace(tmp_path / "does_not_exist.json")

        bad_json = tmp_path / "bad.json"
        bad_json.write_text("{not valid json", encoding="utf-8")
        with pytest.raises(ValueError, match="Invalid JSON"):
            load_carla_trace(bad_json)

        missing_keys = tmp_path / "incomplete.json"
        missing_keys.write_text(json.dumps({"schema_version": "1.0.0"}), encoding="utf-8")
        with pytest.raises(ValueError, match="missing keys"):
            load_carla_trace(missing_keys)


class TestCarlaAdapter:
    def test_load_variable_agents_and_missing_observations(self, tmp_path: Path):
        save_carla_trace(_make_sample_trace("s1", n_actors=2), tmp_path / "trace_s1.json")
        save_carla_trace(_make_sample_trace("s2", n_actors=5, missing_obs_on_actor1=True), tmp_path / "trace_s2.json")

        adapter = CarlaAdapter(trace_dir=tmp_path)
        raw_scenes = adapter.load_raw_scenes()
        assert len(raw_scenes) == 2
        assert len(raw_scenes[0].agents) == 2
        assert len(raw_scenes[1].agents) == 5
        for raw in raw_scenes:
            assert raw.source == "carla"
            assert raw.is_synthetic is False
            assert raw.t_obs == 50 and raw.t_pred == 60

        canonical = adapter.load_canonical_scenes()
        assert len(canonical) == 2
        for sc in canonical:
            assert sc.source == "carla"
            assert sc.is_synthetic is False
            assert sc.agent_hist.shape == (32, 50, 9)
            assert sc.agent_future.shape == (32, 60, 2)
            assert np.isfinite(sc.agent_hist[sc.agent_hist_mask]).all()
            assert sc.lane_mask.any()

    def test_source_separation_and_registry(self, tmp_path: Path):
        assert "carla" in ADAPTER_REGISTRY.names()
        adapter = CarlaAdapter(trace_dir=tmp_path / "missing_dir")
        assert adapter.source == "carla"
        assert adapter.is_synthetic is False
        with pytest.raises(FileNotFoundError):
            adapter.load_raw_scenes()


class TestCarlaMapConverter:
    def test_mocked_carla_map_topology_conversion(self):
        @dataclass
        class _Loc:
            x: float
            y: float
            z: float = 0.0

        @dataclass
        class _TF:
            location: _Loc

        class _MockWP:
            def __init__(self, x, y, road_id, lane_id, next_wp=None, is_junction=False):
                self.transform = _TF(_Loc(x, y))
                self.road_id = road_id
                self.lane_id = lane_id
                self.section_id = 0
                self.lane_width = 3.5
                self.is_junction = is_junction
                self.speed_limit = 13.89
                self._next = next_wp

            def next(self, dist):
                return [self._next] if self._next is not None else []

            def get_left_lane(self):
                return None

            def get_right_lane(self):
                return None

        wp0_end = _MockWP(20.0, -5.0, road_id=2, lane_id=-1, is_junction=False)
        wp0_mid = _MockWP(10.0, -5.0, road_id=1, lane_id=-1, next_wp=wp0_end)
        wp0_start = _MockWP(0.0, -5.0, road_id=1, lane_id=-1, next_wp=wp0_mid)
        wp1_end = _MockWP(40.0, -5.0, road_id=3, lane_id=-1, is_junction=True)

        class _MockMap:
            def get_topology(self):
                return [(wp0_start, wp0_end), (wp0_end, wp1_end)]

        net = convert_carla_map_to_road_network(_MockMap(), town_name="Town03", convert_lh_to_rh=True)
        assert net.layout_name == "carla_Town03"
        assert len(net.lanes) == 2
        lane_ids = list(net.lanes.keys())
        # Left-handed y=-5.0 converted to right-handed y=+5.0
        assert net.lanes[lane_ids[0]].centerline[0, 1] == pytest.approx(5.0)
        assert net.lanes[lane_ids[0]].left_boundary is not None
        assert lane_ids[1] in net.lanes[lane_ids[0]].successors
        assert lane_ids[0] in net.lanes[lane_ids[1]].predecessors


class TestCarlaOptionalDependencyAndVisualizer:
    def test_optional_carla_behavior(self):
        assert is_carla_available() is False
        rec = CarlaScenarioRecorder(CarlaRecorderConfig(town_name="Town01"))
        with pytest.raises(ImportError, match="carla"):
            rec.record_scenario()

    def test_prediction_to_world_trajectories(self):
        traj = torch.zeros((1, 2, 6, 60, 2), dtype=torch.float32)
        traj[0, 0, 0, :, 0] = 10.0  # +10m forward in focal frame
        probs = torch.full((1, 2, 6), 1.0 / 6.0)
        out = PredictionOutput(trajectories=traj, mode_probs=probs)

        # Rotate focal frame by 90 deg (pi/2): +10m local x -> +10m world y
        vis = prediction_to_world_trajectories(
            out,
            origin_xy=np.array([5.0, 2.0], dtype=np.float32),
            origin_yaw=float(np.pi / 2.0),
            batch_idx=0,
            agent_idx=0,
        )
        assert vis["modes_world"].shape == (6, 60, 2)
        assert vis["modes_world"][0, 0, 0] == pytest.approx(5.0, abs=1e-4)
        assert vis["modes_world"][0, 0, 1] == pytest.approx(12.0, abs=1e-4)

    def test_carla_eval_rejects_av2_or_synthetic_paths(self, tmp_path: Path):
        from scripts.run_carla_eval import _assert_carla_dataset_only
        with pytest.raises(ValueError, match="non-CARLA"):
            _assert_carla_dataset_only(Path("data/processed/argoverse2"), "test")
        with pytest.raises(ValueError, match="non-CARLA"):
            _assert_carla_dataset_only(Path("data/processed/synthetic_smoke"), "test")
        with pytest.raises(FileNotFoundError):
            _assert_carla_dataset_only(tmp_path / "carla_empty", "test")

        # Directory named carla_* with NPZ but missing manifest must be rejected
        carla_dir = tmp_path / "carla_valid_name"
        carla_dir.mkdir()
        (carla_dir / "test.npz").write_bytes(b"dummy")
        with pytest.raises(FileNotFoundError, match="manifest"):
            _assert_carla_dataset_only(carla_dir, "test")

        # Non-CARLA source inside manifest must be rejected
        (carla_dir / "test_manifest.json").write_text(
            json.dumps([{"scene_id": "s0", "source": "argoverse2", "is_synthetic": False}]),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="carla"):
            _assert_carla_dataset_only(carla_dir, "test")

        # Valid CARLA manifest passes
        (carla_dir / "test_manifest.json").write_text(
            json.dumps([{"scene_id": "carla_0", "source": "carla", "is_synthetic": False}]),
            encoding="utf-8",
        )
        assert _assert_carla_dataset_only(carla_dir, "test") == carla_dir / "test.npz"
