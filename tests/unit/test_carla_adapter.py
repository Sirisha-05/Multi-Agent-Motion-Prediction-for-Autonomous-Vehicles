"""Phase 6 unit tests for CARLA trace schema, map converter, adapter, visualizer, and eval guard.

All tests run completely offline without the ``carla`` package installed.
"""

from __future__ import annotations

import errno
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


class TestCarlaYawRateStandaloneRecorderAndPreprocess:
    def test_yaw_rate_schema_compatibility_and_validation(self, tmp_path: Path):
        trace = _make_sample_trace("yaw_test", n_actors=2)
        t_total = trace.t_obs + trace.t_pred
        trace.actors[0].yaw_rate = [0.05] * t_total
        # Actor 1 has unavailable yaw_rate represented explicitly as None (never fabricated)
        trace.actors[1].yaw_rate = [None] * t_total
        saved = save_carla_trace(trace, tmp_path / "trace_yaw.json")
        loaded = load_carla_trace(saved)
        assert loaded.actors[0].yaw_rate is not None and loaded.actors[0].yaw_rate[0] == pytest.approx(0.05)
        assert loaded.actors[1].yaw_rate is not None and loaded.actors[1].yaw_rate[0] is None

        # Non-finite yaw_rate must be rejected
        trace.actors[0].yaw_rate[3] = float("nan")
        with pytest.raises(ValueError, match="yaw_rate"):
            trace.validate()

    def _build_mock_carla(self, dead_after_step: int | None = None, tick_sleep: float = 0.0):
        import time as _time

        @dataclass
        class _Vec:
            x: float
            y: float
            z: float = 0.0

        @dataclass
        class _Rot:
            yaw: float = 0.0

        @dataclass
        class _TF:
            location: _Vec
            rotation: _Rot = None

            def __post_init__(self):
                if self.rotation is None:
                    self.rotation = _Rot()

        @dataclass
        class _BB:
            extent: _Vec

        class _MockActor:
            def __init__(self, aid: int, is_veh: bool):
                self.id = aid
                self._is_veh = is_veh
                self.bounding_box = _BB(_Vec(2.2, 0.95) if is_veh else _Vec(0.3, 0.3))
                self.is_alive = True
                self.destroyed = False
                self._step = 0

            def set_autopilot(self, enabled: bool, tm_port: int):
                pass

            def get_transform(self):
                self._step += 1
                return _TF(_Vec(self.id * 5.0 + self._step * 0.5, -2.0), _Rot(90.0))

            def get_velocity(self):
                return _Vec(5.0, -1.0)

            def get_angular_velocity(self):
                return _Vec(0.0, 0.0, 10.0)

            def destroy(self):
                self.destroyed = True

        class _MockCtrl:
            def __init__(self):
                self.started = False
                self.stopped = False
                self.destroyed = False

            def start(self):
                self.started = True

            def go_to_location(self, dest):
                pass

            def set_max_speed(self, spd: float):
                pass

            def stop(self):
                self.stopped = True

            def destroy(self):
                self.destroyed = True

        class _MockBP:
            def __init__(self, name: str):
                self.name = name

        class _MockBPLib:
            def filter(self, pat: str):
                return [_MockBP(pat)]

            def find(self, name: str):
                return _MockBP(name)

        class _MockWP:
            def __init__(self, x, y, road_id, lane_id):
                self.transform = _TF(_Vec(x, y))
                self.road_id = road_id
                self.lane_id = lane_id
                self.section_id = 0
                self.lane_width = 3.5
                self.is_junction = False
                self.speed_limit = 13.89

            def next(self, d):
                return []

            def get_left_lane(self):
                return None

            def get_right_lane(self):
                return None

        class _MockMap:
            def get_spawn_points(self):
                return [_TF(_Vec(i * 10.0, 0.0)) for i in range(5)]

            def get_topology(self):
                return [(_MockWP(0.0, 0.0, 1, -1), _MockWP(50.0, 0.0, 1, -1))]

        @dataclass
        class _Settings:
            synchronous_mode: bool = False
            fixed_delta_seconds: float | None = None
            no_rendering_mode: bool = False

        class _MockTM:
            def __init__(self):
                self.sync_calls = []

            def set_synchronous_mode(self, val: bool):
                self.sync_calls.append(val)

            def set_random_device_seed(self, seed: int):
                pass

            def get_port(self):
                return 8000

        class _MockWorld:
            def __init__(self):
                self.original = _Settings(False, None, False)
                self.applied = []
                self.actors = []
                self.ctrls = []
                self.ticks = 0
                self._map = _MockMap()

            def get_settings(self):
                return _Settings(self.original.synchronous_mode, self.original.fixed_delta_seconds, self.original.no_rendering_mode)

            def apply_settings(self, s):
                self.applied.append(_Settings(s.synchronous_mode, s.fixed_delta_seconds, s.no_rendering_mode))

            def get_blueprint_library(self):
                return _MockBPLib()

            def get_map(self):
                return self._map

            def get_random_location_from_navigation(self):
                return _Vec(1.0, 1.0)

            def try_spawn_actor(self, bp, tf, attach_to=None):
                if bp.name == "controller.ai.walker":
                    c = _MockCtrl()
                    self.ctrls.append(c)
                    return c
                a = _MockActor(len(self.actors) + 1, is_veh=("vehicle" in bp.name))
                self.actors.append(a)
                return a

            def tick(self):
                if tick_sleep > 0:
                    _time.sleep(tick_sleep)
                self.ticks += 1
                if dead_after_step is not None and self.ticks > dead_after_step and len(self.actors) > 1:
                    self.actors[1].is_alive = False

        world = _MockWorld()
        tm = _MockTM()

        class _MockClient:
            def __init__(self, host, port):
                self.timeout = None

            def set_timeout(self, t):
                self.timeout = t

            def load_world(self, town):
                return world

            def get_trafficmanager(self):
                return tm

        class _MockCarla:
            Client = _MockClient
            Transform = staticmethod(lambda loc=None: _TF(loc if loc is not None else _Vec(0.0, 0.0)))

        return _MockCarla, world, tm

    def test_standalone_recorder_buffering_cleanup_and_atomic_write(self, tmp_path: Path):
        from scripts.record_carla_traces import StandaloneRecorderConfig, record_single_scenario

        mock_carla, world, tm = self._build_mock_carla(dead_after_step=60)
        cfg = StandaloneRecorderConfig(
            town_name="Town01",
            num_vehicles=2,
            num_pedestrians=1,
            api_timeout_sec=45.0,
            record_timeout_sec=30.0,
            out_dir=tmp_path,
        )
        out_path = record_single_scenario(cfg, scenario_id="mock_town01", carla_mod=mock_carla)
        assert out_path.exists()
        assert not out_path.with_suffix(".json.tmp").exists()

        # Verify schema + yaw_rate + dead actor mask (no fabricated measurements)
        loaded = load_carla_trace(out_path)
        assert loaded.t_obs == 50 and loaded.t_pred == 60
        assert len(loaded.timestamps) == 110
        assert len(loaded.actors) == 3
        assert loaded.actors[0].yaw_rate is not None
        assert loaded.actors[0].yaw_rate[0] == pytest.approx(-np.deg2rad(10.0), abs=1e-5)
        assert loaded.actors[1].valid_mask[70] is False
        assert loaded.actors[1].yaw_rate[70] is None

        # Verify cleanup: actors destroyed, controllers stopped/destroyed, TM reset, original settings restored
        assert all(a.destroyed for a in world.actors)
        assert all(c.stopped and c.destroyed for c in world.ctrls)
        assert tm.sync_calls == [True, False]
        assert world.applied[-1].synchronous_mode is False

    def test_standalone_recorder_timeout_guards(self, tmp_path: Path):
        from scripts.record_carla_traces import StandaloneRecorderConfig, record_single_scenario

        bad_cfg = StandaloneRecorderConfig(api_timeout_sec=10.0, out_dir=tmp_path)
        with pytest.raises(ValueError, match="45.0"):
            bad_cfg.validate()

        mock_carla, world, tm = self._build_mock_carla(tick_sleep=0.05)
        cfg = StandaloneRecorderConfig(
            num_vehicles=1,
            num_pedestrians=0,
            api_timeout_sec=45.0,
            record_timeout_sec=0.01,
            out_dir=tmp_path,
        )
        with pytest.raises(TimeoutError, match="record_timeout_sec"):
            record_single_scenario(cfg, scenario_id="timeout_test", carla_mod=mock_carla)
        # Cleanup still ran on timeout
        assert all(a.destroyed for a in world.actors)
        assert tm.sync_calls[-1] is False

    def test_save_trace_atomic_refuses_overwrite(self, tmp_path: Path):
        """save_trace_atomic must raise FileExistsError and leave no .tmp if target exists."""
        from scripts.record_carla_traces import save_trace_atomic

        t_total = 110
        timestamps = [round(i * 0.1, 4) for i in range(t_total)]
        payload = {
            "schema_version": "1.0.0",
            "scenario_id": "overwrite_guard_test",
            "scenario_type": "mixed_traffic",
            "town_name": "Town01",
            "dt": 0.1,
            "sampling_hz": 10.0,
            "t_obs": 50,
            "t_pred": 60,
            "timestamps": timestamps,
            "focal_actor_id": "1",
            "seed": 42,
            "scenario_config": {},
            "coordinate_system": "right_handed_xy_meters",
            "units": "meters",
            "actors": [
                {
                    "actor_id": "1",
                    "actor_type": "vehicle",
                    "positions": [[float(i), 0.0] for i in range(t_total)],
                    "velocities": [[5.0, 0.0]] * t_total,
                    "headings": [0.0] * t_total,
                    "valid_mask": [True] * t_total,
                    "length": 4.5,
                    "width": 1.9,
                    "is_focal": True,
                }
            ],
            "lanes": [],
        }
        target = tmp_path / "trace_overwrite_guard_test.json"
        tmp_sentinel = target.with_suffix(".json.tmp")

        # First write: must succeed, no .tmp left behind
        out = save_trace_atomic(payload, target)
        assert out == target
        assert target.exists()
        assert not tmp_sentinel.exists(), ".tmp file must be removed after successful write"

        # Second write: must raise FileExistsError without touching the existing trace
        original_content = target.read_text(encoding="utf-8")
        with pytest.raises(FileExistsError, match="will not be overwritten"):
            save_trace_atomic(payload, target)

        # Existing file must be intact and .tmp must not remain
        assert target.read_text(encoding="utf-8") == original_content, "Existing trace was modified"
        assert not tmp_sentinel.exists(), ".tmp file left behind after FileExistsError"

    def test_preprocess_carla_traces_end_to_end_and_isolation(self, tmp_path: Path):
        from scripts.preprocess_carla import preprocess_carla_traces

        raw_dir = tmp_path / "raw_carla"
        out_dir = tmp_path / "proc_carla"
        save_carla_trace(_make_sample_trace("c1", n_actors=3), raw_dir / "trace_c1.json")

        with pytest.raises(ValueError, match="non-CARLA"):
            preprocess_carla_traces(Path("data/raw/argoverse2"), out_dir)

        npz_path = preprocess_carla_traces(raw_dir, out_dir, split_name="test")
        assert npz_path.exists()
        manifest = json.loads((out_dir / "test_manifest.json").read_text(encoding="utf-8"))
        assert len(manifest) == 1
        assert manifest[0]["source"] == "carla"
        assert manifest[0]["is_synthetic"] is False
        splits = json.loads((out_dir / "splits.json").read_text(encoding="utf-8"))
        assert splits["source"] == "carla"
        assert splits["counts"] == {"test": 1}


class TestSaveTraceAtomicPublish:
    """Unit tests for save_trace_atomic atomic no-overwrite publication behaviour."""

    @staticmethod
    def _minimal_payload() -> dict:
        """Return a minimal valid CarlaTrace payload dict (110 ticks, 1 actor)."""
        t_total = 110
        timestamps = [round(i * 0.1, 4) for i in range(t_total)]
        return {
            "schema_version": "1.0.0",
            "scenario_id": "atomic_pub_test",
            "scenario_type": "mixed_traffic",
            "town_name": "Town01",
            "dt": 0.1,
            "sampling_hz": 10.0,
            "t_obs": 50,
            "t_pred": 60,
            "timestamps": timestamps,
            "focal_actor_id": "1",
            "seed": 42,
            "scenario_config": {},
            "coordinate_system": "right_handed_xy_meters",
            "units": "meters",
            "actors": [
                {
                    "actor_id": "1",
                    "actor_type": "vehicle",
                    "positions": [[float(i), 0.0] for i in range(t_total)],
                    "velocities": [[5.0, 0.0]] * t_total,
                    "headings": [0.0] * t_total,
                    "valid_mask": [True] * t_total,
                    "length": 4.5,
                    "width": 1.9,
                    "is_focal": True,
                }
            ],
            "lanes": [],
        }

    def test_successful_hardlink_publication(self, tmp_path: Path):
        """Happy path: target published with complete data; no .tmp files remain."""
        from scripts.record_carla_traces import save_trace_atomic

        payload = self._minimal_payload()
        target = tmp_path / "trace_happy.json"

        out = save_trace_atomic(payload, target)

        assert out == target
        assert target.exists()
        assert list(tmp_path.glob("*.tmp")) == [], "stale .tmp after success"
        saved = json.loads(target.read_text(encoding="utf-8"))
        assert saved["scenario_id"] == "atomic_pub_test"
        assert len(saved["actors"]) == 1
        assert len(saved["timestamps"]) == 110

    def test_existing_target_refused_and_preserved(self, tmp_path: Path):
        """FileExistsError is raised; existing target is byte-for-byte unchanged."""
        from scripts.record_carla_traces import save_trace_atomic

        payload = self._minimal_payload()
        target = tmp_path / "trace_exists.json"

        save_trace_atomic(payload, target)
        original_bytes = target.read_bytes()

        payload2 = self._minimal_payload()
        payload2["scenario_id"] = "different_scenario"

        with pytest.raises(FileExistsError, match="will not be overwritten"):
            save_trace_atomic(payload2, target)

        assert target.read_bytes() == original_bytes, "existing trace was modified"
        assert list(tmp_path.glob("*.tmp")) == [], "stale .tmp after FileExistsError"

    def test_unique_tmp_cleanup_on_success_and_failure(self, tmp_path: Path):
        """No .tmp file remains in the output directory after success or FileExistsError."""
        from scripts.record_carla_traces import save_trace_atomic

        payload = self._minimal_payload()

        save_trace_atomic(payload, tmp_path / "trace_clean_a.json")
        assert list(tmp_path.glob("*.tmp")) == [], "stale .tmp after first success"

        with pytest.raises(FileExistsError):
            save_trace_atomic(payload, tmp_path / "trace_clean_a.json")
        assert list(tmp_path.glob("*.tmp")) == [], "stale .tmp after FileExistsError"

        save_trace_atomic(payload, tmp_path / "trace_clean_b.json")
        assert list(tmp_path.glob("*.tmp")) == [], "stale .tmp after second success"

    def test_fallback_on_hardlink_unsupported(self, tmp_path: Path, monkeypatch):
        """Falls back to O_CREAT|O_EXCL when os.link signals no hard-link FS support
        (winerror=1 / ERROR_INVALID_FUNCTION = FAT32; also covers ENOTSUP).
        Target is published correctly; overwrite is still refused via fallback path."""
        import os as _os
        from scripts.record_carla_traces import save_trace_atomic

        def _link_fat32(src: str, dst: str) -> None:
            exc = OSError("operation not supported by FAT32")
            exc.winerror = 1  # ERROR_INVALID_FUNCTION
            exc.errno = errno.EINVAL
            raise exc

        monkeypatch.setattr(_os, "link", _link_fat32)

        payload = self._minimal_payload()
        target = tmp_path / "trace_fallback.json"

        out = save_trace_atomic(payload, target)
        assert out == target and target.exists()
        assert list(tmp_path.glob("*.tmp")) == []

        # Fallback must still refuse to overwrite
        with pytest.raises(FileExistsError, match="will not be overwritten"):
            save_trace_atomic(payload, target)
        assert list(tmp_path.glob("*.tmp")) == []

    def test_permission_error_not_treated_as_fallback(self, tmp_path: Path, monkeypatch):
        """A PermissionError WITHOUT winerror=5 (e.g. a bare Python PermissionError, or one
        with an unrecognised winerror) propagates unchanged — fallback is NOT attempted.

        Note: a real Windows PermissionError from CreateHardLink carries winerror=5
        (ERROR_ACCESS_DENIED) and IS treated as 'hard links not available here' so the
        fallback is used.  This test verifies the orthogonal case: a PermissionError whose
        winerror attribute is absent (not set by the OS) must propagate without fallback,
        ensuring general permission errors are never silently swallowed.
        """
        import os as _os
        from scripts.record_carla_traces import save_trace_atomic

        def _link_permission_denied(src: str, dst: str) -> None:
            raise PermissionError("access denied (winerror=5)")

        monkeypatch.setattr(_os, "link", _link_permission_denied)

        payload = self._minimal_payload()
        target = tmp_path / "trace_permerr.json"

        with pytest.raises(PermissionError, match="access denied"):
            save_trace_atomic(payload, target)

        assert not target.exists(), "target must not be created when link raises PermissionError"
        assert list(tmp_path.glob("*.tmp")) == [], "stale .tmp after PermissionError"

    def test_unexpected_oserror_not_treated_as_fallback(self, tmp_path: Path, monkeypatch):
        """An arbitrary OSError (e.g. EIO) from os.link propagates without fallback;
        target is never created, no .tmp remains."""
        import os as _os
        from scripts.record_carla_traces import save_trace_atomic

        def _link_io_error(src: str, dst: str) -> None:
            raise OSError(errno.EIO, "I/O error reading directory")

        monkeypatch.setattr(_os, "link", _link_io_error)

        payload = self._minimal_payload()
        target = tmp_path / "trace_oserr.json"

        with pytest.raises(OSError, match="I/O error"):
            save_trace_atomic(payload, target)

        assert not target.exists(), "target must not be created on unexpected OSError"
        assert list(tmp_path.glob("*.tmp")) == []

    def test_cleanup_when_publication_fails(self, tmp_path: Path, monkeypatch):
        """When os.link signals no-hard-link support and os.replace subsequently fails:
        the unique .tmp is cleaned up and the empty O_CREAT|O_EXCL placeholder is removed."""
        import os as _os
        from scripts.record_carla_traces import save_trace_atomic

        def _link_unsupported(src: str, dst: str) -> None:
            exc = OSError("hard links not supported")
            exc.winerror = 1
            exc.errno = errno.EINVAL
            raise exc

        def _replace_fails(src: str, dst: str) -> None:
            raise OSError(errno.EIO, "disk error during replace")

        monkeypatch.setattr(_os, "link", _link_unsupported)
        monkeypatch.setattr(_os, "replace", _replace_fails)

        payload = self._minimal_payload()
        target = tmp_path / "trace_cleanfail.json"

        with pytest.raises(OSError, match="disk error"):
            save_trace_atomic(payload, target)

        assert list(tmp_path.glob("*.tmp")) == [], "unique .tmp not cleaned up after failure"
        assert not target.exists(), "empty O_CREAT|O_EXCL placeholder not removed after failure"
