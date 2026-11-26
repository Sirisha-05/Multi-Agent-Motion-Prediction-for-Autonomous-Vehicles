"""Phase 1 unit tests: configs, SE(2) geometry, schemas, device/CUDA, and registry."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from mobi05.core import (
    MODEL_REGISTRY,
    AgentType,
    PredictionOutput,
    SceneBatch,
    VRAMMonitor,
    focal_to_world_points,
    get_gpu_memory_info,
    load_experiment_config,
    min_distance_point_to_polyline,
    resample_polyline,
    resolve_device,
    seed_everything,
    world_to_focal_headings,
    world_to_focal_points,
    world_to_focal_vectors,
    wrap_angle,
)


def test_separate_dataset_configs_load_cleanly() -> None:
    syn = load_experiment_config(dataset_config="configs/dataset/synthetic.yaml", model_config="configs/model/transformer.yaml")
    av2 = load_experiment_config(dataset_config="configs/dataset/argoverse2.yaml", model_config="configs/model/lstm.yaml")
    carla = load_experiment_config(dataset_config="configs/dataset/carla.yaml", model_config="configs/model/cv.yaml")

    assert syn["dataset"]["source"] == "synthetic"
    assert syn["dataset"]["is_synthetic"] is True
    assert av2["dataset"]["source"] == "argoverse2"
    assert av2["dataset"]["is_synthetic"] is False
    assert carla["dataset"]["source"] == "carla"
    assert carla["dataset"]["synchronous_mode"] is True
    assert syn["horizon"]["t_obs"] == 50
    assert syn["horizon"]["t_pred"] == 60
    assert syn["horizon"]["num_modes"] == 6


def test_se2_world_focal_roundtrip_and_vectors() -> None:
    origin_xy = np.array([123.4, -56.7], dtype=np.float32)
    origin_yaw = float(np.deg2rad(37.5))
    world_pts = np.array([[123.4, -56.7], [133.4, -56.7], [120.0, -40.0]], dtype=np.float32)

    local_pts = world_to_focal_points(world_pts, origin_xy, origin_yaw)
    assert np.allclose(local_pts[0], np.zeros(2), atol=1e-5)

    recovered = focal_to_world_points(local_pts, origin_xy, origin_yaw)
    assert np.allclose(recovered, world_pts, atol=1e-4)

    vel_world = np.array([[np.cos(origin_yaw) * 10.0, np.sin(origin_yaw) * 10.0]], dtype=np.float32)
    vel_local = world_to_focal_vectors(vel_world, origin_yaw)
    assert np.allclose(vel_local, [[10.0, 0.0]], atol=1e-5)

    rel_yaw = world_to_focal_headings(origin_yaw + np.pi / 2.0, origin_yaw)
    assert np.isclose(rel_yaw, np.pi / 2.0, atol=1e-5)
    assert np.isclose(wrap_angle(3.0 * np.pi), -np.pi, atol=1e-5)


def test_polyline_resample_and_distance() -> None:
    line = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]], dtype=np.float32)
    resampled = resample_polyline(line, 5)
    assert resampled.shape == (5, 2)
    assert np.allclose(resampled[0], [0.0, 0.0], atol=1e-5)
    assert np.allclose(resampled[2], [10.0, 0.0], atol=1e-5)
    assert np.allclose(resampled[-1], [10.0, 10.0], atol=1e-5)

    dist = min_distance_point_to_polyline(np.array([5.0, 3.0]), line)
    assert np.isclose(dist, 3.0, atol=1e-5)


def test_scene_batch_and_prediction_validation(
    sample_scene_batch: SceneBatch,
    sample_prediction_output: PredictionOutput,
) -> None:
    sample_scene_batch.validate()
    sample_prediction_output.validate()
    assert int(AgentType.VEHICLE) == 1

    bad_probs = PredictionOutput(
        trajectories=sample_prediction_output.trajectories,
        mode_probs=torch.ones_like(sample_prediction_output.mode_probs),
        uncertainty=sample_prediction_output.uncertainty,
    )
    with pytest.raises(ValueError, match="mode_probs"):
        bad_probs.validate()


def test_device_seeding_and_cuda_transfer(sample_scene_batch: SceneBatch) -> None:
    seed_everything(42)
    a = torch.randn(4, 4)
    seed_everything(42)
    b = torch.randn(4, 4)
    assert torch.equal(a, b)

    cpu_batch = sample_scene_batch.to("cpu")
    assert cpu_batch.agent_hist.device.type == "cpu"

    if torch.cuda.is_available():
        device = resolve_device("cuda")
        gpu_batch = sample_scene_batch.to(device)
        assert gpu_batch.agent_hist.device.type == "cuda"
        info = get_gpu_memory_info(device)
        assert info.available is True
        assert info.total_mb > 3000.0
        monitor = VRAMMonitor(device, budget_mb=3500.0)
        monitor.reset()
        assert monitor.within_budget() is True


def test_registry_register_and_build() -> None:
    @MODEL_REGISTRY.register("dummy_test_model_phase1")
    class _Dummy:
        def __init__(self, width: int = 8) -> None:
            self.width = width

    inst = MODEL_REGISTRY.build("dummy_test_model_phase1", width=16)
    assert inst.width == 16
    assert "dummy_test_model_phase1" in MODEL_REGISTRY.names()
