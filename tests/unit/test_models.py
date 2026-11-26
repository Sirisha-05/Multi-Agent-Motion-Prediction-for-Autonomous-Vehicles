"""Stage 1 Phase 3 tests: all 3 models, shapes, CPU/CUDA, stability, and gradients."""

from __future__ import annotations

import pytest
import torch

from mobi05.core.config import load_experiment_config
from mobi05.core.registry import MODEL_REGISTRY
from mobi05.core.schemas import SceneBatch
from mobi05.models import (
    ConstantVelocityPredictor,
    InteractionTransformerPredictor,
    SocialLSTMPredictor,
)


def _build_all_models(device: torch.device) -> list[torch.nn.Module]:
    cv_cfg = load_experiment_config(model_config="configs/model/cv.yaml")
    lstm_cfg = load_experiment_config(model_config="configs/model/lstm.yaml")
    tf_cfg = load_experiment_config(model_config="configs/model/transformer.yaml")
    return [
        ConstantVelocityPredictor.from_config(cv_cfg).to(device),
        SocialLSTMPredictor.from_config(lstm_cfg).to(device),
        InteractionTransformerPredictor.from_config(tf_cfg).to(device),
    ]


def test_models_registered_and_forward_shapes_cpu(sample_scene_batch: SceneBatch) -> None:
    assert {"cv", "social_lstm", "interaction_transformer"}.issubset(set(MODEL_REGISTRY.names()))
    batch = sample_scene_batch.to("cpu")
    b, a, _, _ = batch.agent_hist.shape
    t_pred = batch.agent_future.shape[2]

    for model in _build_all_models(torch.device("cpu")):
        out = model.predict(batch)
        out.validate()
        assert out.trajectories.shape == (b, a, 6, t_pred, 2)
        assert out.mode_probs.shape == (b, a, 6)
        assert out.valid_mask is not None and out.valid_mask.shape == (b, a, t_pred)
        assert out.uncertainty is not None and out.uncertainty.shape == (b, a, 6, t_pred, 3)

        focal_out = out.focal_view(batch.focal_index)
        assert focal_out.trajectories.shape == (b, 1, 6, t_pred, 2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_models_cuda_execution_and_amp_stability(sample_scene_batch: SceneBatch) -> None:
    device = torch.device("cuda")
    batch = sample_scene_batch.to(device)
    for model in _build_all_models(device):
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = model(batch)
        out.validate()
        assert out.trajectories.device.type == "cuda"


def test_edge_cases_single_timestep_no_lanes_and_zero_neighbors(sample_scene_batch: SceneBatch) -> None:
    # Only 1 agent active with 1 valid timestep, zero valid lanes
    batch = SceneBatch(
        agent_hist=sample_scene_batch.agent_hist[:, :1, :, :].clone(),
        agent_type=sample_scene_batch.agent_type[:, :1].clone(),
        agent_hist_mask=torch.zeros((2, 1, 50), dtype=torch.bool),
        agent_future=sample_scene_batch.agent_future[:, :1, :, :].clone(),
        agent_future_mask=torch.ones((2, 1, 60), dtype=torch.bool),
        focal_index=torch.zeros(2, dtype=torch.long),
        lane_polylines=torch.zeros((2, 4, 10, 8), dtype=torch.float32),
        lane_mask=torch.zeros((2, 4, 10), dtype=torch.bool),
        lane_center=torch.zeros((2, 4, 2), dtype=torch.float32),
        lane_heading=torch.zeros((2, 4), dtype=torch.float32),
    )
    batch.agent_hist_mask[:, 0, 10] = True
    for model in _build_all_models(torch.device("cpu")):
        out = model(batch)
        out.validate()


def test_backpropagation_gradients_flow_all_trainable_models(sample_scene_batch: SceneBatch) -> None:
    batch = sample_scene_batch.to("cpu")
    for cls, cfg_path in [
        (SocialLSTMPredictor, "configs/model/lstm.yaml"),
        (InteractionTransformerPredictor, "configs/model/transformer.yaml"),
    ]:
        model = cls.from_config(load_experiment_config(model_config=cfg_path))
        model.train()
        out = model(batch)
        loss = out.trajectories.pow(2).mean() + (out.mode_probs * torch.log(out.mode_probs.clamp(min=1e-6))).mean()
        loss = loss + out.uncertainty.pow(2).mean()
        loss.backward()

        params = [p for p in model.parameters() if p.requires_grad]
        assert len(params) > 0
        for p in params:
            assert p.grad is not None
            assert torch.isfinite(p.grad).all()
