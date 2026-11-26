"""Shared pytest fixtures for MOBI-05 unit and integration tests."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from mobi05.core.schemas import PredictionOutput, SceneBatch


@pytest.fixture
def sample_scene_batch() -> SceneBatch:
    """Create a valid minimal SceneBatch [B=2, A=4, T_obs=50, T_pred=60] on CPU."""
    b, a, t_obs, t_pred, l_max, p_pts = 2, 4, 50, 60, 8, 10
    rng = np.random.default_rng(42)
    agent_hist = torch.from_numpy(rng.normal(0.0, 1.0, (b, a, t_obs, 9)).astype(np.float32))
    agent_type = torch.tensor([[1, 1, 2, 0], [1, 3, 0, 0]], dtype=torch.long)
    agent_hist_mask = torch.ones((b, a, t_obs), dtype=torch.bool)
    agent_hist_mask[0, 3, :] = False
    agent_hist_mask[1, 2:, :] = False
    agent_future = torch.from_numpy(rng.normal(0.0, 2.0, (b, a, t_pred, 2)).astype(np.float32))
    agent_future_mask = agent_hist_mask[:, :, :1].expand(b, a, t_pred).clone()
    focal_index = torch.zeros(b, dtype=torch.long)
    lane_polylines = torch.from_numpy(rng.normal(0.0, 5.0, (b, l_max, p_pts, 8)).astype(np.float32))
    lane_mask = torch.ones((b, l_max, p_pts), dtype=torch.bool)
    lane_center = lane_polylines[:, :, p_pts // 2, :2].clone()
    lane_heading = torch.zeros((b, l_max), dtype=torch.float32)
    return SceneBatch(
        agent_hist=agent_hist,
        agent_type=agent_type,
        agent_hist_mask=agent_hist_mask,
        agent_future=agent_future,
        agent_future_mask=agent_future_mask,
        focal_index=focal_index,
        lane_polylines=lane_polylines,
        lane_mask=lane_mask,
        lane_center=lane_center,
        lane_heading=lane_heading,
        scene_ids=["scene_0", "scene_1"],
        sources=["synthetic", "synthetic"],
        agent_ids=[["ego", "a1", "a2", ""], ["ego", "b1", "", ""]],
        scenario_tags=[["straight_driving"], ["left_turn"]],
    )


@pytest.fixture
def sample_prediction_output() -> PredictionOutput:
    """Create a valid multi-agent 6-mode PredictionOutput [B=2, A=4, K=6, T_pred=60]."""
    b, a, k, t_pred = 2, 4, 6, 60
    trajectories = torch.randn(b, a, k, t_pred, 2)
    mode_probs = torch.softmax(torch.randn(b, a, k), dim=-1)
    valid_mask = torch.ones((b, a, t_pred), dtype=torch.bool)
    sigmas = torch.full((b, a, k, t_pred, 2), 0.5)
    rho = torch.zeros(b, a, k, t_pred, 1)
    uncertainty = torch.cat([sigmas, rho], dim=-1)
    return PredictionOutput(
        trajectories=trajectories,
        mode_probs=mode_probs,
        valid_mask=valid_mask,
        uncertainty=uncertainty,
    )


@pytest.fixture
def tiny_dataloader(sample_scene_batch):
    """A minimal DataLoader that yields the sample_scene_batch twice (2 iterations)."""
    # Wrap batch in a list-based iterable so the evaluator can iterate
    class _TinyLoader:
        def __iter__(self):
            yield sample_scene_batch
            yield sample_scene_batch

        def __len__(self):
            return 2

    return _TinyLoader()
