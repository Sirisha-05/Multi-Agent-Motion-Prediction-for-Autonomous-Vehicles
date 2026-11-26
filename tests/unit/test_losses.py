"""Stage 2 Phase 3 tests: masked regression loss, WTA Gaussian NLL, and numerical stability."""

from __future__ import annotations

import pytest
import torch

from mobi05.core.schemas import PredictionOutput, SceneBatch
from mobi05.models.losses import (
    bivariate_gaussian_nll,
    masked_regression_loss,
    wta_multimodal_loss,
)


def test_masked_regression_ignores_padded_agents_and_invalid_steps(sample_scene_batch: SceneBatch) -> None:
    b, a, t_pred, _ = sample_scene_batch.agent_future.shape
    k = 6
    traj = sample_scene_batch.agent_future.unsqueeze(2).expand(b, a, k, t_pred, 2).clone()
    # Corrupt padded agent (batch 0 slot 3, batch 1 slots 2,3) and invalid steps hugely
    traj[0, 3] = 99999.0
    traj[1, 2:] = -99999.0
    out = PredictionOutput(
        trajectories=traj,
        mode_probs=torch.full((b, a, k), 1.0 / k),
        valid_mask=sample_scene_batch.agent_future_mask,
    )
    loss = masked_regression_loss(
        out,
        sample_scene_batch.agent_future,
        sample_scene_batch.agent_future_mask,
        mode_reduce="best",
    )
    assert torch.isclose(loss, torch.tensor(0.0), atol=1e-6)


def test_bivariate_gaussian_nll_extreme_values_stay_finite() -> None:
    pred = torch.zeros(2, 60, 2, requires_grad=True)
    target = torch.full((2, 60, 2), 1e4)
    # Extreme near-zero sigma and extreme rho near +/- 1.0
    unc = torch.stack(
        [
            torch.full((2, 60), 1e-8),
            torch.full((2, 60), 1e-8),
            torch.full((2, 60), 0.99999),
        ],
        dim=-1,
    )
    mask = torch.ones((2, 60), dtype=torch.bool)
    mask[1, 30:] = False
    nll = bivariate_gaussian_nll(pred, target, unc, mask)
    assert torch.isfinite(nll)
    nll.backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()


def test_wta_multimodal_loss_selects_winner_and_supervises_probs(sample_scene_batch: SceneBatch) -> None:
    b, a, t_pred, _ = sample_scene_batch.agent_future.shape
    k = 6
    traj = torch.zeros(b, a, k, t_pred, 2)
    # Put exact ground truth in mode 3
    traj[:, :, 3] = sample_scene_batch.agent_future
    logits = torch.zeros(b, a, k, requires_grad=True)
    probs = torch.softmax(logits, dim=-1)
    unc = torch.cat([torch.ones(b, a, k, t_pred, 2) * 0.25, torch.zeros(b, a, k, t_pred, 1)], dim=-1)
    out = PredictionOutput(trajectories=traj, mode_probs=probs, valid_mask=sample_scene_batch.agent_future_mask, uncertainty=unc)

    total, stats = wta_multimodal_loss(out, sample_scene_batch, mode_loss_weight=1.0, use_nll=True)
    assert torch.isfinite(total)
    assert stats["loss_mode"] == pytest.approx(float(torch.log(torch.tensor(6.0))), abs=1e-3)
    total.backward()
    assert logits.grad is not None
    # Winning mode 3 should get negative gradient (increasing logit 3)
    assert (logits.grad[0, 0, 3] < 0).item()
