"""Shared prediction interface and common agent anchor utilities."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch
import torch.nn as nn

from mobi05.core.schemas import PredictionOutput, SceneBatch


def extract_last_valid_state(
    agent_hist: torch.Tensor,
    agent_hist_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return last valid (pos [B,A,2], vel [B,A,2], yaw_cs [B,A,2], agent_active [B,A])."""
    b, a, t_obs, _ = agent_hist.shape
    device = agent_hist.device
    agent_active = agent_hist_mask.any(dim=-1)  # [B, A]
    t_idx = torch.arange(t_obs, device=device, dtype=torch.long).view(1, 1, t_obs)
    masked_idx = torch.where(agent_hist_mask, t_idx, torch.zeros_like(t_idx))
    last_t = masked_idx.argmax(dim=-1)  # [B, A]

    b_grid = torch.arange(b, device=device).view(b, 1).expand(b, a)
    a_grid = torch.arange(a, device=device).view(1, a).expand(b, a)
    last_feat = agent_hist[b_grid, a_grid, last_t]  # [B, A, 9]
    zero_mask = agent_active.unsqueeze(-1).to(last_feat.dtype)
    last_pos = last_feat[..., 0:2] * zero_mask
    last_vel = last_feat[..., 2:4] * zero_mask
    last_cs = last_feat[..., 4:6] * zero_mask
    return last_pos, last_vel, last_cs, agent_active


class BaseMotionPredictor(nn.Module, ABC):
    """Unified PyTorch base class for all MOBI-05 motion prediction models."""

    def __init__(self, num_modes: int = 6, t_pred: int = 60, dt: float = 0.1) -> None:
        super().__init__()
        self.num_modes = int(num_modes)
        self.t_pred = int(t_pred)
        self.dt = float(dt)

    @abstractmethod
    def forward(self, batch: SceneBatch) -> PredictionOutput:
        """Predict multi-agent trajectories [B, A, K, T_pred, 2] from SceneBatch."""

    def predict(self, batch: SceneBatch) -> PredictionOutput:
        """Alias for inference callers using the shared prediction interface."""
        return self.forward(batch)

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> BaseMotionPredictor:
        """Instantiate model from a merged MOBI-05 YAML configuration."""
        raise NotImplementedError
