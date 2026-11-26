"""Constant Velocity kinematic baseline supporting multi-agent and K-mode contracts."""

from __future__ import annotations

from typing import Any

import torch

from mobi05.core.registry import MODEL_REGISTRY
from mobi05.core.schemas import PredictionOutput, SceneBatch
from mobi05.models.base import BaseMotionPredictor, extract_last_valid_state


@MODEL_REGISTRY.register("cv")
@MODEL_REGISTRY.register("constant_velocity")
class ConstantVelocityPredictor(BaseMotionPredictor):
    """Multi-agent constant velocity extrapolator with analytical uncertainty."""

    def __init__(
        self,
        num_modes: int = 6,
        t_pred: int = 60,
        dt: float = 0.1,
        vel_window: int = 5,
        yaw_spread_deg: float = 6.0,
        speed_spread_frac: float = 0.10,
        sigma_0: float = 0.15,
        sigma_growth: float = 0.35,
    ) -> None:
        super().__init__(num_modes=num_modes, t_pred=t_pred, dt=dt)
        self.vel_window = int(vel_window)
        self.yaw_spread_deg = float(yaw_spread_deg)
        self.speed_spread_frac = float(speed_spread_frac)
        self.sigma_0 = float(sigma_0)
        self.sigma_growth = float(sigma_growth)
        # Register dummy buffer so device inference works cleanly even with 0 trainable params
        self.register_buffer("_device_anchor", torch.zeros(1), persistent=False)

    def _estimate_velocity(self, batch: SceneBatch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Estimate smooth recent velocity [B, A, 2] using only valid observed steps."""
        last_pos, last_vel, _, agent_active = extract_last_valid_state(batch.agent_hist, batch.agent_hist_mask)
        t_obs = batch.agent_hist.shape[2]
        w = min(self.vel_window, t_obs)
        recent_vel = batch.agent_hist[:, :, -w:, 2:4]  # [B, A, w, 2]
        recent_mask = batch.agent_hist_mask[:, :, -w:]  # [B, A, w]

        # Exponentially increasing recency weights
        weights = torch.arange(1, w + 1, device=recent_vel.device, dtype=recent_vel.dtype).view(1, 1, w)
        eff_weights = weights * recent_mask.to(recent_vel.dtype)
        denom = eff_weights.sum(dim=-1, keepdim=True)  # [B, A, 1]
        has_recent = denom > 0
        avg_vel = (recent_vel * eff_weights.unsqueeze(-1)).sum(dim=2) / torch.clamp(denom, min=1.0)
        est_vel = torch.where(has_recent, avg_vel, last_vel)
        est_vel = est_vel * agent_active.unsqueeze(-1).to(est_vel.dtype)
        return last_pos, est_vel, agent_active

    def forward(self, batch: SceneBatch) -> PredictionOutput:
        last_pos, est_vel, agent_active = self._estimate_velocity(batch)
        b, a, _ = last_pos.shape
        device = last_pos.device
        dtype = last_pos.dtype

        t_steps = torch.arange(1, self.t_pred + 1, device=device, dtype=dtype) * self.dt  # [T_pred]

        if self.num_modes == 1:
            vel_modes = est_vel.unsqueeze(2)  # [B, A, 1, 2]
            probs = torch.ones((b, a, 1), device=device, dtype=dtype)
        else:
            # Mode 0: pure CV; remaining modes: small symmetric yaw & speed perturbations
            yaw_rad = torch.deg2rad(torch.tensor(self.yaw_spread_deg, device=device, dtype=dtype))
            presets = [
                (0.0, 1.0),
                (float(yaw_rad), 1.0),
                (-float(yaw_rad), 1.0),
                (0.0, 1.0 + self.speed_spread_frac),
                (0.0, max(0.2, 1.0 - self.speed_spread_frac)),
                (float(yaw_rad) * 1.5, 1.0 - 0.5 * self.speed_spread_frac),
            ]
            while len(presets) < self.num_modes:
                presets.append((0.0, 1.0))
            presets = presets[: self.num_modes]

            mode_vels: list[torch.Tensor] = []
            for d_yaw, scale in presets:
                c = torch.cos(torch.tensor(d_yaw, device=device, dtype=dtype))
                s = torch.sin(torch.tensor(d_yaw, device=device, dtype=dtype))
                vx = (est_vel[..., 0] * c - est_vel[..., 1] * s) * scale
                vy = (est_vel[..., 0] * s + est_vel[..., 1] * c) * scale
                mode_vels.append(torch.stack([vx, vy], dim=-1))
            vel_modes = torch.stack(mode_vels, dim=2)  # [B, A, K, 2]

            raw_probs = torch.full((self.num_modes,), 0.5 / max(self.num_modes - 1, 1), device=device, dtype=dtype)
            raw_probs[0] = 0.5 if self.num_modes > 1 else 1.0
            raw_probs = raw_probs / raw_probs.sum()
            probs = raw_probs.view(1, 1, self.num_modes).expand(b, a, self.num_modes).clone()

        # [B, A, K, T_pred, 2]
        disp = vel_modes.unsqueeze(3) * t_steps.view(1, 1, 1, self.t_pred, 1)
        trajectories = last_pos.unsqueeze(2).unsqueeze(3) + disp
        trajectories = trajectories * agent_active.view(b, a, 1, 1, 1).to(dtype)

        sigma = self.sigma_0 + self.sigma_growth * torch.sqrt(t_steps)  # [T_pred]
        sigma_xy = sigma.view(1, 1, 1, self.t_pred, 1).expand(b, a, self.num_modes, self.t_pred, 2).clone()
        rho = torch.zeros((b, a, self.num_modes, self.t_pred, 1), device=device, dtype=dtype)
        uncertainty = torch.cat([sigma_xy, rho], dim=-1)

        valid_mask = agent_active.unsqueeze(-1).expand(b, a, self.t_pred).clone()
        return PredictionOutput(
            trajectories=trajectories,
            mode_probs=probs,
            valid_mask=valid_mask,
            uncertainty=uncertainty,
        )

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> ConstantVelocityPredictor:
        m = cfg.get("model", {})
        h = cfg.get("horizon", {})
        return cls(
            num_modes=int(m.get("num_modes", h.get("num_modes", 6))),
            t_pred=int(h.get("t_pred", 60)),
            dt=float(h.get("dt", 0.1)),
            vel_window=int(m.get("vel_window", 5)),
            yaw_spread_deg=float(m.get("yaw_spread_deg", 6.0)),
            speed_spread_frac=float(m.get("speed_spread_frac", 0.10)),
            sigma_0=float(m.get("sigma_0", 0.15)),
            sigma_growth=float(m.get("sigma_growth", 0.35)),
        )
