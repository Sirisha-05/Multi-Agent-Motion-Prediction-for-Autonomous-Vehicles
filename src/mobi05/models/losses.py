"""Numerically stable masked regression and WTA bivariate Gaussian NLL losses."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from mobi05.core.schemas import PredictionOutput, SceneBatch


def _agent_weights(
    agent_valid: torch.Tensor,  # [B, A]
    focal_index: torch.Tensor,  # [B]
    focal_weight: float = 1.0,
    focal_only: bool = False,
) -> torch.Tensor:
    """Compute per-agent loss weights [B, A] normalized by total positive weight."""
    b, a = agent_valid.shape
    weights = agent_valid.float()
    if focal_only:
        f_mask = torch.zeros_like(weights)
        f_mask[torch.arange(b, device=weights.device), focal_index] = 1.0
        weights = weights * f_mask
    elif focal_weight != 1.0:
        weights = weights.clone()
        b_idx = torch.arange(b, device=weights.device)
        weights[b_idx, focal_index] = weights[b_idx, focal_index] * float(focal_weight)
    return weights


def masked_regression_loss(
    output: PredictionOutput,
    target: torch.Tensor,  # [B, A, T_pred, 2]
    target_mask: torch.Tensor,  # [B, A, T_pred]
    mode_reduce: str = "best",
    focal_index: torch.Tensor | None = None,
    focal_weight: float = 1.0,
    focal_only: bool = False,
    huber_beta: float = 1.0,
) -> torch.Tensor:
    """Masked Smooth-L1 regression loss across valid agents and valid future steps."""
    pred = output.trajectories.float()  # [B, A, K, T, 2]
    b, a, k, t_pred, _ = pred.shape
    tgt = target.float().unsqueeze(2).expand(b, a, k, t_pred, 2)
    mask_t = target_mask.float()  # [B, A, T]

    step_loss = F.smooth_l1_loss(pred, tgt, reduction="none", beta=huber_beta).sum(dim=-1)  # [B, A, K, T]
    valid_steps = mask_t.sum(dim=-1).clamp(min=1.0).unsqueeze(-1)  # [B, A, 1]
    mode_loss = (step_loss * mask_t.unsqueeze(2)).sum(dim=-1) / valid_steps  # [B, A, K]

    if mode_reduce == "best":
        agent_loss = mode_loss.min(dim=-1).values
    elif mode_reduce == "most_likely":
        best_idx = output.mode_probs.argmax(dim=-1, keepdim=True)
        agent_loss = mode_loss.gather(dim=-1, index=best_idx).squeeze(-1)
    elif mode_reduce == "expected":
        agent_loss = (mode_loss * output.mode_probs.float()).sum(dim=-1)
    else:
        raise ValueError(f"Unsupported mode_reduce: {mode_reduce!r}")

    agent_valid = target_mask.any(dim=-1)  # [B, A]
    if focal_index is None:
        focal_index = torch.zeros(b, device=pred.device, dtype=torch.long)
    weights = _agent_weights(agent_valid, focal_index, focal_weight=focal_weight, focal_only=focal_only)
    denom = weights.sum()
    if denom <= 0:
        return pred.sum() * 0.0
    return (agent_loss * weights).sum() / denom


def bivariate_gaussian_nll(
    pred_xy: torch.Tensor,  # [..., T, 2]
    target_xy: torch.Tensor,  # [..., T, 2]
    uncertainty: torch.Tensor,  # [..., T, 3]
    mask: torch.Tensor,  # [..., T] bool
    min_sigma: float = 0.05,
    max_sigma: float = 50.0,
) -> torch.Tensor:
    """Numerically stable masked bivariate Gaussian negative log-likelihood in float32."""
    p = pred_xy.float()
    t = target_xy.float()
    u = uncertainty.float()
    m = mask.float()

    sx = u[..., 0].clamp(min=min_sigma, max=max_sigma)
    sy = u[..., 1].clamp(min=min_sigma, max=max_sigma)
    rho = u[..., 2].clamp(min=-0.95, max=0.95)

    dx = (t[..., 0] - p[..., 0]) / sx
    dy = (t[..., 1] - p[..., 1]) / sy
    omr2 = (1.0 - rho * rho).clamp(min=1e-4)

    quad = (dx * dx + dy * dy - 2.0 * rho * dx * dy) / omr2
    nll = 0.5 * quad + torch.log(sx) + torch.log(sy) + 0.5 * torch.log(omr2) + math.log(2.0 * math.pi)
    # Clamp single-step NLL upper tail lightly only against extreme outlier gradient spikes
    nll = nll.clamp(max=1e4)
    return (nll * m).sum() / m.sum().clamp(min=1.0)


def wta_multimodal_loss(
    output: PredictionOutput,
    batch: SceneBatch,
    mode_loss_weight: float = 1.0,
    focal_weight: float = 2.0,
    focal_only: bool = False,
    use_nll: bool = True,
    huber_beta: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Winner-Takes-All bivariate Gaussian NLL + mode probability supervision."""
    pred = output.trajectories.float()  # [B, A, K, T, 2]
    probs = output.mode_probs.float().clamp(min=1e-6, max=1.0)  # [B, A, K]
    target = batch.agent_future.float()  # [B, A, T, 2]
    mask = batch.agent_future_mask  # [B, A, T]
    b, a, k, t_pred, _ = pred.shape

    agent_valid = mask.any(dim=-1)  # [B, A]
    weights = _agent_weights(
        agent_valid,
        batch.focal_index,
        focal_weight=focal_weight,
        focal_only=focal_only,
    )
    total_w = weights.sum()
    if total_w <= 0:
        zero = pred.sum() * 0.0
        return zero, {"loss_reg": 0.0, "loss_mode": 0.0, "loss_total": 0.0}

    # Winner-mode selection (detached so distance selection stays clean)
    with torch.no_grad():
        disp_err = torch.linalg.norm(pred - target.unsqueeze(2), dim=-1)  # [B, A, K, T]
        mask_f = mask.float().unsqueeze(2)
        ade_k = (disp_err * mask_f).sum(dim=-1) / mask_f.sum(dim=-1).clamp(min=1.0)
        # Include final valid step displacement to disambiguate diverging modes
        t_idx = torch.arange(t_pred, device=pred.device).view(1, 1, t_pred)
        last_t = torch.where(mask, t_idx, torch.zeros_like(t_idx)).argmax(dim=-1)  # [B, A]
        b_g = torch.arange(b, device=pred.device).view(b, 1).expand(b, a)
        a_g = torch.arange(a, device=pred.device).view(1, a).expand(b, a)
        fde_k = disp_err[b_g, a_g, :, last_t]  # [B, A, K]
        winner_idx = (ade_k + 0.5 * fde_k).argmin(dim=-1)  # [B, A]

    gather_traj = winner_idx.view(b, a, 1, 1, 1).expand(b, a, 1, t_pred, 2)
    best_traj = pred.gather(dim=2, index=gather_traj).squeeze(2)  # [B, A, T, 2]

    if use_nll and output.uncertainty is not None:
        gather_unc = winner_idx.view(b, a, 1, 1, 1).expand(b, a, 1, t_pred, 3)
        best_unc = output.uncertainty.float().gather(dim=2, index=gather_unc).squeeze(2)  # [B, A, T, 3]
        # Per-agent NLL weighted by agent_weights
        sx = best_unc[..., 0].clamp(min=0.05, max=50.0)
        sy = best_unc[..., 1].clamp(min=0.05, max=50.0)
        rho = best_unc[..., 2].clamp(min=-0.95, max=0.95)
        dx = (target[..., 0] - best_traj[..., 0]) / sx
        dy = (target[..., 1] - best_traj[..., 1]) / sy
        omr2 = (1.0 - rho * rho).clamp(min=1e-4)
        nll = 0.5 * ((dx * dx + dy * dy - 2.0 * rho * dx * dy) / omr2) + torch.log(sx) + torch.log(sy) + 0.5 * torch.log(omr2) + math.log(2.0 * math.pi)
        nll = nll.clamp(max=1e4)
        step_counts = mask.float().sum(dim=-1).clamp(min=1.0)
        per_agent_reg = (nll * mask.float()).sum(dim=-1) / step_counts
    else:
        step_l1 = F.smooth_l1_loss(best_traj, target, reduction="none", beta=huber_beta).sum(dim=-1)
        step_counts = mask.float().sum(dim=-1).clamp(min=1.0)
        per_agent_reg = (step_l1 * mask.float()).sum(dim=-1) / step_counts

    loss_reg = (per_agent_reg * weights).sum() / total_w

    if k > 1 and mode_loss_weight > 0.0:
        winner_prob = probs.gather(dim=-1, index=winner_idx.unsqueeze(-1)).squeeze(-1)
        per_agent_ce = -torch.log(winner_prob.clamp(min=1e-6))
        loss_mode = (per_agent_ce * weights).sum() / total_w
    else:
        loss_mode = pred.sum() * 0.0

    total = loss_reg + float(mode_loss_weight) * loss_mode
    return total, {
        "loss_reg": float(loss_reg.detach().item()),
        "loss_mode": float(loss_mode.detach().item()),
        "loss_total": float(total.detach().item()),
    }


def compute_loss_from_config(
    output: PredictionOutput,
    batch: SceneBatch,
    cfg: dict[str, Any],
) -> tuple[torch.Tensor, dict[str, float]]:
    """Dispatch configured loss function (wta_nll, wta_reg, or masked_reg)."""
    tr = cfg.get("training", {})
    m = cfg.get("model", {})
    loss_mode = str(tr.get("loss_mode", "wta_nll")).lower()
    mode_w = float(tr.get("mode_loss_weight", 1.0))
    focal_w = float(tr.get("focal_loss_weight", 2.0))
    focal_only = bool(tr.get("focal_only", False))

    if loss_mode == "masked_reg":
        reg = masked_regression_loss(
            output,
            batch.agent_future,
            batch.agent_future_mask,
            mode_reduce="best",
            focal_index=batch.focal_index,
            focal_weight=focal_w,
            focal_only=focal_only,
        )
        return reg, {"loss_reg": float(reg.detach().item()), "loss_mode": 0.0, "loss_total": float(reg.detach().item())}

    use_nll = (loss_mode == "wta_nll") and bool(m.get("use_uncertainty_nll", True))
    return wta_multimodal_loss(
        output,
        batch,
        mode_loss_weight=mode_w,
        focal_weight=focal_w,
        focal_only=focal_only,
        use_nll=use_nll,
    )
