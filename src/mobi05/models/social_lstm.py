"""Interaction-aware Social LSTM baseline with social pooling and K-mode uncertainty."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from mobi05.core.registry import MODEL_REGISTRY
from mobi05.core.schemas import PredictionOutput, SceneBatch
from mobi05.models.base import BaseMotionPredictor, extract_last_valid_state


@MODEL_REGISTRY.register("social_lstm")
@MODEL_REGISTRY.register("lstm")
class SocialLSTMPredictor(BaseMotionPredictor):
    """LSTM temporal encoder + radial social pooling + K-mode GRU trajectory decoder."""

    def __init__(
        self,
        num_modes: int = 6,
        t_pred: int = 60,
        dt: float = 0.1,
        hidden_dim: int = 96,
        num_layers: int = 2,
        agent_type_dim: int = 8,
        social_radius_m: float = 35.0,
        use_lane_context: bool = True,
        dropout: float = 0.1,
    ) -> None:
        super().__init__(num_modes=num_modes, t_pred=t_pred, dt=dt)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.social_radius_m = float(social_radius_m)
        self.use_lane_context = bool(use_lane_context)

        self.type_emb = nn.Embedding(8, agent_type_dim)
        self.hist_in = nn.Sequential(
            nn.Linear(9 + agent_type_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.encoder_lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # Social pooling over relative neighbor state + neighbor hidden state
        self.social_mlp = nn.Sequential(
            nn.Linear(hidden_dim + 5, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )

        if self.use_lane_context:
            self.lane_point_mlp = nn.Sequential(
                nn.Linear(8, hidden_dim // 2),
                nn.GELU(),
                nn.Linear(hidden_dim // 2, hidden_dim),
            )
            self.lane_proj = nn.Linear(hidden_dim + 3, hidden_dim)
        else:
            self.lane_point_mlp = None
            self.lane_proj = None

        ctx_in_dim = hidden_dim * (3 if self.use_lane_context else 2) + 2
        self.context_fuse = nn.Sequential(
            nn.Linear(ctx_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.mode_emb = nn.Parameter(torch.randn(1, 1, self.num_modes, hidden_dim) * 0.02)
        self.mode_prob_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.time_emb = nn.Parameter(torch.randn(1, t_pred, hidden_dim) * 0.02)
        self.decoder_gru = nn.GRU(input_size=hidden_dim, hidden_size=hidden_dim, batch_first=True)
        self.out_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 5),
        )

    def _encode_agents(
        self,
        batch: SceneBatch,
        agent_active: torch.Tensor,
    ) -> torch.Tensor:
        b, a, t_obs, _ = batch.agent_hist.shape
        t_emb = self.type_emb(batch.agent_type.clamp(0, 7)).unsqueeze(2).expand(b, a, t_obs, -1)
        x = torch.cat([batch.agent_hist, t_emb], dim=-1)
        x = self.hist_in(x).reshape(b * a, t_obs, self.hidden_dim)
        out_seq, _ = self.encoder_lstm(x)
        out_seq = out_seq.reshape(b, a, t_obs, self.hidden_dim)

        mask_f = batch.agent_hist_mask.unsqueeze(-1).to(out_seq.dtype)
        denom = mask_f.sum(dim=2).clamp(min=1.0)
        h_mean = (out_seq * mask_f).sum(dim=2) / denom

        # Also extract last valid step hidden state
        t_idx = torch.arange(t_obs, device=out_seq.device).view(1, 1, t_obs)
        last_t = torch.where(batch.agent_hist_mask, t_idx, torch.zeros_like(t_idx)).argmax(dim=-1)
        b_g = torch.arange(b, device=out_seq.device).view(b, 1).expand(b, a)
        a_g = torch.arange(a, device=out_seq.device).view(1, a).expand(b, a)
        h_last = out_seq[b_g, a_g, last_t]
        h_agent = 0.5 * (h_mean + h_last)
        return h_agent * agent_active.unsqueeze(-1).to(h_agent.dtype)

    def _social_pool(
        self,
        h_agent: torch.Tensor,
        last_pos: torch.Tensor,
        last_vel: torch.Tensor,
        agent_active: torch.Tensor,
    ) -> torch.Tensor:
        b, a, d = h_agent.shape
        if a <= 1:
            return torch.zeros_like(h_agent)

        rel_pos = last_pos.unsqueeze(1) - last_pos.unsqueeze(2)  # [B, A_i, A_j, 2]
        rel_vel = last_vel.unsqueeze(1) - last_vel.unsqueeze(2)
        dist = torch.linalg.norm(rel_pos, dim=-1, keepdim=True)  # [B, A, A, 1]

        h_j = h_agent.unsqueeze(1).expand(b, a, a, d)
        edge_in = torch.cat([h_j, rel_pos / 20.0, rel_vel / 10.0, dist / 20.0], dim=-1)
        social_msg = self.social_mlp(edge_in)  # [B, A, A, D]

        eye = torch.eye(a, device=h_agent.device, dtype=torch.bool).unsqueeze(0)
        nbr_mask = agent_active.unsqueeze(1) & (~eye) & (dist.squeeze(-1) <= self.social_radius_m)
        # Masked max pooling (guard completely isolated agents)
        has_nbr = nbr_mask.any(dim=-1, keepdim=True)
        neg_inf = torch.finfo(social_msg.dtype).min
        masked_msg = social_msg.masked_fill(~nbr_mask.unsqueeze(-1), neg_inf)
        pooled = masked_msg.max(dim=2).values
        return torch.where(has_nbr, pooled, torch.zeros_like(pooled))

    def _lane_pool(
        self,
        batch: SceneBatch,
        last_pos: torch.Tensor,
        agent_active: torch.Tensor,
    ) -> torch.Tensor:
        b, a, _ = last_pos.shape
        if not self.use_lane_context or self.lane_point_mlp is None or self.lane_proj is None:
            return torch.zeros((b, a, self.hidden_dim), device=last_pos.device, dtype=last_pos.dtype)

        lane_pt_feat = self.lane_point_mlp(batch.lane_polylines)  # [B, L, P, D]
        l_mask = batch.lane_mask.unsqueeze(-1)
        lane_valid = batch.lane_mask.any(dim=-1)  # [B, L]
        neg_inf = torch.finfo(lane_pt_feat.dtype).min
        lane_feat = lane_pt_feat.masked_fill(~l_mask, neg_inf).max(dim=2).values
        lane_feat = torch.where(lane_valid.unsqueeze(-1), lane_feat, torch.zeros_like(lane_feat))  # [B, L, D]

        rel_lane = batch.lane_center.unsqueeze(1) - last_pos.unsqueeze(2)  # [B, A, L, 2]
        dist_lane = torch.linalg.norm(rel_lane, dim=-1, keepdim=True)
        l_exp = lane_feat.unsqueeze(1).expand(b, a, -1, -1)
        fused = self.lane_proj(torch.cat([l_exp, rel_lane / 30.0, dist_lane / 30.0], dim=-1))

        # Soft attention weights over nearby valid lanes (closest bias)
        scores = -dist_lane.squeeze(-1) / 15.0
        scores = scores.masked_fill(~lane_valid.unsqueeze(1), -1e4)
        attn = torch.softmax(scores.float(), dim=-1).to(fused.dtype)
        has_lanes = lane_valid.any(dim=-1).view(b, 1, 1)
        ctx = torch.einsum("bal,bald->bad", attn, fused)
        return torch.where(has_lanes & agent_active.unsqueeze(-1), ctx, torch.zeros_like(ctx))

    def forward(self, batch: SceneBatch) -> PredictionOutput:
        last_pos, last_vel, _, agent_active = extract_last_valid_state(batch.agent_hist, batch.agent_hist_mask)
        b, a, _ = last_pos.shape

        h_agent = self._encode_agents(batch, agent_active)
        h_social = self._social_pool(h_agent, last_pos, last_vel, agent_active)

        parts = [h_agent, h_social]
        if self.use_lane_context:
            parts.append(self._lane_pool(batch, last_pos, agent_active))
        parts.append(last_vel / 10.0)

        ctx = self.context_fuse(torch.cat(parts, dim=-1))  # [B, A, D]
        mode_ctx = ctx.unsqueeze(2) + self.mode_emb  # [B, A, K, D]

        mode_logits = self.mode_prob_head(mode_ctx).squeeze(-1).float()  # [B, A, K]
        mode_probs = torch.softmax(mode_logits, dim=-1)

        n_flat = b * a * self.num_modes
        h0 = mode_ctx.reshape(1, n_flat, self.hidden_dim).contiguous()
        dec_in = self.time_emb.expand(n_flat, self.t_pred, self.hidden_dim)
        dec_out, _ = self.decoder_gru(dec_in, h0)
        raw = self.out_head(dec_out).reshape(b, a, self.num_modes, self.t_pred, 5).float()

        deltas = raw[..., 0:2]
        trajectories = last_pos.float().unsqueeze(2).unsqueeze(3) + torch.cumsum(deltas, dim=3)
        trajectories = trajectories * agent_active.view(b, a, 1, 1, 1).float()

        sigma_xy = F.softplus(raw[..., 2:4]) + 0.05
        rho = 0.95 * torch.tanh(raw[..., 4:5])
        uncertainty = torch.cat([sigma_xy, rho], dim=-1)

        valid_mask = agent_active.unsqueeze(-1).expand(b, a, self.t_pred).clone()
        return PredictionOutput(
            trajectories=trajectories,
            mode_probs=mode_probs,
            valid_mask=valid_mask,
            uncertainty=uncertainty,
        )

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> SocialLSTMPredictor:
        m = cfg.get("model", {})
        h = cfg.get("horizon", {})
        return cls(
            num_modes=int(m.get("num_modes", h.get("num_modes", 6))),
            t_pred=int(h.get("t_pred", 60)),
            dt=float(h.get("dt", 0.1)),
            hidden_dim=int(m.get("hidden_dim", 96)),
            num_layers=int(m.get("num_layers", 2)),
            agent_type_dim=int(m.get("agent_type_dim", 8)),
            social_radius_m=float(m.get("social_radius_m", 35.0)),
            use_lane_context=bool(m.get("use_lane_context", True)),
            dropout=float(m.get("dropout", 0.1)),
        )
