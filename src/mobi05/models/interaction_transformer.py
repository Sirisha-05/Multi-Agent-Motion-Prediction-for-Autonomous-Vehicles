"""Interaction-aware Vectorized Transformer with temporal, A2A, and A2L attention."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from mobi05.core.registry import MODEL_REGISTRY
from mobi05.core.schemas import PredictionOutput, SceneBatch
from mobi05.models.base import BaseMotionPredictor, extract_last_valid_state


class SpatialMultiHeadAttention(nn.Module):
    """Multi-head attention with additive relative spatial edge bias and NaN-safe masking."""

    def __init__(self, d_model: int, n_heads: int, edge_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_dim, n_heads * 2),
            nn.GELU(),
            nn.Linear(n_heads * 2, n_heads),
        )
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,  # [B, N_q, D]
        key_val: torch.Tensor,  # [B, N_k, D]
        edge_feat: torch.Tensor,  # [B, N_q, N_k, edge_dim]
        key_valid_mask: torch.Tensor,  # [B, N_k] bool
        force_self_unmasked: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, n_q, _ = query.shape
        n_k = key_val.shape[1]

        q = self.q_proj(query).view(b, n_q, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key_val).view(b, n_k, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(key_val).view(b, n_k, self.n_heads, self.head_dim).transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B, H, N_q, N_k]
        edge_bias = self.edge_mlp(edge_feat).permute(0, 3, 1, 2)  # [B, H, N_q, N_k]
        logits = logits + edge_bias

        valid_2d = key_valid_mask.unsqueeze(1).expand(b, n_q, n_k)
        if force_self_unmasked and n_q == n_k:
            eye = torch.eye(n_q, device=query.device, dtype=torch.bool).unsqueeze(0)
            valid_2d = valid_2d | eye
        else:
            # Guarantee at least one valid key per row when key_val is completely empty
            any_valid = key_valid_mask.any(dim=-1, keepdim=True)  # [B, 1]
            fallback = torch.zeros_like(valid_2d)
            fallback[:, :, 0] = True
            valid_2d = torch.where(any_valid.unsqueeze(-1), valid_2d, fallback)

        logits = logits.masked_fill(~valid_2d.unsqueeze(1), -1e4)
        attn = torch.softmax(logits.float(), dim=-1).to(query.dtype)
        attn_drop = self.drop(attn)

        out = torch.matmul(attn_drop, v).transpose(1, 2).contiguous().view(b, n_q, self.d_model)
        out = self.out_proj(out)
        if not force_self_unmasked:
            any_valid = key_valid_mask.any(dim=-1).view(b, 1, 1)
            out = out * any_valid.to(out.dtype)
        return out, attn.mean(dim=1)  # [B, N_q, D], [B, N_q, N_k]


class InteractionBlock(nn.Module):
    """Pre-norm residual spatial attention + feedforward layer."""

    def __init__(self, d_model: int, n_heads: int, edge_dim: int, dim_ff: int, dropout: float) -> None:
        super().__init__()
        self.norm1_q = nn.LayerNorm(d_model)
        self.norm1_kv = nn.LayerNorm(d_model)
        self.attn = SpatialMultiHeadAttention(d_model, n_heads, edge_dim, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        edge_feat: torch.Tensor,
        kv_valid: torch.Tensor,
        force_self_unmasked: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        attn_out, attn_w = self.attn(
            self.norm1_q(q),
            self.norm1_kv(kv),
            edge_feat,
            kv_valid,
            force_self_unmasked=force_self_unmasked,
        )
        x = q + attn_out
        x = x + self.ffn(self.norm2(x))
        return x, attn_w


@MODEL_REGISTRY.register("interaction_transformer")
@MODEL_REGISTRY.register("transformer")
class InteractionTransformerPredictor(BaseMotionPredictor):
    """Temporal + Agent-Agent + Agent-Lane Spatial Transformer with K=6 Gaussian modes."""

    def __init__(
        self,
        num_modes: int = 6,
        t_obs: int = 50,
        t_pred: int = 60,
        dt: float = 0.1,
        d_model: int = 96,
        n_heads: int = 4,
        num_temporal_layers: int = 2,
        num_a2a_layers: int = 2,
        num_a2l_layers: int = 1,
        dim_feedforward: int = 192,
        dropout: float = 0.1,
        use_map: bool = True,
        use_a2a_interaction: bool = True,
    ) -> None:
        super().__init__(num_modes=num_modes, t_pred=t_pred, dt=dt)
        self.t_obs = int(t_obs)
        self.d_model = int(d_model)
        self.use_map = bool(use_map)
        self.use_a2a_interaction = bool(use_a2a_interaction)

        # 1. Temporal Agent Encoder
        self.type_emb = nn.Embedding(8, 16)
        self.agent_in = nn.Sequential(
            nn.Linear(9 + 16, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.temporal_pos = nn.Parameter(torch.randn(1, 1, t_obs, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(
            enc_layer,
            num_layers=num_temporal_layers,
            enable_nested_tensor=False,
        )
        self.temporal_norm = nn.LayerNorm(d_model)

        # 2. Vectorized Map Encoder
        if self.use_map:
            self.lane_pt_mlp = nn.Sequential(
                nn.Linear(8, d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, d_model),
                nn.LayerNorm(d_model),
            )
            self.lane_meta_proj = nn.Linear(d_model + 4, d_model)
            self.a2l_blocks = nn.ModuleList(
                [InteractionBlock(d_model, n_heads, edge_dim=5, dim_ff=dim_feedforward, dropout=dropout) for _ in range(num_a2l_layers)]
            )
        else:
            self.lane_pt_mlp = None
            self.lane_meta_proj = None
            self.a2l_blocks = nn.ModuleList()

        # 3. Spatial Agent-to-Agent Interaction Blocks
        if self.use_a2a_interaction:
            self.a2a_blocks = nn.ModuleList(
                [InteractionBlock(d_model, n_heads, edge_dim=7, dim_ff=dim_feedforward, dropout=dropout) for _ in range(num_a2a_layers)]
            )
        else:
            self.a2a_blocks = nn.ModuleList()

        # 4. Six-Mode Per-Agent Trajectory & Bivariate Gaussian Decoder
        self.mode_queries = nn.Parameter(torch.randn(1, 1, self.num_modes, d_model) * 0.02)
        self.mode_fuse = nn.Sequential(
            nn.Linear(d_model + 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.mode_self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.mode_norm = nn.LayerNorm(d_model)
        self.mode_prob_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

        self.future_time_emb = nn.Parameter(torch.randn(1, t_pred, d_model) * 0.02)
        self.traj_decoder = nn.Sequential(
            nn.Linear(d_model * 2, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.GELU(),
            nn.Linear(d_model, 5),
        )

    def _encode_temporal(self, batch: SceneBatch, agent_active: torch.Tensor) -> torch.Tensor:
        b, a, t_obs, _ = batch.agent_hist.shape
        t_emb = self.type_emb(batch.agent_type.clamp(0, 7)).unsqueeze(2).expand(b, a, t_obs, -1)
        x = self.agent_in(torch.cat([batch.agent_hist, t_emb], dim=-1))
        x = x + self.temporal_pos[:, :, :t_obs, :]
        x_flat = x.reshape(b * a, t_obs, self.d_model)

        # Ensure padded agents have at least the final step unmasked to avoid NaN softmax
        obs_mask = batch.agent_hist_mask.clone()
        inactive_flat = ~agent_active
        obs_mask[inactive_flat, -1] = True
        pad_mask = (~obs_mask).reshape(b * a, t_obs)

        h_seq = self.temporal_encoder(x_flat, src_key_padding_mask=pad_mask)
        h_seq = self.temporal_norm(h_seq).reshape(b, a, t_obs, self.d_model)

        valid_f = batch.agent_hist_mask.unsqueeze(-1).to(h_seq.dtype)
        denom = valid_f.sum(dim=2).clamp(min=1.0)
        h_mean = (h_seq * valid_f).sum(dim=2) / denom

        t_idx = torch.arange(t_obs, device=h_seq.device).view(1, 1, t_obs)
        last_t = torch.where(batch.agent_hist_mask, t_idx, torch.zeros_like(t_idx)).argmax(dim=-1)
        b_g = torch.arange(b, device=h_seq.device).view(b, 1).expand(b, a)
        a_g = torch.arange(a, device=h_seq.device).view(1, a).expand(b, a)
        h_last = h_seq[b_g, a_g, last_t]

        h_agent = 0.5 * (h_mean + h_last)
        return h_agent * agent_active.unsqueeze(-1).to(h_agent.dtype)

    def _encode_lanes(self, batch: SceneBatch) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.lane_pt_mlp is not None and self.lane_meta_proj is not None
        pt_feat = self.lane_pt_mlp(batch.lane_polylines)  # [B, L, P, D]
        lane_valid = batch.lane_mask.any(dim=-1)  # [B, L]
        neg_inf = torch.finfo(pt_feat.dtype).min
        pooled = pt_feat.masked_fill(~batch.lane_mask.unsqueeze(-1), neg_inf).max(dim=2).values
        pooled = torch.where(lane_valid.unsqueeze(-1), pooled, torch.zeros_like(pooled))
        meta = torch.cat(
            [
                batch.lane_center / 50.0,
                torch.cos(batch.lane_heading).unsqueeze(-1),
                torch.sin(batch.lane_heading).unsqueeze(-1),
            ],
            dim=-1,
        )
        h_lane = self.lane_meta_proj(torch.cat([pooled, meta], dim=-1))
        return h_lane * lane_valid.unsqueeze(-1).to(h_lane.dtype), lane_valid

    @staticmethod
    def _a2a_edge_features(
        last_pos: torch.Tensor,
        last_vel: torch.Tensor,
        last_cs: torch.Tensor,
    ) -> torch.Tensor:
        rel_pos = last_pos.unsqueeze(1) - last_pos.unsqueeze(2)  # [B, A, A, 2]
        rel_vel = last_vel.unsqueeze(1) - last_vel.unsqueeze(2)
        dist = torch.log1p(torch.linalg.norm(rel_pos, dim=-1, keepdim=True))
        cos_i = last_cs[..., 0:1].unsqueeze(2)
        sin_i = last_cs[..., 1:2].unsqueeze(2)
        cos_j = last_cs[..., 0:1].unsqueeze(1)
        sin_j = last_cs[..., 1:2].unsqueeze(1)
        d_cos = cos_i * cos_j + sin_i * sin_j
        d_sin = sin_i * cos_j - cos_i * sin_j
        return torch.cat([rel_pos / 30.0, rel_vel / 10.0, dist / 4.0, d_cos, d_sin], dim=-1)

    @staticmethod
    def _a2l_edge_features(
        last_pos: torch.Tensor,
        last_cs: torch.Tensor,
        lane_center: torch.Tensor,
        lane_heading: torch.Tensor,
    ) -> torch.Tensor:
        rel_pos = lane_center.unsqueeze(1) - last_pos.unsqueeze(2)  # [B, A, L, 2]
        dist = torch.log1p(torch.linalg.norm(rel_pos, dim=-1, keepdim=True))
        cos_a = last_cs[..., 0:1].unsqueeze(2)
        sin_a = last_cs[..., 1:2].unsqueeze(2)
        cos_l = torch.cos(lane_heading).unsqueeze(1).unsqueeze(-1)
        sin_l = torch.sin(lane_heading).unsqueeze(1).unsqueeze(-1)
        d_cos = cos_a * cos_l + sin_a * sin_l
        d_sin = sin_a * cos_l - cos_a * sin_l
        return torch.cat([rel_pos / 30.0, dist / 4.0, d_cos, d_sin], dim=-1)

    def forward(self, batch: SceneBatch) -> PredictionOutput:
        last_pos, last_vel, last_cs, agent_active = extract_last_valid_state(batch.agent_hist, batch.agent_hist_mask)
        b, a, _ = last_pos.shape

        h_agent = self._encode_temporal(batch, agent_active)
        attn_logs: dict[str, torch.Tensor] = {}

        if self.use_map and self.a2l_blocks:
            h_lane, lane_valid = self._encode_lanes(batch)
            a2l_edges = self._a2l_edge_features(last_pos, last_cs, batch.lane_center, batch.lane_heading)
            for idx, blk in enumerate(self.a2l_blocks):
                h_agent, a2l_w = blk(h_agent, h_lane, a2l_edges, lane_valid, force_self_unmasked=False)
                attn_logs[f"a2l_{idx}"] = a2l_w
            h_agent = h_agent * agent_active.unsqueeze(-1).to(h_agent.dtype)

        if self.use_a2a_interaction and self.a2a_blocks:
            a2a_edges = self._a2a_edge_features(last_pos, last_vel, last_cs)
            for idx, blk in enumerate(self.a2a_blocks):
                h_agent, a2a_w = blk(h_agent, h_agent, a2a_edges, agent_active, force_self_unmasked=True)
                attn_logs[f"a2a_{idx}"] = a2a_w
            h_agent = h_agent * agent_active.unsqueeze(-1).to(h_agent.dtype)

        # Six-mode decoding per agent
        h_with_vel = torch.cat([h_agent, last_vel / 10.0], dim=-1).unsqueeze(2).expand(b, a, self.num_modes, -1)
        m_q = self.mode_queries.expand(b, a, self.num_modes, self.d_model)
        mode_feats = self.mode_fuse(h_with_vel) + m_q  # [B, A, K, D]

        if self.num_modes > 1:
            mf_flat = mode_feats.reshape(b * a, self.num_modes, self.d_model)
            m_attn, _ = self.mode_self_attn(mf_flat, mf_flat, mf_flat)
            mode_feats = self.mode_norm(mf_flat + m_attn).reshape(b, a, self.num_modes, self.d_model)

        mode_logits = self.mode_prob_head(mode_feats).squeeze(-1).float()  # [B, A, K]
        mode_probs = torch.softmax(mode_logits, dim=-1)

        t_q = self.future_time_emb.view(1, 1, 1, self.t_pred, self.d_model).expand(
            b, a, self.num_modes, self.t_pred, self.d_model
        )
        m_exp = mode_feats.unsqueeze(3).expand(b, a, self.num_modes, self.t_pred, self.d_model)
        raw = self.traj_decoder(torch.cat([m_exp, t_q], dim=-1)).float()  # [B, A, K, T_pred, 5]

        trajectories = last_pos.float().unsqueeze(2).unsqueeze(3) + torch.cumsum(raw[..., 0:2], dim=3)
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
            attention_weights=attn_logs or None,
        )

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> InteractionTransformerPredictor:
        m = cfg.get("model", {})
        h = cfg.get("horizon", {})
        return cls(
            num_modes=int(m.get("num_modes", h.get("num_modes", 6))),
            t_obs=int(h.get("t_obs", 50)),
            t_pred=int(h.get("t_pred", 60)),
            dt=float(h.get("dt", 0.1)),
            d_model=int(m.get("d_model", 96)),
            n_heads=int(m.get("n_heads", 4)),
            num_temporal_layers=int(m.get("num_temporal_layers", 2)),
            num_a2a_layers=int(m.get("num_a2a_layers", 2)),
            num_a2l_layers=int(m.get("num_a2l_layers", 1)),
            dim_feedforward=int(m.get("dim_feedforward", 192)),
            dropout=float(m.get("dropout", 0.1)),
            use_map=bool(m.get("use_map", True)),
            use_a2a_interaction=bool(m.get("use_a2a_interaction", True)),
        )
