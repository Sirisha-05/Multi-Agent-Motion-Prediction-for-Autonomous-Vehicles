"""Plotly dark-theme research figure builders for MOBI-05 Phase 7."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from mobi05.core.schemas import AgentType, PredictionOutput, RoadNetwork
from mobi05.dashboard.theme import FONT_STACK, MIDNIGHT_TITANIUM, MODE_COLORS

_DARK_TEMPLATE = "plotly_dark"
_BG_COLOR = MIDNIGHT_TITANIUM["bg_main"]
_PAPER_COLOR = MIDNIGHT_TITANIUM["surface"]
_GRID_COLOR = MIDNIGHT_TITANIUM["border"]
_TEXT_PRIMARY = MIDNIGHT_TITANIUM["text_primary"]
_TEXT_SECONDARY = MIDNIGHT_TITANIUM["text_secondary"]
_MODE_COLORS = MODE_COLORS


def _apply_dark_layout(fig: go.Figure, title: str, height: int = 500) -> go.Figure:
    fig.update_layout(
        template=_DARK_TEMPLATE,
        title=dict(
            text=title,
            font=dict(family=FONT_STACK, size=14, color=_TEXT_PRIMARY),
            x=0.01,
            xanchor="left",
            y=0.97,
            yanchor="top",
        ),
        font=dict(family=FONT_STACK, size=12, color=_TEXT_SECONDARY),
        paper_bgcolor=_PAPER_COLOR,
        plot_bgcolor=_BG_COLOR,
        height=height,
        margin=dict(l=48, r=24, t=54, b=82),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.18,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(16, 27, 45, 0.72)",
            bordercolor=_GRID_COLOR,
            borderwidth=1,
            font=dict(family=FONT_STACK, size=11, color=_TEXT_PRIMARY),
        ),
        hoverlabel=dict(
            bgcolor=MIDNIGHT_TITANIUM["elevated"],
            bordercolor=MIDNIGHT_TITANIUM["accent_primary"],
            font=dict(family=FONT_STACK, size=12, color=_TEXT_PRIMARY),
        ),
    )
    fig.update_xaxes(
        gridcolor=_GRID_COLOR,
        zerolinecolor=_GRID_COLOR,
        tickfont=dict(color=_TEXT_SECONDARY),
        title_font=dict(color=_TEXT_PRIMARY, size=12),
    )
    fig.update_yaxes(
        gridcolor=_GRID_COLOR,
        zerolinecolor=_GRID_COLOR,
        tickfont=dict(color=_TEXT_SECONDARY),
        title_font=dict(color=_TEXT_PRIMARY, size=12),
    )
    return fig


def make_road_network_figure(network: RoadNetwork, title: str | None = None) -> go.Figure:
    """Render RoadNetwork lane centerlines, boundaries, crosswalks, and controls."""
    fig = go.Figure()
    for idx, lane in enumerate(network.lanes.values()):
        cl = lane.centerline
        fig.add_trace(
            go.Scatter(
                x=cl[:, 0],
                y=cl[:, 1],
                mode="lines",
                line=dict(color="#38BDF8" if not lane.is_intersection else "#FBBF24", width=2),
                name="Intersection Lane" if lane.is_intersection else "Road Lane",
                legendgroup="int" if lane.is_intersection else "road",
                showlegend=bool(idx < 2),
                hovertext=f"{lane.lane_id} (succ={len(lane.successors)})",
            )
        )
        if lane.left_boundary is not None:
            fig.add_trace(
                go.Scatter(
                    x=lane.left_boundary[:, 0],
                    y=lane.left_boundary[:, 1],
                    mode="lines",
                    line=dict(color="rgba(200,200,200,0.28)", width=1, dash="dot"),
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
        if lane.right_boundary is not None:
            fig.add_trace(
                go.Scatter(
                    x=lane.right_boundary[:, 0],
                    y=lane.right_boundary[:, 1],
                    mode="lines",
                    line=dict(color="rgba(200,200,200,0.28)", width=1, dash="dot"),
                    showlegend=False,
                    hoverinfo="skip",
                )
            )

    for ctrl in network.controls:
        color = "#EF5350" if ctrl.control_type == "stop_sign" else ("#66BB6A" if ctrl.control_type == "traffic_light" else "#FFEE58")
        fig.add_trace(
            go.Scatter(
                x=[float(ctrl.position[0])],
                y=[float(ctrl.position[1])],
                mode="markers",
                marker=dict(size=10, color=color, symbol="diamond"),
                name=ctrl.control_type,
                hovertext=f"{ctrl.control_id} ({ctrl.control_type})",
            )
        )

    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    fig.update_xaxes(title_text="X (meters)")
    fig.update_yaxes(title_text="Y (meters)")
    return _apply_dark_layout(fig, title or f"Road Layout: {network.layout_name}", height=540)


def make_canonical_scene_figure(
    agent_hist: np.ndarray,       # [A, T_obs, 9]
    agent_hist_mask: np.ndarray,  # [A, T_obs]
    agent_future: np.ndarray,     # [A, T_pred, 2]
    agent_future_mask: np.ndarray,  # [A, T_pred]
    agent_type: np.ndarray,       # [A]
    lane_polylines: np.ndarray,   # [L, P, 8]
    lane_mask: np.ndarray,        # [L, P]
    focal_index: int,
    selected_agent: int | None = None,
    pred_output: PredictionOutput | None = None,
    obs_step_limit: int | None = None,
    title: str = "Scene & 6-Mode Trajectory Forecast",
) -> go.Figure:
    """Render focal-frame lanes, agent histories, ground truth, and K=6 predicted modes."""
    fig = go.Figure()
    target_agent = focal_index if selected_agent is None else selected_agent

    # 1. Lane polylines
    for li in range(lane_polylines.shape[0]):
        pts = lane_polylines[li, lane_mask[li], :2]
        if len(pts) < 2:
            continue
        fig.add_trace(
            go.Scatter(
                x=pts[:, 0],
                y=pts[:, 1],
                mode="lines",
                line=dict(color="rgba(148, 163, 184, 0.32)", width=1.2),
                showlegend=False,
                hoverinfo="skip",
            )
        )

    # 2. All active agents (history + current marker)
    active_agents = np.flatnonzero(agent_hist_mask.any(axis=-1))
    for ai in active_agents:
        vm = agent_hist_mask[ai]
        if obs_step_limit is not None:
            vm = vm[:obs_step_limit]
            hist_xy = agent_hist[ai, :obs_step_limit, :2][vm]
        else:
            hist_xy = agent_hist[ai, vm, :2]
        if len(hist_xy) == 0:
            continue
        is_target = bool(ai == target_agent)
        first_other = bool(ai == active_agents[0] and not is_target)
        atype = int(agent_type[ai])
        marker_sym = "circle" if atype == int(AgentType.PEDESTRIAN) else "square"
        hist_color = "#F8FAFC" if is_target else "#64748B"
        marker_color = "#38BDF8" if is_target else "#7C8FA6"
        fig.add_trace(
            go.Scatter(
                x=hist_xy[:, 0],
                y=hist_xy[:, 1],
                mode="lines",
                line=dict(color=hist_color, width=3.0 if is_target else 1.3),
                name="Selected Agent History" if is_target else ("Other Agents" if first_other else None),
                showlegend=bool(is_target or first_other),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[hist_xy[-1, 0]],
                y=[hist_xy[-1, 1]],
                mode="markers",
                marker=dict(
                    size=12 if is_target else 7,
                    color=marker_color,
                    symbol=marker_sym,
                    line=dict(color="#F8FAFC", width=1.5 if is_target else 0.5),
                ),
                showlegend=False,
                hovertext=f"Agent {ai} ({AgentType(atype).name})",
            )
        )

    # 3. Ground truth future for target agent
    gt_mask = agent_future_mask[target_agent]
    if gt_mask.any():
        gt_xy = agent_future[target_agent, gt_mask]
        fig.add_trace(
            go.Scatter(
                x=gt_xy[:, 0],
                y=gt_xy[:, 1],
                mode="lines+markers",
                line=dict(color="#34D399", width=2.8, dash="dash"),
                marker=dict(size=4.5, color="#34D399"),
                name="Ground Truth Future",
            )
        )

    # 4. Six predicted modes + probabilities
    if pred_output is not None:
        traj_k = pred_output.trajectories[0, target_agent].detach().cpu().float().numpy()  # [K, T, 2]
        probs = pred_output.mode_probs[0, target_agent].detach().cpu().float().numpy()    # [K]
        order = np.argsort(-probs)
        for rank, ki in enumerate(order):
            c = _MODE_COLORS[rank % len(_MODE_COLORS)]
            pts = traj_k[ki]
            fig.add_trace(
                go.Scatter(
                    x=pts[:, 0],
                    y=pts[:, 1],
                    mode="lines+markers",
                    line=dict(color=c, width=3.0 if rank == 0 else 1.8),
                    marker=dict(size=4 if rank == 0 else 3, color=c),
                    name=f"Mode {ki} (p={probs[ki]:.2f})",
                )
            )

    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    fig.update_xaxes(title_text="Focal X (m)", range=[-60, 90])
    fig.update_yaxes(title_text="Focal Y (m)", range=[-60, 60])
    return _apply_dark_layout(fig, title, height=580)


def make_multiseed_bar_figure(agg_df: pd.DataFrame, metric_col: str, ylabel: str) -> go.Figure:
    fig = go.Figure()
    means = agg_df[f"{metric_col}_mean"].to_numpy(dtype=float)
    stds = agg_df[f"{metric_col}_std"].to_numpy(dtype=float)
    fig.add_trace(
        go.Bar(
            x=agg_df["model"],
            y=means,
            error_y=dict(type="data", array=stds, visible=True, color=_TEXT_SECONDARY),
            marker_color=["#60A5FA", "#F59E0B", "#2DD4BF"][: len(agg_df)],
            text=[f"{m:.3f}±{s:.3f}" for m, s in zip(means, stds)],
            textposition="outside",
            textfont=dict(color=_TEXT_PRIMARY, size=11),
        )
    )
    fig.update_yaxes(title_text=ylabel)
    return _apply_dark_layout(fig, f"3-Seed Mean ± Std: {ylabel}", height=410)


def make_ablation_figure(ab_df: pd.DataFrame, metric_col: str = "focal_minADE@6") -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=ab_df["model"],
            y=ab_df[metric_col],
            marker_color=["#2DD4BF", "#FB7185", "#38BDF8", "#A78BFA"][: len(ab_df)],
            text=[f"{v:.3f}" for v in ab_df[metric_col]],
            textposition="outside",
            textfont=dict(color=_TEXT_PRIMARY, size=11),
        )
    )
    fig.update_yaxes(title_text=metric_col)
    return _apply_dark_layout(fig, f"Ablation Study ({metric_col})", height=410)


def make_calibration_figure(cal_dict: dict[str, Any], model_name: str) -> go.Figure:
    exp = cal_dict["expected_confidences"]
    obs = cal_dict["observed_fractions"]
    ece = cal_dict.get("ece", float("nan"))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color="#91A2B8", dash="dash"), name="Perfect Calibration"))
    fig.add_trace(go.Scatter(x=exp, y=obs, mode="lines+markers", line=dict(color="#38BDF8", width=2.8), marker=dict(size=7, color="#2DD4BF"), name=f"{model_name} (ECE={ece:.3f})"))
    fig.update_xaxes(title_text="Expected Confidence", range=[0, 1])
    fig.update_yaxes(title_text="Observed Fraction", range=[0, 1])
    return _apply_dark_layout(fig, f"Reliability Diagram — {model_name}", height=420)


def make_training_curves_figure(history_rows: list[dict[str, Any]], title: str) -> go.Figure:
    epochs = [r.get("epoch", i + 1) for i, r in enumerate(history_rows)]
    tr_loss = [r.get("train_loss") for r in history_rows]
    va_loss = [r.get("val_loss") for r in history_rows]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=epochs, y=tr_loss, mode="lines+markers", name="Train Loss", line=dict(color="#38BDF8", width=2.4)))
    fig.add_trace(go.Scatter(x=epochs, y=va_loss, mode="lines+markers", name="Val Loss", line=dict(color="#2DD4BF", width=2.4)))
    fig.update_xaxes(title_text="Epoch")
    fig.update_yaxes(title_text="Loss")
    return _apply_dark_layout(fig, title, height=390)


def make_scenario_comparison_figure(scen_df: pd.DataFrame, metric_col: str = "minADE@6") -> go.Figure:
    fig = go.Figure()
    palette = ["#38BDF8", "#2DD4BF", "#A78BFA", "#F59E0B"]
    for idx, (m_name, grp) in enumerate(scen_df.groupby("model")):
        fig.add_trace(
            go.Bar(
                x=grp["scenario_tag"],
                y=grp[metric_col],
                name=m_name,
                marker_color=palette[idx % len(palette)],
            )
        )
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text=metric_col)
    return _apply_dark_layout(fig, f"Scenario-Wise {metric_col}", height=450)
