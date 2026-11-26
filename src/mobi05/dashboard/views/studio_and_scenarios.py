"""Pages 2 & 3: Road Environment Studio and Scenario Laboratory."""

from __future__ import annotations

import json
import streamlit as st

from mobi05.adapters.vectorizer import TrajectoryVectorizer, VectorizerConfig
from mobi05.core.schemas import TrafficLightState
from mobi05.dashboard.plotting_plotly import make_canonical_scene_figure, make_road_network_figure
from mobi05.dashboard.theme import render_page_header
from mobi05.studio.layouts import build_layout
from mobi05.studio.road_elements import validate_road_network
from mobi05.studio.scenarios import ALL_SCENARIOS, generate_scenario

LAYOUT_NAMES = [
    "straight_multilane",
    "curved_road",
    "four_way_intersection",
    "t_junction",
    "roundabout",
    "merging_lane",
]


def render_road_studio() -> None:
    render_page_header(
        "Road Environment Studio",
        "Interactive road layouts, lane connectivity graphs, crosswalks, and traffic controls (SYNTHETIC).",
        badge="SYNTHETIC · Geometry Studio",
        badge_tone="warning",
    )

    c1, c2 = st.columns([1, 1])
    with c1:
        layout_name = st.selectbox("Road Layout", LAYOUT_NAMES)
    with c2:
        signal = st.selectbox("Traffic Signal State", ["GREEN", "YELLOW", "RED"])

    network = build_layout(layout_name, signal_state=TrafficLightState[signal])
    issues = validate_road_network(network)

    m1, m2, m3 = st.columns(3)
    m1.metric("Lane Segments", len(network.lanes))
    m2.metric("Traffic Controls", len(network.controls))
    m3.metric("Geometry Validation", "VALID" if not issues else f"{len(issues)} issue(s)")

    if issues:
        st.error("\n".join(issues))

    fig = make_road_network_figure(network)
    st.plotly_chart(fig, width="stretch")


def render_scenario_laboratory() -> None:
    render_page_header(
        "Scenario Laboratory",
        "Deterministic synthetic traffic scenario generator (8 primary + 5 extensible scenarios).",
        badge="SYNTHETIC · Scenario Lab",
        badge_tone="warning",
    )

    st.warning("SYNTHETIC DATA ONLY — generated scenes are explicitly labeled `is_synthetic=True`.")

    c1, c2, c3 = st.columns([2, 1, 1])
    with c1:
        scen_name = st.selectbox("Scenario", list(ALL_SCENARIOS))
    with c2:
        seed = st.number_input("Seed", min_value=0, max_value=99999, value=42, step=1)
    with c3:
        obs_step = st.slider("Playback Obs Step", min_value=5, max_value=50, value=50, step=1)

    raw = generate_scenario(name=scen_name, seed=int(seed))
    vec = TrajectoryVectorizer(VectorizerConfig())
    canon = vec.vectorize(raw)

    m1, m2, m3 = st.columns(3)
    m1.metric("Scene ID", canon.scene_id)
    m2.metric("Active Agents", int(canon.agent_hist_mask.any(axis=-1).sum()))
    m3.metric("Source Label", "SYNTHETIC")

    fig = make_canonical_scene_figure(
        canon.agent_hist,
        canon.agent_hist_mask,
        canon.agent_future,
        canon.agent_future_mask,
        canon.agent_type,
        canon.lane_polylines,
        canon.lane_mask,
        canon.focal_index,
        obs_step_limit=obs_step,
        title=f"Scenario: {scen_name} (seed={seed}, SYNTHETIC)",
    )
    st.plotly_chart(fig, width="stretch")

    st.download_button(
        "Export Scenario Metadata (JSON)",
        data=json.dumps({
            "scene_id": canon.scene_id,
            "source": canon.source,
            "is_synthetic": canon.is_synthetic,
            "scenario_tags": canon.scenario_tags,
            "agent_ids": canon.agent_ids,
        }, indent=2),
        file_name=f"{canon.scene_id}.json",
        mime="application/json",
    )
