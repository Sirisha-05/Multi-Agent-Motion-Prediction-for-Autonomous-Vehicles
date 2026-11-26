"""Pages 5 & 6: Model Comparison and Research Evaluation (3-seed, ablations, scenario-wise)."""

from __future__ import annotations

import streamlit as st

from mobi05.dashboard.data_loader import (
    load_ablation_table,
    load_multiseed_tables,
    load_scenario_table,
)
from mobi05.dashboard.plotting_plotly import (
    make_ablation_figure,
    make_multiseed_bar_figure,
    make_scenario_comparison_figure,
)
from mobi05.dashboard.theme import render_page_header


def render_model_comparison() -> None:
    render_page_header(
        "Model Comparison (Argoverse 2 Held-Out Test)",
        "3-seed benchmark (seeds 42, 123, 2026) on 200 official Argoverse 2 test scenes.",
        badge="HELD-OUT TEST · 3 SEEDS",
        badge_tone="cyan",
    )

    agg_df, per_seed_df = load_multiseed_tables()
    if agg_df is None:
        st.warning("Multi-seed benchmark table not found.")
        return

    scope = st.radio("Evaluation Scope", ["Focal Agent (200 agents)", "All Valid Agents (629 agents)"], horizontal=True)
    if scope.startswith("Focal"):
        cols = ["model", "n_seeds", "focal_ADE", "focal_FDE", "focal_minADE@6", "focal_minFDE@6", "focal_MR@6", "NLL", "ECE", "Latency_ms", "Params"]
        metric_key = st.selectbox("Plot Metric", ["focal_minADE@6", "focal_minFDE@6", "focal_MR@6", "NLL", "ECE", "Latency_ms"])
    else:
        cols = ["model", "n_seeds", "all_ADE", "all_FDE", "all_minADE@6", "all_minFDE@6", "all_MR@6", "NLL", "ECE", "Latency_ms", "Params"]
        metric_key = st.selectbox("Plot Metric", ["all_minADE@6", "all_minFDE@6", "all_MR@6"])

    st.dataframe(agg_df[[c for c in cols if c in agg_df.columns]], width="stretch", hide_index=True)
    st.plotly_chart(make_multiseed_bar_figure(agg_df, metric_key, metric_key), width="stretch")

    if per_seed_df is not None:
        with st.expander("Per-Seed Breakdown (seeds 42, 123, 2026)"):
            st.dataframe(per_seed_df, width="stretch", hide_index=True)


def render_research_evaluation() -> None:
    render_page_header(
        "Research Evaluation — Ablations & Scenario-Wise Breakdown",
        "Protocol: single-mode ADE/FDE uses argmax(mode_probs); MissRate@6 uses 2.0 m FDE threshold.",
        badge="Ablations & Scenarios",
        badge_tone="teal",
    )

    tab1, tab2 = st.tabs(["Ablation Studies (seed=42)", "Scenario-Wise Evaluation"])

    with tab1:
        ab_df = load_ablation_table()
        if ab_df is None:
            st.warning("Ablation table not found.")
        else:
            st.dataframe(
                ab_df[["model", "focal_minADE@6", "focal_minFDE@6", "focal_MR@6", "NLL", "ECE", "Brier", "Entropy"]],
                width="stretch",
                hide_index=True,
            )
            ab_metric = st.selectbox("Ablation Plot Metric", ["focal_minADE@6", "focal_minFDE@6", "NLL", "ECE"])
            st.plotly_chart(make_ablation_figure(ab_df, ab_metric), width="stretch")

    with tab2:
        scen_df = load_scenario_table()
        if scen_df is None:
            st.warning("Scenario-wise evaluation table not found.")
        else:
            all_tags = sorted(scen_df["scenario_tag"].unique())
            selected_tags = st.multiselect("Filter Scenario Tags", all_tags, default=[t for t in all_tags if not t.startswith("city_")])
            filt = scen_df[scen_df["scenario_tag"].isin(selected_tags)] if selected_tags else scen_df
            st.dataframe(filt, width="stretch", hide_index=True)
            scen_metric = st.selectbox("Scenario Metric", ["minADE@6", "minFDE@6", "MissRate@6", "ADE", "FDE"])
            st.plotly_chart(make_scenario_comparison_figure(filt, scen_metric), width="stretch")
