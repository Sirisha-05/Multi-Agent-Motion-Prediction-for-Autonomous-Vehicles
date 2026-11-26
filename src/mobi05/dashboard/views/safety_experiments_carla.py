"""Pages 7, 8 & 10: Safety & Uncertainty, Experiment Manager, and CARLA Status."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from mobi05.adapters.carla_adapter import CarlaAdapter
from mobi05.dashboard.data_loader import (
    discover_checkpoints,
    get_carla_status,
    load_ablation_table,
    load_eval_json,
    load_failure_cases,
    load_history_jsonl,
    load_json_safe,
    load_multiseed_tables,
    load_safety_table,
    load_scenario_table,
)
from mobi05.dashboard.plotting_plotly import (
    make_calibration_figure,
    make_road_network_figure,
    make_training_curves_figure,
)
from mobi05.dashboard.theme import render_page_header, render_section_header


def render_safety_and_uncertainty() -> None:
    render_page_header(
        "Safety & Uncertainty Analysis",
        "Geometric proximity diagnostics, bivariate NLL calibration, and top-20 worst failure cases.",
        badge="Calibration & Safety",
        badge_tone="teal",
    )
    st.warning(
        "IMPORTANT DISCLAIMER: Safety metrics below report geometric **PROXIMITY ALERTS** "
        "(center-to-center / bounding-box closeness <= 1.5 m), NOT confirmed vehicle collisions."
    )

    tab1, tab2, tab3 = st.tabs(["Proximity Alerts", "Uncertainty Calibration", "Failure Cases (Top-20 Worst)"])

    with tab1:
        saf_df = load_safety_table()
        if saf_df is not None:
            st.dataframe(saf_df, width="stretch", hide_index=True)
        else:
            st.info("No safety proximity table found.")

    with tab2:
        model_key = st.selectbox("Model (seed=42, AV2 test)", ["interaction_transformer", "social_lstm", "constant_velocity"])
        ev = load_eval_json(model_key, seed=42)
        if ev and "uncertainty" in ev:
            unc = ev["uncertainty"]
            c1, c2, c3 = st.columns(3)
            c1.metric("Bivariate NLL", f"{unc['bivariate_nll']['nll_mean']:.3f}")
            c2.metric("Calibration ECE", f"{unc['calibration']['ece']:.3f}")
            c3.metric("Mean Mode Entropy", f"{unc['mode_probs']['mean_entropy']:.3f}")
            st.plotly_chart(make_calibration_figure(unc["calibration"], model_key), width="stretch")
        else:
            st.info("Uncertainty metrics unavailable for selected model.")

    with tab3:
        fail_model = st.selectbox("Failure Cases Model", ["interaction_transformer", "social_lstm", "constant_velocity"])
        cases = load_failure_cases(fail_model)
        if cases:
            st.dataframe(pd.DataFrame(cases), width="stretch", hide_index=True)
        else:
            st.info("No failure cases exported for this model.")


def render_experiment_manager() -> None:
    render_page_header(
        "Experiment Manager & Export Center",
        "Inspect saved checkpoints, training curves, resolved configs, and export CSV/JSON research tables.",
        badge="Checkpoints & Exports",
        badge_tone="cyan",
    )

    ckpts = discover_checkpoints()
    if not ckpts:
        st.warning("No checkpoints found under `artifacts/checkpoints/`.")
        return

    df_c = pd.DataFrame([
        {
            "checkpoint": c["name"],
            "model": c["model_type"],
            "source": c["dataset_source"],
            "is_synthetic": c["is_synthetic"],
            "seed": c["seed"],
            "epochs": c["epochs_ran"],
            "best_val_loss": c["best_val_loss"],
            "val_minADE@6": c["val_minade"],
            "val_minFDE@6": c["val_minfde"],
            "peak_vram_mb": c["peak_vram_mb"],
        }
        for c in ckpts
    ])
    st.dataframe(df_c, width="stretch", hide_index=True)

    sel_name = st.selectbox("Inspect Checkpoint Curves & Config", [c["name"] for c in ckpts])
    sel = next(c for c in ckpts if c["name"] == sel_name)

    if sel["history_path"]:
        hist_rows = load_history_jsonl(sel["history_path"])
        if hist_rows:
            st.plotly_chart(make_training_curves_figure(hist_rows, f"Training Curves — {sel_name}"), width="stretch")
    if sel["config_path"]:
        with st.expander("Resolved Experiment Configuration"):
            st.json(load_json_safe(Path(sel["config_path"])))

    render_section_header("Research Exports (CSV & JSON)", "Download benchmark, ablation, scenario, and safety tables.")
    agg_df, _ = load_multiseed_tables()
    ab_df = load_ablation_table()
    scen_df = load_scenario_table()
    saf_df = load_safety_table()

    e1, e2, e3, e4 = st.columns(4)
    if agg_df is not None:
        e1.download_button("3-Seed Benchmark (CSV)", agg_df.to_csv(index=False), "multiseed_benchmark.csv", "text/csv")
    if ab_df is not None:
        e2.download_button("Ablations (CSV)", ab_df.to_csv(index=False), "ablations_summary.csv", "text/csv")
    if scen_df is not None:
        e3.download_button("Scenario-Wise (CSV)", scen_df.to_csv(index=False), "scenario_wise_eval.csv", "text/csv")
    if saf_df is not None:
        e4.download_button("Safety Alerts (CSV)", saf_df.to_csv(index=False), "safety_proximity_summary.csv", "text/csv")


def render_carla_status() -> None:
    render_page_header(
        "CARLA Integration Status",
        "Modular CARLA trace architecture (v1.0.0) & offline viewer hook.",
        badge="OFFLINE HOOK · v1.0.0",
        badge_tone="muted",
    )

    status = get_carla_status()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("CARLA Python Package", "Installed" if status["carla_pkg_installed"] else "Not Installed")
    c2.metric("Raw Traces", status["raw_trace_count"])
    c3.metric("Processed Splits", status["processed_npz_count"])
    c4.metric("CARLA Eval Results", "Available" if status["eval_results_available"] else "Unavailable")

    if status["raw_trace_count"] == 0:
        st.info(
            "CARLA server is not installed and 0 genuine CARLA traces exist in `data/raw/carla_traces/`. "
            "No fabricated CARLA results are displayed. Once CARLA 0.9.15 is installed and traces are recorded "
            "via `CarlaScenarioRecorder`, this page will load and inspect them automatically."
        )
    else:
        adapter = CarlaAdapter(trace_dir=status["raw_trace_dir"])
        raw_scenes = adapter.load_raw_scenes()
        st.success(f"Loaded {len(raw_scenes)} genuine CARLA trace(s).")
        sel_idx = st.selectbox("Select CARLA Trace", range(len(raw_scenes)), format_func=lambda i: raw_scenes[i].scene_id)
        st.plotly_chart(make_road_network_figure(raw_scenes[sel_idx].road_network), width="stretch")

    with st.expander("CARLA Integration Architecture & Supported Towns"):
        st.json({
            "supported_towns": ["Town01", "Town03", "Town05"],
            "sampling_hz": 10.0,
            "horizon": "50 obs + 60 pred (110 steps)",
            "trace_schema_version": "1.0.0",
            "adapter_module": "src/mobi05/adapters/carla_adapter.py",
            "recorder_module": "src/mobi05/adapters/carla_recorder.py",
            "eval_script": "scripts/run_carla_eval.py",
        })
