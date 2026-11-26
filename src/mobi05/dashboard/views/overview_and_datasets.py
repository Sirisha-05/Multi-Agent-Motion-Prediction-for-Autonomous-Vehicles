"""Pages 1 & 9: Research Overview and Dataset Explorer."""

from __future__ import annotations

import json
import pandas as pd
import streamlit as st

from mobi05.core.device import get_gpu_memory_info
from mobi05.dashboard.data_loader import (
    get_carla_status,
    load_ablation_table,
    load_multiseed_tables,
    load_npz_split,
    load_splits_manifest,
)
from mobi05.dashboard.theme import (
    render_page_header,
    render_provenance_card,
    render_section_header,
)


def render_research_overview() -> None:
    render_page_header(
        "MOBI-05 — Multi-Agent Motion Prediction Research Platform",
        "Interaction-aware 6-mode trajectory forecasting with uncertainty calibration, "
        "safety proximity diagnostics, and strict dataset provenance separation.",
        badge="Midnight Titanium · Research Lab",
        badge_tone="cyan",
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Argoverse 2 Subset", "2,000 scenes", "1,600 train / 200 val / 200 test")
    c2.metric("Synthetic Studio", "390 scenes", "13 scenarios (SYNTHETIC)")
    c3.metric("Prediction Modes", "K = 6", "5.0s obs → 6.0s future @ 10 Hz")
    gpu = get_gpu_memory_info()
    short_gpu = gpu.device_name.replace("NVIDIA GeForce ", "")
    c4.metric(
        "Compute Device",
        short_gpu,
        f"{gpu.total_mb:.0f} MiB VRAM" if gpu.available else "CPU mode",
    )

    render_section_header(
        "Held-Out Official Argoverse 2 Test Benchmark",
        "200 official test scenes evaluated across 3 random seeds (42, 123, 2026).",
    )
    agg_df, _ = load_multiseed_tables()
    if agg_df is not None:
        cols = ["model", "n_seeds", "focal_minADE@6", "focal_minFDE@6", "focal_MR@6", "NLL", "ECE", "Latency_ms", "Params"]
        st.dataframe(agg_df[[c for c in cols if c in agg_df.columns]], width="stretch", hide_index=True)
    else:
        st.warning("Phase 5 multi-seed benchmark CSV not found.")

    render_section_header(
        "Data Provenance & Separation Policy",
        "Strict isolation between real-world, synthetic, and simulator datasets.",
    )
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        render_provenance_card(
            "Argoverse 2 Motion Forecasting",
            "REAL DATA",
            "<code>data/processed/argoverse2/</code><br><br>"
            "Official <code>train</code> (1,600), <code>val</code> (200), and held-out <code>test</code> "
            "(200 + released annotations). Never mixed with synthetic or CARLA.",
            tone="cyan",
        )
    with col_b:
        render_provenance_card(
            "Road Studio Scenarios",
            "SYNTHETIC",
            "<code>data/processed/synthetic_smoke/</code><br><br>"
            "390 deterministic scenes across 6 road layouts and 13 scenarios. Explicitly labeled <code>SYNTHETIC</code>.",
            tone="warning",
        )
    with col_c:
        carla = get_carla_status()
        if carla["raw_trace_count"] > 0:
            render_provenance_card(
                "CARLA Simulator Traces",
                "SIMULATOR READY",
                f"{carla['raw_trace_count']} recorded trace(s) found in <code>data/raw/carla_traces/</code>.",
                tone="success",
            )
        else:
            render_provenance_card(
                "CARLA Simulator Traces",
                "UNAVAILABLE",
                "CARLA server not installed; 0 genuine traces recorded. No CARLA metrics fabricated.",
                tone="error",
            )


def render_dataset_explorer() -> None:
    render_page_header(
        "Dataset Explorer",
        "Inspect Synthetic Studio, Real Argoverse 2, and CARLA datasets separately.",
        badge="Provenance Inspector",
        badge_tone="teal",
    )

    source = st.radio(
        "Select Dataset Source",
        options=["argoverse2", "synthetic", "carla"],
        format_func=lambda s: {
            "argoverse2": "REAL — Argoverse 2 Motion Forecasting",
            "synthetic": "SYNTHETIC — Studio Scenario Laboratory",
            "carla": "SIMULATOR — CARLA Traces",
        }[s],
        horizontal=True,
    )

    if source == "carla":
        carla = get_carla_status()
        if carla["processed_npz_count"] == 0:
            st.warning(
                "No processed CARLA NPZ splits exist at `data/processed/carla/`. "
                "CARLA is not installed and zero genuine CARLA traces have been recorded."
            )
            st.json(carla)
            return

    splits_json = load_splits_manifest(source)
    if splits_json:
        with st.expander("Split Manifest (`splits.json`)", expanded=False):
            st.json({k: v for k, v in splits_json.items() if k != "splits"})

    split_name = st.selectbox("Split", ["val", "test", "train"])
    if split_name == "test" and source == "argoverse2":
        st.info("Official Argoverse 2 `test` split (200 scenes) — held-out evaluation only.")

    arrays, manifest = load_npz_split(source, split_name)
    if arrays is None:
        st.warning(f"Split `{split_name}.npz` not found for source `{source}`.")
        return

    n_scenes = arrays["agent_hist"].shape[0]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Scenes", n_scenes)
    m2.metric("Agent Tensor", str(arrays["agent_hist"].shape))
    m3.metric("Future Tensor", str(arrays["agent_future"].shape))
    m4.metric("Lane Tensor", str(arrays["lane_polylines"].shape))

    if manifest:
        df_m = pd.DataFrame([
            {
                "scene_id": m.get("scene_id"),
                "source": m.get("source"),
                "is_synthetic": m.get("is_synthetic"),
                "official_split": m.get("official_split", split_name),
                "city_or_scenario": m.get("city", m.get("primary_scenario", "unknown")),
                "n_agents": len(m.get("agent_ids", [])),
            }
            for m in manifest
        ])
        st.dataframe(df_m, width="stretch", height=360)
        st.download_button(
            "Download Split Manifest (JSON)",
            data=json.dumps(manifest, indent=2),
            file_name=f"{source}_{split_name}_manifest.json",
            mime="application/json",
        )
