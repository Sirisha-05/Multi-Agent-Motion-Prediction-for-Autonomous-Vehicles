"""Page 4: Motion Prediction Explorer — live 6-mode inference on real AV2 or synthetic scenes."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
import torch

from mobi05.core.schemas import SceneBatch
from mobi05.dashboard.data_loader import (
    discover_checkpoints,
    load_model_for_inference,
    load_npz_split,
    load_synthetic_demo_scene,
)
from mobi05.dashboard.plotting_plotly import make_canonical_scene_figure
from mobi05.dashboard.theme import render_page_header, render_section_header
from mobi05.evaluation.metrics import ade, fde, min_ade_k, min_fde_k
from mobi05.studio.scenarios import ALL_SCENARIOS


@st.cache_resource(show_spinner=False)
def _cached_model(model_type: str, ckpt_path: str | None) -> torch.nn.Module:
    return load_model_for_inference(model_type, ckpt_path, device="cpu")


def render_motion_prediction_explorer() -> None:
    render_page_header(
        "Motion Prediction Explorer",
        "Run live 6-mode trajectory forecasting on held-out Argoverse 2 or Synthetic scenes.",
        badge="Live Inference · K=6 Modes",
        badge_tone="cyan",
    )

    has_av2 = load_npz_split("argoverse2", "test")[0] is not None
    source_options = ["argoverse2", "synthetic", "synthetic_demo"] if has_av2 else ["synthetic_demo", "argoverse2", "synthetic"]
    source_labels = {
        "argoverse2": "Argoverse 2 (Held-Out)",
        "synthetic": "Synthetic Studio (NPZ)",
        "synthetic_demo": "Synthetic Demo (In-Memory)",
    }

    c1, c2, c3 = st.columns(3)
    with c1:
        source = st.selectbox("Dataset Source", source_options, format_func=lambda s: source_labels[s])
    with c2:
        if source == "synthetic_demo":
            demo_scenario = st.selectbox("Demo Scenario (SYNTHETIC)", list(ALL_SCENARIOS))
            split = "demo"
        else:
            split = st.selectbox("Split", ["test", "val"] if source == "argoverse2" else ["test", "val", "train"])
    with c3:
        model_type = st.selectbox("Model Architecture", ["interaction_transformer", "social_lstm", "constant_velocity"])

    if source == "synthetic_demo":
        st.warning(
            "**SYNTHETIC DEMO MODE (In-Memory Studio):** Scene generated on the fly (`is_synthetic=True`). "
            "These are interactive demo trajectories only and are **NOT** Argoverse 2 or CARLA experimental results."
        )
        demo_seed = st.number_input("Demo Seed", min_value=0, max_value=99999, value=42, step=1)
        arrays, manifest = load_synthetic_demo_scene(demo_scenario, int(demo_seed))
    else:
        arrays, manifest = load_npz_split(source, split)
        if arrays is None:
            st.warning(
                f"Dataset split `{source}/{split}.npz` is not present locally (`data/processed/` is excluded from GitHub). "
                "Switch **Dataset Source** to **Synthetic Demo (In-Memory)** above to run live demo predictions without local `.npz` files."
            )
            return

    ckpts = [c for c in discover_checkpoints() if c["model_type"] == model_type and c["has_best"]]
    ckpt_path = None
    if model_type != "constant_velocity":
        if not ckpts:
            st.warning(
                f"No trained checkpoints found locally for `{model_type}` (`artifacts/checkpoints/` is excluded from GitHub). "
                "Select **`constant_velocity`** in **Model Architecture** to run the 0-parameter kinematic baseline without a checkpoint."
            )
            return
        ckpt_names = [c["name"] for c in ckpts]
        default_idx = next((i for i, n in enumerate(ckpt_names) if "av2_s42" in n), 0)
        chosen_name = st.selectbox("Checkpoint", ckpt_names, index=default_idx)
        ckpt_path = next(c["best_pt"] for c in ckpts if c["name"] == chosen_name)

    n_scenes = arrays["agent_hist"].shape[0]
    s1, s2, s3 = st.columns([2, 1, 1])
    with s1:
        if n_scenes > 1:
            scene_idx = st.slider("Scene Index", min_value=0, max_value=n_scenes - 1, value=0)
        else:
            scene_idx = 0
            st.caption(f"Scene: `{manifest[0].get('scene_id', 'demo_scene')}` (1 scene)")
    with s2:
        obs_limit = st.slider("Obs Playback Step", min_value=5, max_value=50, value=50)
    with s3:
        active_agents = np.flatnonzero(arrays["agent_hist_mask"][scene_idx].any(axis=-1))
        focal_idx = int(arrays["focal_index"][scene_idx])
        agent_options = active_agents.tolist()
        default_a = agent_options.index(focal_idx) if focal_idx in agent_options else 0
        sel_agent = st.selectbox(
            "Target Agent",
            options=agent_options,
            index=default_a,
            format_func=lambda i: f"Agent {i} (FOCAL)" if i == focal_idx else f"Agent {i}",
        )

    batch = SceneBatch(
        agent_hist=torch.from_numpy(arrays["agent_hist"][scene_idx:scene_idx + 1]),
        agent_type=torch.from_numpy(arrays["agent_type"][scene_idx:scene_idx + 1]),
        agent_hist_mask=torch.from_numpy(arrays["agent_hist_mask"][scene_idx:scene_idx + 1]),
        agent_future=torch.from_numpy(arrays["agent_future"][scene_idx:scene_idx + 1]),
        agent_future_mask=torch.from_numpy(arrays["agent_future_mask"][scene_idx:scene_idx + 1]),
        focal_index=torch.from_numpy(arrays["focal_index"][scene_idx:scene_idx + 1]),
        lane_polylines=torch.from_numpy(arrays["lane_polylines"][scene_idx:scene_idx + 1]),
        lane_mask=torch.from_numpy(arrays["lane_mask"][scene_idx:scene_idx + 1]),
        lane_center=torch.from_numpy(arrays["lane_center"][scene_idx:scene_idx + 1]),
        lane_heading=torch.from_numpy(arrays["lane_heading"][scene_idx:scene_idx + 1]),
    )

    model = _cached_model(model_type, ckpt_path)
    with torch.no_grad():
        output = model(batch)

    scene_label = manifest[scene_idx].get("scene_id", f"scene_{scene_idx}") if scene_idx < len(manifest) else f"scene_{scene_idx}"
    fig = make_canonical_scene_figure(
        arrays["agent_hist"][scene_idx],
        arrays["agent_hist_mask"][scene_idx],
        arrays["agent_future"][scene_idx],
        arrays["agent_future_mask"][scene_idx],
        arrays["agent_type"][scene_idx],
        arrays["lane_polylines"][scene_idx],
        arrays["lane_mask"][scene_idx],
        focal_idx,
        selected_agent=sel_agent,
        pred_output=output,
        obs_step_limit=obs_limit,
        title=f"{scene_label} ({source.upper()} / {split}) — {model_type}",
    )
    st.plotly_chart(fig, width="stretch")

    # Per-agent metrics for selected agent
    pred_k = output.trajectories[0, sel_agent:sel_agent + 1].numpy()
    probs = output.mode_probs[0, sel_agent].numpy()
    top_k = int(np.argmax(probs))
    tgt = arrays["agent_future"][scene_idx, sel_agent:sel_agent + 1]
    msk = arrays["agent_future_mask"][scene_idx, sel_agent:sel_agent + 1]

    if msk.any():
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Top-Mode ADE", f"{ade(pred_k[:, top_k], tgt, msk):.3f} m")
        m2.metric("Top-Mode FDE", f"{fde(pred_k[:, top_k], tgt, msk):.3f} m")
        m3.metric("minADE@6", f"{min_ade_k(pred_k, tgt, msk):.3f} m")
        m4.metric("minFDE@6", f"{min_fde_k(pred_k, tgt, msk):.3f} m")
    else:
        st.info("Selected neighbor agent has no future ground-truth mask in this scene.")

    render_section_header("Predicted Mode Distribution", "Sorted descending by predicted mode probability.")
    mode_df = pd.DataFrame({
        "Mode": list(range(len(probs))),
        "Probability": probs,
        "Final X (m)": pred_k[0, :, -1, 0],
        "Final Y (m)": pred_k[0, :, -1, 1],
    }).sort_values("Probability", ascending=False)
    st.dataframe(mode_df, width="stretch", hide_index=True)
