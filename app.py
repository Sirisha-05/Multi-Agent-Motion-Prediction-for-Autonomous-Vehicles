"""MOBI-05 Interactive Research Dashboard (Phase 7).

Run from repository root:
    streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from mobi05.dashboard.data_loader import get_carla_status
from mobi05.dashboard.theme import inject_midnight_titanium_css
from mobi05.dashboard.views.evaluation_and_comparison import (
    render_model_comparison,
    render_research_evaluation,
)
from mobi05.dashboard.views.overview_and_datasets import (
    render_dataset_explorer,
    render_research_overview,
)
from mobi05.dashboard.views.prediction_explorer import render_motion_prediction_explorer
from mobi05.dashboard.views.safety_experiments_carla import (
    render_carla_status,
    render_experiment_manager,
    render_safety_and_uncertainty,
)
from mobi05.dashboard.views.studio_and_scenarios import (
    render_road_studio,
    render_scenario_laboratory,
)

PAGES = {
    "1. Research Overview": render_research_overview,
    "2. Road Environment Studio": render_road_studio,
    "3. Scenario Laboratory": render_scenario_laboratory,
    "4. Motion Prediction Explorer": render_motion_prediction_explorer,
    "5. Model Comparison": render_model_comparison,
    "6. Research Evaluation": render_research_evaluation,
    "7. Safety & Uncertainty Analysis": render_safety_and_uncertainty,
    "8. Experiment Manager": render_experiment_manager,
    "9. Dataset Explorer": render_dataset_explorer,
    "10. CARLA Integration Status": render_carla_status,
}


def main() -> None:
    st.set_page_config(
        page_title="MOBI-05 — Autonomous Vehicle Motion Prediction",
        page_icon="🚗",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    inject_midnight_titanium_css()

    with st.sidebar:
        st.markdown(
            """
            <div style="padding: 0.25rem 0 0.75rem 0; border-bottom: 1px solid #2A3C53; margin-bottom: 0.85rem;">
                <div style="font-size: 0.72rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: #38BDF8;">
                    Autonomous Driving Lab
                </div>
                <div style="font-size: 1.3rem; font-weight: 700; color: #F1F5F9; margin-top: 0.15rem;">
                    MOBI-05 Research
                </div>
                <div style="font-size: 0.82rem; color: #B6C4D6; margin-top: 0.1rem;">
                    Multi-Agent Trajectory Forecasting
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        choice = st.radio("Navigation", list(PAGES.keys()), label_visibility="collapsed")
        st.markdown("---")
        carla = get_carla_status()
        carla_badge = (
            "<span style='color:#34D399; font-weight:600;'>Ready</span>"
            if carla["raw_trace_count"] > 0
            else "<span style='color:#FB7185; font-weight:600;'>Unavailable (0 traces)</span>"
        )
        st.markdown(
            f"""
            <div style="background:#17263B; border:1px solid #2A3C53; border-radius:12px; padding:0.75rem 0.9rem; font-size:0.8rem; color:#B6C4D6; line-height:1.55;">
                <div><strong style="color:#F1F5F9;">Datasets:</strong> <span style="color:#38BDF8;">AV2 (Real)</span> · <span style="color:#FBBF24;">Studio (Synthetic)</span></div>
                <div style="margin-top:0.25rem;"><strong style="color:#F1F5F9;">CARLA:</strong> {carla_badge}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    PAGES[choice]()


if __name__ == "__main__":
    main()
