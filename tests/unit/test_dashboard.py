"""Phase 7 unit tests for MOBI-05 Streamlit + Plotly dashboard."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import plotly.graph_objects as go
import pytest
import torch

from mobi05.core.schemas import PredictionOutput, SceneBatch
from mobi05.dashboard.data_loader import (
    ROOT_DIR,
    discover_checkpoints,
    get_carla_status,
    load_ablation_table,
    load_carla_raw_scenes,
    load_eval_json,
    load_failure_cases,
    load_model_for_inference,
    load_multiseed_tables,
    load_npz_split,
    load_safety_table,
    load_scenario_table,
    load_synthetic_demo_scene,
)
from mobi05.dashboard.plotting_plotly import (
    make_ablation_figure,
    make_calibration_figure,
    make_canonical_scene_figure,
    make_multiseed_bar_figure,
    make_road_network_figure,
    make_scenario_comparison_figure,
    make_training_curves_figure,
)
from mobi05.studio.layouts import build_layout


class TestDashboardDataLoaders:
    def test_app_has_all_10_pages(self):
        import app
        assert len(app.PAGES) == 10

    def test_streamlit_apptest_renders_all_10_pages_without_errors(self):
        import app
        from streamlit.testing.v1 import AppTest

        app_path = str(Path(__file__).resolve().parents[2] / "app.py")
        at = AppTest.from_file(app_path, default_timeout=30).run()
        assert not at.exception, f"Initial render exception: {at.exception}"
        rendered_titles = []
        for page_name in app.PAGES:
            at.sidebar.radio[0].set_value(page_name).run()
            assert not at.exception, f"Exception on page {page_name!r}: {at.exception}"
            assert len(at.title) > 0, f"No title rendered on page {page_name!r}"
            rendered_titles.append(at.title[0].value)
        assert len(rendered_titles) == 10

    def test_missing_file_empty_states(self):
        from mobi05.dashboard.data_loader import load_csv_safe, load_json_safe, load_npz_split
        assert load_json_safe(Path("nonexistent_file_123.json")) is None
        assert load_csv_safe(Path("nonexistent_file_123.csv")) is None
        arr, man = load_npz_split("nonexistent_source", "test")
        assert arr is None and man == []

    def test_phase5_tables_load_when_present(self):
        agg_df, per_seed_df = load_multiseed_tables()
        assert agg_df is not None and len(agg_df) == 3
        assert per_seed_df is not None and len(per_seed_df) == 9
        ab_df = load_ablation_table()
        assert ab_df is not None and len(ab_df) == 4
        scen_df = load_scenario_table()
        assert scen_df is not None and len(scen_df) > 0
        saf_df = load_safety_table()
        assert saf_df is not None and len(saf_df) == 3

    def test_checkpoints_and_carla_status(self):
        ckpts = discover_checkpoints()
        assert len(ckpts) >= 2
        carla = get_carla_status()
        assert carla["carla_pkg_installed"] is False
        assert carla["raw_trace_count"] == 14
        assert carla["processed_npz_count"] >= 1
        assert carla["eval_results_available"] is True

    def test_root_dir_and_synthetic_demo_scene(self):
        assert (ROOT_DIR / "configs" / "model" / "cv.yaml").exists()
        arrays, manifest = load_synthetic_demo_scene("straight_driving", seed=42)
        assert arrays["agent_hist"].shape == (1, 32, 50, 9)
        assert arrays["agent_future"].shape == (1, 32, 60, 2)
        assert manifest[0]["source"] == "synthetic"
        assert manifest[0]["is_synthetic"] is True
        assert manifest[0]["demo_only"] is True

    def test_npz_split_and_live_inference_on_av2_test(self):
        arrays, manifest = load_npz_split("argoverse2", "test")
        assert arrays is not None
        assert len(manifest) == 200
        assert manifest[0]["source"] == "argoverse2"
        assert manifest[0]["is_synthetic"] is False

        model = load_model_for_inference(
            "interaction_transformer",
            "artifacts/checkpoints/av2_s42_transformer/best.pt",
            device="cpu",
        )
        batch = SceneBatch(
            agent_hist=torch.from_numpy(arrays["agent_hist"][:1]),
            agent_type=torch.from_numpy(arrays["agent_type"][:1]),
            agent_hist_mask=torch.from_numpy(arrays["agent_hist_mask"][:1]),
            agent_future=torch.from_numpy(arrays["agent_future"][:1]),
            agent_future_mask=torch.from_numpy(arrays["agent_future_mask"][:1]),
            focal_index=torch.from_numpy(arrays["focal_index"][:1]),
            lane_polylines=torch.from_numpy(arrays["lane_polylines"][:1]),
            lane_mask=torch.from_numpy(arrays["lane_mask"][:1]),
            lane_center=torch.from_numpy(arrays["lane_center"][:1]),
            lane_heading=torch.from_numpy(arrays["lane_heading"][:1]),
        )
        with torch.no_grad():
            out = model(batch)
        out.validate()
        assert out.trajectories.shape == (1, 32, 6, 60, 2)


class TestDashboardPlotlyFigures:
    def test_road_and_scene_figures(self, sample_scene_batch, sample_prediction_output):
        net = build_layout("four_way_intersection")
        fig_road = make_road_network_figure(net)
        assert isinstance(fig_road, go.Figure) and len(fig_road.data) > 0

        b = sample_scene_batch
        fig_scene = make_canonical_scene_figure(
            b.agent_hist[0].numpy(),
            b.agent_hist_mask[0].numpy(),
            b.agent_future[0].numpy(),
            b.agent_future_mask[0].numpy(),
            b.agent_type[0].numpy(),
            b.lane_polylines[0].numpy(),
            b.lane_mask[0].numpy(),
            int(b.focal_index[0].item()),
            pred_output=sample_prediction_output,
        )
        assert isinstance(fig_scene, go.Figure) and len(fig_scene.data) > 0

    def test_metric_and_calibration_figures(self):
        agg_df, _ = load_multiseed_tables()
        ab_df = load_ablation_table()
        scen_df = load_scenario_table()
        assert isinstance(make_multiseed_bar_figure(agg_df, "focal_minADE@6", "minADE@6"), go.Figure)
        assert isinstance(make_ablation_figure(ab_df), go.Figure)
        assert isinstance(make_scenario_comparison_figure(scen_df), go.Figure)
        ev = load_eval_json("interaction_transformer", seed=42)
        assert isinstance(make_calibration_figure(ev["uncertainty"]["calibration"], "tf"), go.Figure)
        assert isinstance(make_training_curves_figure([{"epoch": 1, "train_loss": 4.0, "val_loss": 3.8}], "Test"), go.Figure)
        assert len(load_failure_cases("interaction_transformer")) == 20
