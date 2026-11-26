"""Phase 5 unit tests — ablations, kinematic scenario classifier, and plotting."""

from __future__ import annotations

import json
import numpy as np
import pandas as pd
import pytest
import torch

from mobi05.core.config import load_experiment_config
from mobi05.evaluation.plotting import (
    plot_calibration,
    plot_comparison_table,
    plot_training_curves,
)
from mobi05.evaluation.scenario_classifier import classify_av2_scene_kinematics
from mobi05.models.interaction_transformer import InteractionTransformerPredictor
from mobi05.models.losses import compute_loss_from_config


class TestTransformerAblations:
    @pytest.mark.parametrize(
        "use_map,use_a2a",
        [(True, True), (False, True), (True, False), (False, False)],
    )
    def test_ablation_flags_produce_valid_output(self, sample_scene_batch, use_map, use_a2a):
        cfg = load_experiment_config(model_config="configs/model/transformer.yaml")
        cfg["model"]["use_map"] = use_map
        cfg["model"]["use_a2a_interaction"] = use_a2a
        model = InteractionTransformerPredictor.from_config(cfg)
        out = model(sample_scene_batch)
        out.validate()
        assert out.trajectories.shape == (2, 4, 6, 60, 2)

    def test_uncertainty_nll_ablation_loss(self, sample_scene_batch):
        cfg = load_experiment_config(model_config="configs/model/transformer.yaml")
        cfg["model"]["use_uncertainty_nll"] = False
        model = InteractionTransformerPredictor.from_config(cfg)
        out = model(sample_scene_batch)
        loss, stats = compute_loss_from_config(out, sample_scene_batch, cfg)
        assert torch.isfinite(loss)
        assert "loss_total" in stats


class TestScenarioClassifier:
    def test_straight_and_turning_classification(self):
        a, t_obs, t_pred = 6, 50, 60
        hist = np.zeros((a, t_obs, 9), dtype=np.float32)
        hmask = np.ones((a, t_obs), dtype=bool)
        fut = np.zeros((a, t_pred, 2), dtype=np.float32)
        fmask = np.ones((a, t_pred), dtype=bool)

        # Straight cruising along +x
        fut[0, :, 0] = np.linspace(0.5, 30.0, t_pred)
        tags_straight = classify_av2_scene_kinematics(hist, hmask, fut, fmask, 0)
        assert "straight_cruising" in tags_straight
        assert "moderate_traffic" in tags_straight

        # Turning: curves sharply toward +y
        ang = np.linspace(0.0, np.pi / 2.0, t_pred)
        fut[0, :, 0] = 15.0 * np.sin(ang)
        fut[0, :, 1] = 15.0 * (1.0 - np.cos(ang))
        tags_turn = classify_av2_scene_kinematics(hist, hmask, fut, fmask, 0)
        assert "turning" in tags_turn

        # Stationary
        fut[0] = 0.0
        tags_stat = classify_av2_scene_kinematics(hist, hmask, fut, fmask, 0)
        assert "stationary_or_low_speed" in tags_stat


class TestPlotting:
    def test_plotting_helpers_create_pngs(self, tmp_path):
        hist_file = tmp_path / "history.jsonl"
        rows = [
            {"epoch": 1, "train_loss": 5.0, "val_loss": 4.8},
            {"epoch": 2, "train_loss": 4.2, "val_loss": 4.1},
        ]
        hist_file.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
        p1 = plot_training_curves(hist_file, output_dir=tmp_path, title="Test")
        assert p1.exists() and p1.stat().st_size > 0

        df = pd.DataFrame([
            {"model": "cv", "minADE@6 (m)": 3.3},
            {"model": "lstm", "minADE@6 (m)": 2.8},
        ])
        p2 = plot_comparison_table(df, metric_col="minADE@6 (m)", output_dir=tmp_path)
        assert p2.exists() and p2.stat().st_size > 0

        cal = {
            "expected_confidences": [0.2, 0.5, 0.8],
            "observed_fractions": [0.18, 0.49, 0.77],
            "ece": 0.02,
        }
        p3 = plot_calibration(cal, model_name="tf", output_dir=tmp_path)
        assert p3.exists() and p3.stat().st_size > 0
