"""Phase 4 — Tests for uncertainty analysis and safety/conflict detection."""

from __future__ import annotations

import numpy as np
import pytest

from mobi05.evaluation.uncertainty import (
    brier_score_displacement,
    calibration_analysis,
    eval_bivariate_nll,
    mode_probability_analysis,
)
from mobi05.evaluation.safety import (
    detect_trajectory_conflicts,
    export_failure_cases,
    time_to_conflict,
)


# ---------------------------------------------------------------------------
# Bivariate NLL
# ---------------------------------------------------------------------------

class TestBivariateNLL:
    def test_finite_output(self):
        rng = np.random.default_rng(42)
        a, k, t = 2, 6, 5
        pred_k     = rng.standard_normal((a, k, t, 2)).astype(np.float32)
        uncertainty= np.abs(rng.standard_normal((a, k, t, 3)).astype(np.float32))
        uncertainty[..., 2] = np.clip(uncertainty[..., 2], 0, 0.9)
        # sigma must be > 0
        uncertainty[..., :2] = np.abs(uncertainty[..., :2]) + 0.1
        mode_probs = np.ones((a, k), dtype=np.float32) / k
        target     = rng.standard_normal((a, t, 2)).astype(np.float32)
        mask       = np.ones((a, t), dtype=bool)

        result = eval_bivariate_nll(pred_k, uncertainty, mode_probs, target, mask)
        assert np.isfinite(result["nll_mean"]), "NLL must be finite"
        assert result["n_valid"] > 0

    def test_all_masked_returns_nan(self):
        a, k, t = 2, 3, 4
        pred_k     = np.zeros((a, k, t, 2))
        uncertainty= np.ones((a, k, t, 3))
        uncertainty[..., 2] = 0.0  # rho=0
        mode_probs = np.ones((a, k)) / k
        target     = np.zeros((a, t, 2))
        mask       = np.zeros((a, t), dtype=bool)
        result = eval_bivariate_nll(pred_k, uncertainty, mode_probs, target, mask)
        assert np.isnan(result["nll_mean"])
        assert result["n_valid"] == 0


# ---------------------------------------------------------------------------
# Mode probability analysis
# ---------------------------------------------------------------------------

class TestModeProbabilityAnalysis:
    def test_uniform_distribution_max_entropy(self):
        k = 6
        probs = np.ones((4, k), dtype=np.float32) / k
        result = mode_probability_analysis(probs)
        assert result["mean_entropy"] == pytest.approx(np.log(k), abs=1e-4)
        assert result["mean_top_mode_prob"] == pytest.approx(1.0 / k, abs=1e-4)
        assert result["fraction_confident"] == pytest.approx(0.0)  # 1/6 < 0.5

    def test_one_hot_low_entropy(self):
        probs = np.zeros((2, 6), dtype=np.float32)
        probs[:, 0] = 1.0
        result = mode_probability_analysis(probs)
        assert result["mean_entropy"] == pytest.approx(0.0, abs=1e-4)
        assert result["mean_top_mode_prob"] == pytest.approx(1.0)
        assert result["fraction_confident"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Proximity / conflict detection
# ---------------------------------------------------------------------------

class TestDetectTrajectoryConflicts:
    def test_overlapping_trajectories_trigger_alert(self):
        # Two agents at same position → conflict
        traj = np.zeros((2, 5, 2), dtype=np.float32)
        events = detect_trajectory_conflicts(traj, ["A", "B"], threshold_m=1.5)
        assert len(events) > 0
        assert all(e["is_proximity_alert"] for e in events)

    def test_well_separated_no_conflict(self):
        # Two agents 100 m apart
        traj = np.zeros((2, 5, 2), dtype=np.float32)
        traj[1, :, 0] = 100.0
        events = detect_trajectory_conflicts(traj, ["A", "B"], threshold_m=1.5)
        assert len(events) == 0

    def test_returns_agent_ids(self):
        traj = np.zeros((2, 3, 2), dtype=np.float32)
        events = detect_trajectory_conflicts(traj, ["agent_x", "agent_y"], threshold_m=5.0)
        for ev in events:
            assert ev["agent_i"] == "agent_x"
            assert ev["agent_j"] == "agent_y"


# ---------------------------------------------------------------------------
# Time to conflict
# ---------------------------------------------------------------------------

class TestTimeToConflict:
    def test_always_in_conflict_returns_zero(self):
        pred_i = np.zeros((5, 2), dtype=np.float32)
        pred_j = np.zeros((5, 2), dtype=np.float32)
        ttc = time_to_conflict(pred_i, pred_j, threshold_m=1.5, dt=0.1)
        assert ttc == pytest.approx(0.0)

    def test_never_in_conflict_returns_none(self):
        pred_i = np.zeros((5, 2), dtype=np.float32)
        pred_j = np.ones((5, 2), dtype=np.float32) * 100.0
        ttc = time_to_conflict(pred_i, pred_j, threshold_m=1.5)
        assert ttc is None

    def test_conflict_at_step_3(self):
        pred_i = np.zeros((5, 2), dtype=np.float32)
        pred_j = np.ones((5, 2), dtype=np.float32) * 100.0
        pred_j[3:, :] = 0.5   # enter conflict at step 3
        ttc = time_to_conflict(pred_i, pred_j, threshold_m=1.5, dt=0.1)
        assert ttc == pytest.approx(0.3, abs=1e-4)


# ---------------------------------------------------------------------------
# Brier score
# ---------------------------------------------------------------------------

class TestBrierScore:
    def test_perfect_prediction_zero_score(self):
        a, k, t = 2, 3, 5
        target     = np.ones((a, t, 2), dtype=np.float32) * 3.0
        pred_k     = np.ones((a, k, t, 2), dtype=np.float32) * 3.0
        mode_probs = np.ones((a, k), dtype=np.float32) / k
        mask       = np.ones((a, t), dtype=bool)
        result = brier_score_displacement(pred_k, mode_probs, target, mask)
        assert result["brier_score"] == pytest.approx(0.0)

    def test_all_masked_returns_nan(self):
        a, k, t = 2, 3, 4
        pred_k     = np.zeros((a, k, t, 2))
        mode_probs = np.ones((a, k)) / k
        target     = np.zeros((a, t, 2))
        mask       = np.zeros((a, t), dtype=bool)
        result = brier_score_displacement(pred_k, mode_probs, target, mask)
        assert np.isnan(result["brier_score"])


# ---------------------------------------------------------------------------
# Calibration analysis
# ---------------------------------------------------------------------------

class TestCalibrationAnalysis:
    def test_returns_expected_keys(self):
        rng = np.random.default_rng(1)
        a, t = 3, 10
        sigma = np.abs(rng.standard_normal((a, t))) + 0.5
        pred  = rng.standard_normal((a, t, 2)).astype(np.float32)
        target= rng.standard_normal((a, t, 2)).astype(np.float32)
        mask  = np.ones((a, t), dtype=bool)
        result = calibration_analysis(sigma, sigma, pred, target, mask, n_bins=5)
        assert "expected_confidences" in result
        assert "observed_fractions" in result
        assert "ece" in result
        assert len(result["expected_confidences"]) == 5
        assert np.isfinite(result["ece"])

    def test_all_masked_returns_nan_ece(self):
        a, t = 2, 5
        sigma = np.ones((a, t))
        pred  = np.zeros((a, t, 2))
        target= np.zeros((a, t, 2))
        mask  = np.zeros((a, t), dtype=bool)
        result = calibration_analysis(sigma, sigma, pred, target, mask, n_bins=3)
        assert np.isnan(result["ece"])


# ---------------------------------------------------------------------------
# Export failure cases
# ---------------------------------------------------------------------------

class TestExportFailureCases:
    def test_creates_json_file(self, tmp_path):
        evaluator_results = {
            "per_scene": [
                {"scene_id": "s0", "min_fde_k": 5.0, "min_ade_k": 2.0, "miss_rate_k": 1.0},
                {"scene_id": "s1", "min_fde_k": 1.0, "min_ade_k": 0.5, "miss_rate_k": 0.0},
                {"scene_id": "s2", "min_fde_k": 8.0, "min_ade_k": 3.0, "miss_rate_k": 1.0},
            ]
        }
        path = export_failure_cases(evaluator_results, tmp_path, top_k=2)
        assert path.exists()
        import json
        data = json.loads(path.read_text())
        cases = data["cases"]
        assert len(cases) == 2
        # Worst scene first
        assert cases[0]["scene_id"] == "s2"
