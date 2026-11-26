"""Phase 4 — Tests for the Research Evaluation Engine (metrics, latency, evaluator)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from mobi05.evaluation.metrics import (
    ade,
    fde,
    min_ade_k,
    min_fde_k,
    miss_rate_k,
    per_agent_metrics,
    per_scene_metrics,
    scenario_metrics,
)
from mobi05.evaluation.latency import count_parameters, measure_inference_latency
from mobi05.evaluation.evaluator import ModelEvaluator


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_pred_target(a=2, k=6, t=5):
    """Return (pred_k [A,K,T,2], target [A,T,2], mask [A,T]) with known errors."""
    rng = np.random.default_rng(0)
    target = rng.standard_normal((a, t, 2)).astype(np.float32)
    pred_k = np.stack([target + rng.standard_normal((a, t, 2)).astype(np.float32) * 0.1
                       for _ in range(k)], axis=1)   # [A, K, T, 2]
    mask = np.ones((a, t), dtype=bool)
    return pred_k, target, mask


# ---------------------------------------------------------------------------
# ADE / FDE hand-calculated tests
# ---------------------------------------------------------------------------

class TestADE:
    def test_zero_error(self):
        pred   = np.zeros((2, 3, 2), dtype=np.float32)
        target = np.zeros((2, 3, 2), dtype=np.float32)
        mask   = np.ones((2, 3), dtype=bool)
        assert ade(pred, target, mask) == pytest.approx(0.0)

    def test_known_error(self):
        # Agent 0: displacement [3, 4] → L2 = 5.0
        pred   = np.zeros((1, 1, 2), dtype=np.float32)
        target = np.array([[[3.0, 4.0]]], dtype=np.float32)
        mask   = np.ones((1, 1), dtype=bool)
        assert ade(pred, target, mask) == pytest.approx(5.0)

    def test_masked_timestep_excluded(self):
        pred   = np.zeros((1, 2, 2), dtype=np.float32)
        target = np.array([[[0.0, 0.0], [3.0, 4.0]]], dtype=np.float32)
        mask   = np.array([[True, False]], dtype=bool)
        # Only timestep 0 is valid; error = 0.0
        assert ade(pred, target, mask) == pytest.approx(0.0)

    def test_all_masked_returns_nan(self):
        pred   = np.zeros((2, 3, 2), dtype=np.float32)
        target = np.zeros((2, 3, 2), dtype=np.float32)
        mask   = np.zeros((2, 3), dtype=bool)
        assert np.isnan(ade(pred, target, mask))


class TestFDE:
    def test_zero_error(self):
        pred   = np.zeros((2, 5, 2), dtype=np.float32)
        target = np.zeros((2, 5, 2), dtype=np.float32)
        mask   = np.ones((2, 5), dtype=bool)
        assert fde(pred, target, mask) == pytest.approx(0.0)

    def test_last_valid_step_used(self):
        # Only t=1 valid; error at t=1 is [3,4] → 5.0
        pred   = np.zeros((1, 2, 2), dtype=np.float32)
        target = np.array([[[99.0, 99.0], [3.0, 4.0]]], dtype=np.float32)
        mask   = np.array([[False, True]], dtype=bool)
        assert fde(pred, target, mask) == pytest.approx(5.0)


# ---------------------------------------------------------------------------
# minADE@K / minFDE@K correctness
# ---------------------------------------------------------------------------

class TestMinADEFDE:
    def test_one_mode_exact_match(self):
        # K=3; mode 1 exactly matches target
        a, k, t = 1, 3, 4
        target = np.ones((a, t, 2), dtype=np.float32) * 2.0
        pred_k = np.ones((a, k, t, 2), dtype=np.float32) * 5.0
        pred_k[0, 1, :, :] = 2.0   # mode 1 exact match
        mask = np.ones((a, t), dtype=bool)
        assert min_ade_k(pred_k, target, mask) == pytest.approx(0.0)
        assert min_fde_k(pred_k, target, mask) == pytest.approx(0.0)

    def test_minADE_better_than_ADE(self):
        pred_k, target, mask = _make_pred_target(a=2, k=6, t=10)
        # Add a perfect mode
        pred_k[:, 0] = target
        result = min_ade_k(pred_k, target, mask)
        assert result == pytest.approx(0.0)

    def test_all_masked_returns_nan(self):
        pred_k = np.zeros((2, 6, 5, 2), dtype=np.float32)
        target = np.zeros((2, 5, 2), dtype=np.float32)
        mask   = np.zeros((2, 5), dtype=bool)
        assert np.isnan(min_ade_k(pred_k, target, mask))
        assert np.isnan(min_fde_k(pred_k, target, mask))


# ---------------------------------------------------------------------------
# Miss rate threshold boundary
# ---------------------------------------------------------------------------

class TestMissRate:
    def test_exactly_at_threshold_not_a_miss(self):
        """Exactly 2.0 m FDE should NOT be counted as a miss."""
        # Agent 0: best-mode FDE = exactly 2.0 m (at [2, 0])
        pred_k = np.zeros((1, 1, 1, 2), dtype=np.float32)
        pred_k[0, 0, 0] = [2.0, 0.0]
        target = np.zeros((1, 1, 2), dtype=np.float32)
        mask   = np.ones((1, 1), dtype=bool)
        mr = miss_rate_k(pred_k, target, mask, threshold_m=2.0)
        assert mr == pytest.approx(0.0), f"Exactly 2.0 m should not be a miss, got {mr}"

    def test_just_above_threshold_is_miss(self):
        pred_k = np.zeros((1, 1, 1, 2), dtype=np.float32)
        pred_k[0, 0, 0] = [2.001, 0.0]
        target = np.zeros((1, 1, 2), dtype=np.float32)
        mask   = np.ones((1, 1), dtype=bool)
        mr = miss_rate_k(pred_k, target, mask, threshold_m=2.0)
        assert mr == pytest.approx(1.0)

    def test_mix_miss_and_hit(self):
        # 2 agents: agent 0 hits (FDE=0), agent 1 misses (FDE=10)
        pred_k = np.zeros((2, 1, 1, 2), dtype=np.float32)
        pred_k[1, 0, 0] = [10.0, 0.0]
        target = np.zeros((2, 1, 2), dtype=np.float32)
        mask   = np.ones((2, 1), dtype=bool)
        mr = miss_rate_k(pred_k, target, mask, threshold_m=2.0)
        assert mr == pytest.approx(0.5)

    def test_all_masked_returns_nan(self):
        pred_k = np.zeros((2, 6, 5, 2), dtype=np.float32)
        target = np.zeros((2, 5, 2), dtype=np.float32)
        mask   = np.zeros((2, 5), dtype=bool)
        assert np.isnan(miss_rate_k(pred_k, target, mask))


# ---------------------------------------------------------------------------
# Per-agent and per-scene aggregation
# ---------------------------------------------------------------------------

class TestPerAgentScene:
    def test_per_agent_keys(self):
        pred_k, target, mask = _make_pred_target(a=3, k=6, t=8)
        result = per_agent_metrics(pred_k, target, mask, agent_ids=["a0", "a1", "a2"])
        assert set(result.keys()) == {"a0", "a1", "a2"}
        for metrics in result.values():
            assert "ade" in metrics
            assert "fde" in metrics
            assert "min_ade_k" in metrics
            assert "min_fde_k" in metrics

    def test_per_scene_valid_agents_count(self):
        pred_k = np.zeros((3, 6, 5, 2), dtype=np.float32)
        target = np.zeros((3, 5, 2), dtype=np.float32)
        mask   = np.ones((3, 5), dtype=bool)
        mask[2, :] = False   # agent 2 fully masked
        sm = per_scene_metrics(pred_k, target, mask, scene_id="test_scene")
        assert sm["n_valid_agents"] == 2
        assert sm["scene_id"] == "test_scene"

    def test_scenario_metrics_aggregation(self):
        scenes = [
            {"min_ade_k": 1.0, "min_fde_k": 2.0, "miss_rate_k": 0.0},
            {"min_ade_k": 3.0, "min_fde_k": 4.0, "miss_rate_k": 1.0},
        ]
        result = scenario_metrics({"straight": scenes})
        assert result["straight"]["min_ade_k"] == pytest.approx(2.0)
        assert result["straight"]["min_fde_k"] == pytest.approx(3.0)
        assert result["straight"]["miss_rate_k"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Parameter counting
# ---------------------------------------------------------------------------

class TestParamCount:
    def test_simple_linear(self):
        model = torch.nn.Linear(10, 5)
        counts = count_parameters(model)
        # 10*5 weights + 5 biases = 55
        assert counts["total"] == 55
        assert counts["trainable"] == 55

    def test_frozen_params(self):
        model = torch.nn.Linear(10, 5)
        for p in model.parameters():
            p.requires_grad = False
        counts = count_parameters(model)
        assert counts["total"] == 55
        assert counts["trainable"] == 0


# ---------------------------------------------------------------------------
# ModelEvaluator on synthetic data (CPU)
# ---------------------------------------------------------------------------

class TestModelEvaluator:
    def test_evaluate_returns_expected_keys(self, tiny_dataloader):
        from mobi05.models.constant_velocity import ConstantVelocityPredictor
        model = ConstantVelocityPredictor()
        ev = ModelEvaluator(device="cpu", focal_only=True)
        result = ev.evaluate(model, tiny_dataloader, measure_latency=True, latency_n_runs=3)
        for key in ("ade", "fde", "min_ade_k", "min_fde_k", "miss_rate_k",
                    "n_scenes", "focal_metrics", "all_agent_metrics",
                    "uncertainty", "protocol", "per_scene", "params", "latency"):
            assert key in result, f"Missing key: {key}"
        assert result["protocol"]["single_mode_selection"] == "argmax(mode_probs)"
        assert result["protocol"]["miss_rate_threshold_m"] == 2.0
        assert result["focal_metrics"]["n_scenes"] == 4
        assert result["all_agent_metrics"]["n_valid_agents"] >= result["focal_metrics"]["n_valid_agents"]
        assert "bivariate_nll" in result["uncertainty"]
        assert "calibration" in result["uncertainty"]
        assert "mode_probs" in result["uncertainty"]
        assert "brier_score" in result["uncertainty"]

    def test_most_probable_mode_selected_for_ade_fde(self, sample_scene_batch):
        """ADE/FDE must use argmax(mode_probs), not hardcoded mode 0."""
        from mobi05.core.schemas import PredictionOutput
        batch = sample_scene_batch
        b, a, t_pred, _ = batch.agent_future.shape
        k = 6

        class _MockPredictor(torch.nn.Module):
            def forward(self, b_in):
                traj = torch.zeros((b, a, k, t_pred, 2), dtype=torch.float32)
                # Mode 0 is deliberately wrong (+50m); mode 3 is exact ground truth
                traj[:, :, 0, :, :] = b_in.agent_future + 50.0
                traj[:, :, 3, :, :] = b_in.agent_future
                probs = torch.full((b, a, k), 0.02, dtype=torch.float32)
                probs[:, :, 3] = 0.90  # most-probable mode = 3
                return PredictionOutput(trajectories=traj, mode_probs=probs)

        class _SingleLoader:
            def __iter__(self):
                yield batch

        ev = ModelEvaluator(device="cpu", focal_only=True)
        res = ev.evaluate(_MockPredictor(), _SingleLoader(), measure_latency=False)
        assert res["ade"] == pytest.approx(0.0, abs=1e-5)
        assert res["fde"] == pytest.approx(0.0, abs=1e-5)
        assert res["min_ade_k"] == pytest.approx(0.0, abs=1e-5)
        assert res["min_fde_k"] == pytest.approx(0.0, abs=1e-5)

    def test_compare_models(self, tiny_dataloader):
        from mobi05.models.constant_velocity import ConstantVelocityPredictor
        model_a = ConstantVelocityPredictor()
        model_b = ConstantVelocityPredictor()
        ev = ModelEvaluator(device="cpu", focal_only=True)
        comparison = ev.compare_models({"cv_a": model_a, "cv_b": model_b},
                                       tiny_dataloader, measure_latency=False)
        assert "cv_a" in comparison
        assert "cv_b" in comparison
