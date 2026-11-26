"""Phase 4 integration test — evaluation engine + adapters end-to-end."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from mobi05.adapters.carla_adapter import CarlaAdapter, is_carla_available
from mobi05.core.registry import ADAPTER_REGISTRY
from mobi05.evaluation import (
    ModelEvaluator,
    ade,
    brier_score_displacement,
    count_parameters,
    detect_trajectory_conflicts,
    min_ade_k,
    min_fde_k,
    miss_rate_k,
    mode_probability_analysis,
)


class TestPhase4Pipeline:
    """End-to-end smoke test: metrics + evaluator + adapters registered correctly."""

    def test_adapter_registry_complete(self):
        from mobi05.adapters import Argoverse2Adapter, CarlaAdapter
        names = ADAPTER_REGISTRY.names()
        assert "argoverse2" in names
        assert "av2" in names
        assert "carla" in names
        assert "synthetic" in names

    def test_evaluation_engine_imports(self):
        from mobi05.evaluation import (
            ModelEvaluator,
            ade,
            brier_score_displacement,
            calibration_analysis,
            count_parameters,
            detect_trajectory_conflicts,
            eval_bivariate_nll,
            export_failure_cases,
            fde,
            generate_comparison_table,
            measure_inference_latency,
            min_ade_k,
            min_fde_k,
            miss_rate_k,
            mode_probability_analysis,
            per_agent_metrics,
            per_scene_metrics,
            plot_calibration,
            plot_comparison_table,
            plot_training_curves,
            run_multiseed_experiment,
            save_experiment_results,
            scenario_metrics,
            time_to_conflict,
        )
        # If all imports succeed, the module structure is correct

    def test_full_metric_pipeline(self):
        """ADE → minADE@6 → miss-rate on a known synthetic case."""
        rng = np.random.default_rng(99)
        a, k, t = 4, 6, 60
        target = rng.standard_normal((a, t, 2)).astype(np.float32)
        pred_k = np.stack([target + rng.standard_normal((a, t, 2)).astype(np.float32) * 2.0
                           for _ in range(k)], axis=1)
        # Perfect mode 0
        pred_k[:, 0] = target
        mask = np.ones((a, t), dtype=bool)

        assert min_ade_k(pred_k, target, mask) == pytest.approx(0.0)
        assert min_fde_k(pred_k, target, mask) == pytest.approx(0.0)
        assert miss_rate_k(pred_k, target, mask, threshold_m=2.0) == pytest.approx(0.0)

    def test_evaluator_on_cv_model(self, tiny_dataloader):
        from mobi05.models.constant_velocity import ConstantVelocityPredictor
        model = ConstantVelocityPredictor()
        ev = ModelEvaluator(device="cpu", focal_only=True)
        result = ev.evaluate(model, tiny_dataloader,
                             measure_latency=True, latency_n_runs=3)
        assert result["n_scenes"] == 4   # 2 batches × B=2
        assert result["params"]["total"] == 0
        assert isinstance(result["latency"], dict)
        assert result["latency"]["mean_ms"] > 0

    def test_model_comparison_table_shape(self, tiny_dataloader):
        from mobi05.models.constant_velocity import ConstantVelocityPredictor
        from mobi05.evaluation.experiment_runner import generate_comparison_table
        ev = ModelEvaluator(device="cpu", focal_only=True)
        cv = ConstantVelocityPredictor()
        comparison = ev.compare_models({"cv_a": cv, "cv_b": cv},
                                       tiny_dataloader, measure_latency=False)
        df = generate_comparison_table(comparison)
        assert len(df) == 2
        assert "model" in df.columns

    def test_safety_integration(self):
        """Conflict detection returns proximity alerts on overlapping trajectories."""
        # 3 agents: 0 and 1 overlap, 2 is far away
        traj = np.zeros((3, 10, 2), dtype=np.float32)
        traj[2, :, 0] = 999.0
        events = detect_trajectory_conflicts(traj, ["ego", "other", "far"],
                                             threshold_m=1.5)
        assert len(events) > 0
        involved = {e["agent_i"] for e in events} | {e["agent_j"] for e in events}
        assert "far" not in involved
