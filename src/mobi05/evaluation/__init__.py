"""MOBI-05 Evaluation package.

Exposes the full research evaluation engine:
  - metrics   : ADE, FDE, minADE@K, minFDE@K, miss rate, per-agent/scene
  - latency   : Inference timing and parameter counting
  - evaluator : ModelEvaluator (unified evaluation loop + comparison)
  - uncertainty: Bivariate NLL, mode entropy, calibration, Brier score
  - safety    : Proximity alerts, TTC, failure export
  - experiment_runner: Multi-seed training + aggregation
  - plotting  : Training curves, bar charts, reliability diagrams
"""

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
from mobi05.evaluation.uncertainty import (
    eval_bivariate_nll,
    mode_probability_analysis,
    calibration_analysis,
    brier_score_displacement,
)
from mobi05.evaluation.safety import (
    detect_trajectory_conflicts,
    time_to_conflict,
    export_failure_cases,
)
from mobi05.evaluation.experiment_runner import (
    run_multiseed_experiment,
    save_experiment_results,
    generate_comparison_table,
)
from mobi05.evaluation.plotting import (
    plot_training_curves,
    plot_comparison_table,
    plot_calibration,
)

__all__ = [
    # metrics
    "ade", "fde", "min_ade_k", "min_fde_k", "miss_rate_k",
    "per_agent_metrics", "per_scene_metrics", "scenario_metrics",
    # latency
    "count_parameters", "measure_inference_latency",
    # evaluator
    "ModelEvaluator",
    # uncertainty
    "eval_bivariate_nll", "mode_probability_analysis",
    "calibration_analysis", "brier_score_displacement",
    # safety
    "detect_trajectory_conflicts", "time_to_conflict", "export_failure_cases",
    # experiment
    "run_multiseed_experiment", "save_experiment_results", "generate_comparison_table",
    # plotting
    "plot_training_curves", "plot_comparison_table", "plot_calibration",
]
