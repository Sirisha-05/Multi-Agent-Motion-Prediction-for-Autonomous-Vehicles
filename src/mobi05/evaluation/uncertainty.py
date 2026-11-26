"""MOBI-05 Uncertainty and calibration analysis for probabilistic forecasting.

All uncertainty functions consume numpy arrays extracted from PredictionOutput
and return plain Python dicts suitable for JSON serialisation.

None of these functions invent or smooth results — they compute exactly what
the model outputs.  NaN is returned when inputs are insufficient.
"""

from __future__ import annotations

from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Bivariate Gaussian NLL on test set
# ---------------------------------------------------------------------------

def eval_bivariate_nll(
    pred_k: np.ndarray,
    uncertainty: np.ndarray,
    mode_probs: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
) -> dict[str, float]:
    """Mixture bivariate Gaussian NLL on the given ground truth.

    Parameters
    ----------
    pred_k      : [A, K, T, 2]
    uncertainty : [A, K, T, 3]  (sigma_x, sigma_y, rho)
    mode_probs  : [A, K]
    target      : [A, T, 2]
    mask        : [A, T] bool

    Returns
    -------
    {"nll_mean": float, "nll_std": float, "n_valid": int}
    """
    a, k, t, _ = pred_k.shape
    nlls: list[float] = []

    for ai in range(a):
        valid_t = np.flatnonzero(mask[ai])
        if valid_t.size == 0:
            continue
        for ti in valid_t:
            gt = target[ai, ti]        # [2]
            log_mix = []
            for ki in range(k):
                mu     = pred_k[ai, ki, ti]            # [2]
                sx     = max(float(uncertainty[ai, ki, ti, 0]), 1e-6)
                sy     = max(float(uncertainty[ai, ki, ti, 1]), 1e-6)
                rho    = float(np.clip(uncertainty[ai, ki, ti, 2], -0.999, 0.999))
                log_pi = float(np.log(max(mode_probs[ai, ki], 1e-10)))

                dx = (gt[0] - mu[0]) / sx
                dy = (gt[1] - mu[1]) / sy
                z  = dx**2 - 2 * rho * dx * dy + dy**2
                denom = 2.0 * (1.0 - rho**2)
                log_det = np.log(2.0 * np.pi * sx * sy * np.sqrt(1.0 - rho**2))
                log_gaussian = -0.5 * z / denom - log_det
                log_mix.append(log_pi + log_gaussian)

            # log-sum-exp for numerical stability
            lse = float(np.max(log_mix) + np.log(np.sum(np.exp(np.array(log_mix) - np.max(log_mix)))))
            nlls.append(-lse)   # negative log-likelihood

    if not nlls:
        return {"nll_mean": float("nan"), "nll_std": float("nan"), "n_valid": 0}
    return {
        "nll_mean": float(np.mean(nlls)),
        "nll_std":  float(np.std(nlls)),
        "n_valid":  len(nlls),
    }


# ---------------------------------------------------------------------------
# Mode probability analysis
# ---------------------------------------------------------------------------

def mode_probability_analysis(mode_probs: np.ndarray) -> dict[str, float]:
    """Entropy and top-mode dominance statistics.

    mode_probs : [A, K]
    """
    p = np.clip(mode_probs, 1e-10, 1.0)
    entropy = -np.sum(p * np.log(p), axis=-1)   # [A]
    top_mode = p.max(axis=-1)                    # [A]
    return {
        "mean_entropy":        float(entropy.mean()),
        "max_entropy":         float(entropy.max()),
        "min_entropy":         float(entropy.min()),
        "mean_top_mode_prob":  float(top_mode.mean()),
        "fraction_confident":  float((top_mode > 0.5).mean()),  # >50% on one mode
    }


# ---------------------------------------------------------------------------
# Reliability / calibration diagram data
# ---------------------------------------------------------------------------

def calibration_analysis(
    sigma_x: np.ndarray,
    sigma_y: np.ndarray,
    pred: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Generate reliability diagram data for the top (best-probability) mode.

    For each confidence level p ∈ {0.05, 0.15, …, 0.95} we check what
    fraction of valid ground-truth points fall within the predicted
    1-sigma ellipse scaled to that confidence level.

    Parameters
    ----------
    sigma_x : [A, T]  predicted σ_x for the top mode
    sigma_y : [A, T]  predicted σ_y for the top mode
    pred    : [A, T, 2]  top-mode predicted mean
    target  : [A, T, 2]  ground truth
    mask    : [A, T] bool

    Returns
    -------
    dict with keys:
        expected_confidences : list of floats (bin centres)
        observed_fractions   : list of floats
        ece                  : Expected Calibration Error
    """
    confidences = np.linspace(0.05, 0.95, n_bins)
    # For 2-D Gaussian, P(within k sigma) ≈ 1 - exp(-k^2/2)
    # We use a single axis approximation: within k*sigma_x AND k*sigma_y
    # k = sqrt(-2 ln(1-p)) for 2-D chi-squared 2df
    k_values = np.sqrt(-2.0 * np.log(1.0 - confidences))

    a, t, _ = target.shape
    errors_x = np.abs(pred[..., 0] - target[..., 0])  # [A, T]
    errors_y = np.abs(pred[..., 1] - target[..., 1])  # [A, T]

    sx = np.maximum(sigma_x, 1e-6)
    sy = np.maximum(sigma_y, 1e-6)
    # Normalised Mahalanobis-like distance (diagonal only)
    maha = np.sqrt((errors_x / sx) ** 2 + (errors_y / sy) ** 2)  # [A, T]

    valid_maha = maha[mask]
    if valid_maha.size == 0:
        return {
            "expected_confidences": confidences.tolist(),
            "observed_fractions": [float("nan")] * n_bins,
            "ece": float("nan"),
        }

    # 2-D chi-squared with 2 DOF: P(maha <= k) = 1 - exp(-k^2/2)
    observed: list[float] = []
    for k in k_values:
        obs = float((valid_maha <= k).mean())
        observed.append(obs)

    ece = float(np.mean(np.abs(np.array(observed) - confidences)))
    return {
        "expected_confidences": confidences.tolist(),
        "observed_fractions": observed,
        "ece": ece,
    }


# ---------------------------------------------------------------------------
# Brier score (displacement)
# ---------------------------------------------------------------------------

def brier_score_displacement(
    pred_k: np.ndarray,
    mode_probs: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
) -> dict[str, float]:
    """Probabilistic Brier score using weighted sum of squared displacements.

    BS = sum_k [ p_k * ||mu_k - y||^2 ]  averaged over valid agent-timesteps.

    pred_k     : [A, K, T, 2]
    mode_probs : [A, K]
    target     : [A, T, 2]
    mask       : [A, T] bool
    """
    a, k, t, _ = pred_k.shape
    scores: list[float] = []
    for ai in range(a):
        valid_t = np.flatnonzero(mask[ai])
        if valid_t.size == 0:
            continue
        for ti in valid_t:
            gt = target[ai, ti]
            bs_t = 0.0
            for ki in range(k):
                mu = pred_k[ai, ki, ti]
                dist_sq = float(np.sum((mu - gt) ** 2))
                bs_t += float(mode_probs[ai, ki]) * dist_sq
            scores.append(bs_t)
    if not scores:
        return {"brier_score": float("nan"), "n_valid": 0}
    return {
        "brier_score": float(np.mean(scores)),
        "n_valid":     len(scores),
    }
