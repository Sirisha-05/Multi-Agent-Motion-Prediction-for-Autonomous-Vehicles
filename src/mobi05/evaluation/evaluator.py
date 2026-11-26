"""MOBI-05 ModelEvaluator — shared evaluation interface for all three models.

Consumes SceneBatch objects and returns structured metric dicts that can be
serialised to JSON.

Evaluation Protocol
-------------------
- Single-mode ADE / FDE: uses the most-probable predicted mode
  ``argmax(mode_probs, axis=-1)`` per agent.
- Multi-modal minADE@K / minFDE@K: independently selects the minimum error
  across all K modes per agent.
- Miss Rate@K: fraction of valid agents whose best-of-K FDE > ``miss_threshold_m``
  (default 2.0 m; <= 2.0 m is a hit).
- Focal-agent and all-agent metrics are computed and reported separately.
- Uncertainty & calibration metrics (bivariate Gaussian NLL, mode-probability
  entropy, Brier displacement score, reliability calibration ECE) are computed
  from the same forward pass.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from mobi05.core.schemas import PredictionOutput, SceneBatch
from mobi05.evaluation.latency import count_parameters, measure_inference_latency
from mobi05.evaluation.metrics import (
    ade,
    fde,
    miss_rate_k,
    per_scene_metrics,
    scenario_metrics,
)
from mobi05.evaluation.uncertainty import (
    brier_score_displacement,
    calibration_analysis,
    eval_bivariate_nll,
    mode_probability_analysis,
)


def _select_top_mode(pred_k: np.ndarray, probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Select the most-probable mode per agent: returns (pred_top [A, T, 2], top_idx [A])."""
    top_idx = np.argmax(probs, axis=-1)  # [A]
    agent_idx = np.arange(pred_k.shape[0])
    return pred_k[agent_idx, top_idx], top_idx


class ModelEvaluator:
    """Shared evaluation interface for all MOBI-05 prediction models.

    Parameters
    ----------
    device           : torch.device or str ("cpu", "cuda")
    focal_only       : Primary scope for top-level metrics and per_scene list
                       (True = focal agent per scene; False = all valid agents).
                       Both focal_metrics and all_agent_metrics are reported.
    miss_threshold_m : Distance threshold (m) for miss-rate computation (default 2.0 m).
    """

    def __init__(
        self,
        device: torch.device | str = "cpu",
        focal_only: bool = True,
        miss_threshold_m: float = 2.0,
    ) -> None:
        self.device = torch.device(device)
        self.focal_only = focal_only
        self.miss_threshold_m = miss_threshold_m

    def _compute_scope_pass(
        self,
        pred_b: np.ndarray,
        probs_b: np.ndarray,
        tgt_b: np.ndarray,
        mask_b: np.ndarray,
        scene_id: str,
    ) -> tuple[dict[str, Any], float, float]:
        """Compute per-scene multimodal and most-probable-mode single-trajectory metrics."""
        sm = per_scene_metrics(pred_b, tgt_b, mask_b, scene_id=scene_id)
        # Recompute miss_rate_k with configured threshold
        sm["miss_rate_k"] = miss_rate_k(pred_b, tgt_b, mask_b, threshold_m=self.miss_threshold_m)
        pred_top, _ = _select_top_mode(pred_b, probs_b)
        if mask_b.any():
            a1 = ade(pred_top, tgt_b, mask_b)
            f1 = fde(pred_top, tgt_b, mask_b)
        else:
            a1, f1 = float("nan"), float("nan")
        sm["ade"] = a1
        sm["fde"] = f1
        return sm, a1, f1

    @staticmethod
    def _aggregate_scope(scene_list: list[dict[str, Any]]) -> dict[str, Any]:
        def _mean(key: str) -> float:
            vals = [s[key] for s in scene_list if not np.isnan(s[key])]
            return float(np.mean(vals)) if vals else float("nan")

        return {
            "ade": _mean("ade"),
            "fde": _mean("fde"),
            "min_ade_k": _mean("min_ade_k"),
            "min_fde_k": _mean("min_fde_k"),
            "miss_rate_k": _mean("miss_rate_k"),
            "n_valid_agents": int(sum(s["n_valid_agents"] for s in scene_list)),
            "n_scenes": len(scene_list),
        }

    def evaluate(
        self,
        model: torch.nn.Module,
        loader: Any,
        measure_latency: bool = True,
        latency_n_warmup: int = 3,
        latency_n_runs: int = 20,
        include_all_agents: bool = True,
    ) -> dict[str, Any]:
        """Full evaluation over *loader*, returning aggregated metrics, uncertainty, and latency."""
        model = model.to(self.device).eval()

        focal_scenes: list[dict[str, Any]] = []
        all_agent_scenes: list[dict[str, Any]] = []
        by_scenario: dict[str, list[dict[str, float]]] = {}

        # Buffers for uncertainty & calibration over the primary scope
        unc_pred_k: list[np.ndarray] = []
        unc_probs: list[np.ndarray] = []
        unc_tgt: list[np.ndarray] = []
        unc_mask: list[np.ndarray] = []
        unc_sigma: list[np.ndarray] = []
        has_uncertainty = True

        latency_batch: SceneBatch | None = None
        total_scenes = 0

        with torch.no_grad():
            for batch in loader:
                batch: SceneBatch = batch.to(self.device)
                total_scenes += len(batch.scene_ids)
                if latency_batch is None:
                    latency_batch = batch

                output: PredictionOutput = model(batch)
                b = output.trajectories.shape[0]
                pred_np = output.trajectories.cpu().float().numpy()   # [B, A, K, T, 2]
                probs_np = output.mode_probs.cpu().float().numpy()    # [B, A, K]
                tgt_np = batch.agent_future.cpu().float().numpy()     # [B, A, T, 2]
                mask_np = batch.agent_future_mask.cpu().numpy()       # [B, A, T]
                if output.uncertainty is not None:
                    unc_np = output.uncertainty.cpu().float().numpy() # [B, A, K, T, 3]
                else:
                    unc_np = None
                    has_uncertainty = False

                for bi in range(b):
                    scene_id = batch.scene_ids[bi] if bi < len(batch.scene_ids) else str(bi)
                    tags = batch.scenario_tags[bi] if bi < len(batch.scenario_tags) else []
                    fi = int(batch.focal_index[bi].item())

                    # 1. Focal-agent scope
                    f_sl = slice(fi, fi + 1)
                    sm_focal, _, _ = self._compute_scope_pass(
                        pred_np[bi, f_sl], probs_np[bi, f_sl],
                        tgt_np[bi, f_sl], mask_np[bi, f_sl], scene_id,
                    )
                    focal_scenes.append(sm_focal)

                    # 2. All-agent scope
                    if include_all_agents:
                        sm_all, _, _ = self._compute_scope_pass(
                            pred_np[bi], probs_np[bi],
                            tgt_np[bi], mask_np[bi], scene_id,
                        )
                        all_agent_scenes.append(sm_all)

                    # Scenario grouping follows primary scope
                    primary_sm = sm_focal if self.focal_only else sm_all
                    for tag in tags:
                        by_scenario.setdefault(tag, []).append(primary_sm)

                    # Collect primary-scope valid agents for uncertainty/calibration
                    p_sl = f_sl if self.focal_only else slice(None)
                    valid_a = mask_np[bi, p_sl].any(axis=-1)
                    if valid_a.any():
                        unc_pred_k.append(pred_np[bi, p_sl][valid_a])
                        unc_probs.append(probs_np[bi, p_sl][valid_a])
                        unc_tgt.append(tgt_np[bi, p_sl][valid_a])
                        unc_mask.append(mask_np[bi, p_sl][valid_a])
                        if unc_np is not None:
                            unc_sigma.append(unc_np[bi, p_sl][valid_a])

        focal_agg = self._aggregate_scope(focal_scenes)
        all_agg = self._aggregate_scope(all_agent_scenes) if include_all_agents else None
        primary_agg = focal_agg if self.focal_only else (all_agg or focal_agg)
        primary_scenes = focal_scenes if self.focal_only else (all_agent_scenes or focal_scenes)

        # Uncertainty & calibration
        uncertainty_metrics: dict[str, Any] = {}
        if unc_pred_k:
            cat_pred = np.concatenate(unc_pred_k, axis=0)
            cat_probs = np.concatenate(unc_probs, axis=0)
            cat_tgt = np.concatenate(unc_tgt, axis=0)
            cat_mask = np.concatenate(unc_mask, axis=0)

            uncertainty_metrics["mode_probs"] = mode_probability_analysis(cat_probs)
            uncertainty_metrics["brier_score"] = brier_score_displacement(
                cat_pred, cat_probs, cat_tgt, cat_mask
            )
            if has_uncertainty and unc_sigma:
                cat_unc = np.concatenate(unc_sigma, axis=0)
                uncertainty_metrics["bivariate_nll"] = eval_bivariate_nll(
                    cat_pred, cat_unc, cat_probs, cat_tgt, cat_mask
                )
                pred_top, top_idx = _select_top_mode(cat_pred, cat_probs)
                a_idx = np.arange(cat_unc.shape[0])
                top_sx = cat_unc[a_idx, top_idx, :, 0]
                top_sy = cat_unc[a_idx, top_idx, :, 1]
                uncertainty_metrics["calibration"] = calibration_analysis(
                    top_sx, top_sy, pred_top, cat_tgt, cat_mask
                )

        result: dict[str, Any] = {
            **primary_agg,
            "focal_only": self.focal_only,
            "miss_threshold_m": self.miss_threshold_m,
            "focal_metrics": focal_agg,
            "all_agent_metrics": all_agg,
            "uncertainty": uncertainty_metrics,
            "per_scene": primary_scenes,
            "by_scenario": scenario_metrics(by_scenario),
            "params": count_parameters(model),
            "latency": None,
            "protocol": {
                "single_mode_selection": "argmax(mode_probs)",
                "multimodal_selection": "independent min over K modes",
                "miss_rate_threshold_m": self.miss_threshold_m,
                "miss_rate_rule": "best-of-K FDE > threshold_m (<= threshold_m is a hit)",
                "primary_scope": "focal_agent" if self.focal_only else "all_valid_agents",
            },
        }

        if measure_latency and latency_batch is not None:
            try:
                result["latency"] = measure_inference_latency(
                    model,
                    latency_batch,
                    n_warmup=latency_n_warmup,
                    n_runs=latency_n_runs,
                    device=self.device,
                )
            except Exception as exc:
                result["latency"] = {"error": str(exc)}

        return result

    def compare_models(
        self,
        models: dict[str, torch.nn.Module],
        loader: Any,
        measure_latency: bool = True,
    ) -> dict[str, dict[str, Any]]:
        """Evaluate each model on the same *loader* and return a comparison dict."""
        results: dict[str, dict[str, Any]] = {}
        for name, model in models.items():
            print(f"[ModelEvaluator] Evaluating {name!r} ...")
            t0 = time.perf_counter()
            res = self.evaluate(model, loader, measure_latency=measure_latency)
            elapsed = time.perf_counter() - t0
            res["wall_time_s"] = elapsed
            results[name] = res
            print(
                f"  {name}: ADE={res['ade']:.3f} m  FDE={res['fde']:.3f} m  "
                f"minADE@6={res['min_ade_k']:.3f} m  minFDE@6={res['min_fde_k']:.3f} m  "
                f"MR@6={res['miss_rate_k']:.3f}  ({elapsed:.1f}s)"
            )
        return results

    def save_results(
        self,
        results: dict[str, Any],
        output_path: str | Path,
    ) -> None:
        """Save a single-model evaluate() result to JSON (excluding per_scene)."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        summary = {k: v for k, v in results.items() if k != "per_scene"}
        with open(output_path, "w") as f:
            json.dump(summary, f, indent=2, default=float)
        print(f"[ModelEvaluator] Results saved → {output_path}")

    def save_comparison(
        self,
        comparison: dict[str, dict[str, Any]],
        output_dir: str | Path,
    ) -> None:
        """Save compare_models() result: one JSON per model + summary CSV."""
        import pandas as pd

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        rows = []
        for name, res in comparison.items():
            self.save_results(res, output_dir / f"{name}_eval.json")
            lat = res.get("latency") or {}
            unc = res.get("uncertainty") or {}
            nll = (unc.get("bivariate_nll") or {}).get("nll_mean", float("nan"))
            ece = (unc.get("calibration") or {}).get("ece", float("nan"))
            rows.append({
                "model": name,
                "ADE (m)": res.get("ade", float("nan")),
                "FDE (m)": res.get("fde", float("nan")),
                "minADE@6 (m)": res.get("min_ade_k", float("nan")),
                "minFDE@6 (m)": res.get("min_fde_k", float("nan")),
                "MissRate@6": res.get("miss_rate_k", float("nan")),
                "NLL": nll,
                "ECE": ece,
                "Latency (ms)": lat.get("mean_ms", float("nan")),
                "Params": (res.get("params") or {}).get("total", 0),
                "Trainable": (res.get("params") or {}).get("trainable", 0),
            })
        df = pd.DataFrame(rows)
        csv_path = output_dir / "comparison_table.csv"
        df.to_csv(csv_path, index=False)
        print(f"[ModelEvaluator] Comparison table → {csv_path}")
        print(df.to_string(index=False))
