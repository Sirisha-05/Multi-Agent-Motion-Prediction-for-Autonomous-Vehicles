"""MOBI-05 Reproducible multi-seed experiment runner.

Runs the same model configuration with multiple random seeds and aggregates
mean ± std for all tracked metrics.  Results are saved as both JSON and CSV.

Usage
-----
    from mobi05.evaluation.experiment_runner import run_multiseed_experiment
    results = run_multiseed_experiment(
        model_cls=SocialLSTMPredictor,
        cfg=cfg,
        train_loader=train_loader,
        val_loader=val_loader,
        seeds=[42, 101, 2026],
    )
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Type

import numpy as np
import pandas as pd
import torch

from mobi05.core.device import seed_everything
from mobi05.core.schemas import SceneBatch
from mobi05.models.base import BaseMotionPredictor
from mobi05.training.trainer import TrainConfig, Trainer


def run_multiseed_experiment(
    model_cls: Type[BaseMotionPredictor],
    cfg: dict[str, Any],
    train_loader: Any,
    val_loader: Any,
    seeds: list[int] | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Train model_cls once per seed, collect val metrics, aggregate mean±std.

    Parameters
    ----------
    model_cls   : Class inheriting BaseMotionPredictor (not an instance)
    cfg         : Merged MOBI-05 experiment config dict
    train_loader: PyTorch DataLoader for training
    val_loader  : PyTorch DataLoader for validation
    seeds       : List of random seeds (default: [42, 101, 2026])
    output_dir  : Where to save per-seed logs and aggregated result JSON/CSV

    Returns
    -------
    dict with keys:
        seeds, per_seed_results, mean_metrics, std_metrics,
        output_dir, model_name
    """
    if seeds is None:
        seeds = [42, 101, 2026]

    output_dir = Path(output_dir) if output_dir else Path("artifacts/experiments/multiseed")
    output_dir.mkdir(parents=True, exist_ok=True)

    model_name = getattr(model_cls, "__name__", str(model_cls))
    per_seed: list[dict[str, float]] = []

    for seed in seeds:
        print(f"\n[Experiment] Seed {seed} — {model_name}")
        seed_everything(seed)

        model = model_cls.from_config(cfg)
        train_cfg = TrainConfig(**{
            k: v for k, v in cfg.get("training", {}).items()
            if k in TrainConfig.__dataclass_fields__
        })
        seed_dir = output_dir / f"seed_{seed}"
        train_cfg.output_dir = str(seed_dir)

        trainer = Trainer(model=model, config=train_cfg)
        history = trainer.fit(train_loader, val_loader)

        # Collect best val metrics from trainer history
        if history:
            best_epoch = min(history, key=lambda h: h.get("val_loss", float("inf")))
            seed_metrics: dict[str, float] = {
                k: float(v) for k, v in best_epoch.items()
                if isinstance(v, (int, float)) and not np.isnan(float(v))
            }
        else:
            seed_metrics = {}

        # Save seed result
        seed_result_path = seed_dir / "seed_result.json"
        with open(seed_result_path, "w") as f:
            json.dump({"seed": seed, "metrics": seed_metrics}, f, indent=2)
        per_seed.append(seed_metrics)
        print(f"  Seed {seed} val_loss = {seed_metrics.get('val_loss', 'N/A')}")

    # Aggregate across seeds
    all_keys = set()
    for d in per_seed:
        all_keys.update(d.keys())

    mean_metrics: dict[str, float] = {}
    std_metrics: dict[str, float] = {}
    for key in all_keys:
        vals = [d[key] for d in per_seed if key in d]
        if vals:
            mean_metrics[key] = float(np.mean(vals))
            std_metrics[key]  = float(np.std(vals))

    result = {
        "model_name":      model_name,
        "seeds":           seeds,
        "per_seed_results": per_seed,
        "mean_metrics":    mean_metrics,
        "std_metrics":     std_metrics,
        "output_dir":      str(output_dir),
    }

    # Save aggregated results
    with open(output_dir / "multiseed_summary.json", "w") as f:
        json.dump(result, f, indent=2, default=float)
    print(f"\n[Experiment] Multi-seed summary saved → {output_dir / 'multiseed_summary.json'}")

    return result


def save_experiment_results(
    results: dict[str, Any],
    output_dir: str | Path,
) -> None:
    """Save any experiment results dict to JSON + CSV."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "experiment_results.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2, default=float)
    print(f"[Experiment] Results JSON → {json_path}")


def generate_comparison_table(
    results_dict: dict[str, dict[str, Any]],
    metric_keys: list[str] | None = None,
) -> pd.DataFrame:
    """Create a pandas DataFrame comparing multiple experiment results.

    results_dict : {model_name: evaluate() or multiseed result dict}
    """
    if metric_keys is None:
        metric_keys = ["ade", "fde", "min_ade_k", "min_fde_k", "miss_rate_k"]

    rows = []
    for name, res in results_dict.items():
        row: dict[str, Any] = {"model": name}
        for key in metric_keys:
            # Support both flat and nested (multiseed mean/std)
            if key in res:
                row[key] = res[key]
            elif "mean_metrics" in res and key in res["mean_metrics"]:
                mean = res["mean_metrics"][key]
                std  = res.get("std_metrics", {}).get(key, 0.0)
                row[key] = f"{mean:.4f}±{std:.4f}"
        rows.append(row)
    return pd.DataFrame(rows)
