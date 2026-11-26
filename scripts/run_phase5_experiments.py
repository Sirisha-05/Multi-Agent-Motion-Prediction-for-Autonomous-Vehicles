"""Phase 5 Research Experiment Runner on Genuine Argoverse 2 Splits.

Executes:
  1. 3-seed benchmark (seeds 42, 123, 2026) for CV, Social LSTM, Interaction Transformer
  2. Ablation study (seed 42): Full vs No-A2A vs No-Map vs No-Uncertainty-NLL
  3. Scenario-wise evaluation on held-out test.npz using kinematic + density labels
  4. Safety & proximity-alert conflict analysis on held-out test.npz
  5. Publication-quality PNG plots and CSV/JSON research exports

Strict data discipline:
  - Training & early stopping use ONLY train.npz and val.npz.
  - test.npz is used ONLY for final evaluation (never tuning or selection).
  - Existing checkpoints (e.g. av2_s42_lstm, av2_s42_transformer) are reused if present.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from mobi05.core.config import load_experiment_config
from mobi05.core.device import resolve_device
from mobi05.core.registry import MODEL_REGISTRY
from mobi05.evaluation.evaluator import ModelEvaluator
from mobi05.evaluation.metrics import scenario_metrics
from mobi05.evaluation.plotting import (
    plot_calibration,
    plot_comparison_table,
    plot_training_curves,
)
from mobi05.evaluation.safety import detect_trajectory_conflicts, time_to_conflict
from mobi05.evaluation.scenario_classifier import classify_av2_scene_kinematics
from mobi05.models import (  # noqa: F401
    ConstantVelocityPredictor,
    InteractionTransformerPredictor,
    SocialLSTMPredictor,
)
from mobi05.training import SceneDataset, TrainConfig, Trainer, make_scene_dataloader


def _train_if_needed(
    cfg: dict[str, Any],
    train_loader: Any,
    val_loader: Any,
    ckpt_dir: Path,
    seed: int,
    force: bool = False,
) -> Path:
    best_pt = ckpt_dir / "best.pt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "resolved_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    if best_pt.exists() and not force:
        print(f"  [Reusing existing checkpoint] {best_pt}")
        return best_pt

    tcfg = TrainConfig.from_config(cfg, checkpoint_dir=str(ckpt_dir), seed=seed)
    model_cls = MODEL_REGISTRY._items[cfg["model"]["type"]]
    model = model_cls.from_config(cfg)
    trainer = Trainer(model, cfg, tcfg)
    summary = trainer.fit(train_loader, val_loader)
    print(f"  [Trained] {ckpt_dir} -> val_minADE={summary['final_val_focal_minade']:.3f}m, VRAM={summary['peak_vram_mb']:.1f}MiB")
    return best_pt


def _load_model(cfg: dict[str, Any], ckpt_path: Path | None, device: torch.device) -> torch.nn.Module:
    model_cls = MODEL_REGISTRY._items[cfg["model"]["type"]]
    model = model_cls.from_config(cfg)
    if ckpt_path is not None:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state)
    return model.to(device).eval()


def _extract_summary_row(model_name: str, seed: int | str, res: dict[str, Any]) -> dict[str, Any]:
    focal = res["focal_metrics"]
    all_ag = res["all_agent_metrics"] or {}
    unc = res.get("uncertainty") or {}
    lat = res.get("latency") or {}
    return {
        "model": model_name,
        "seed": seed,
        "focal_ADE": focal["ade"],
        "focal_FDE": focal["fde"],
        "focal_minADE@6": focal["min_ade_k"],
        "focal_minFDE@6": focal["min_fde_k"],
        "focal_MR@6": focal["miss_rate_k"],
        "all_ADE": all_ag.get("ade", float("nan")),
        "all_FDE": all_ag.get("fde", float("nan")),
        "all_minADE@6": all_ag.get("min_ade_k", float("nan")),
        "all_minFDE@6": all_ag.get("min_fde_k", float("nan")),
        "all_MR@6": all_ag.get("miss_rate_k", float("nan")),
        "NLL": (unc.get("bivariate_nll") or {}).get("nll_mean", float("nan")),
        "ECE": (unc.get("calibration") or {}).get("ece", float("nan")),
        "Brier": (unc.get("brier_score") or {}).get("brier_score", float("nan")),
        "Entropy": (unc.get("mode_probs") or {}).get("mean_entropy", float("nan")),
        "Latency_ms": lat.get("mean_ms", float("nan")),
        "Params": (res.get("params") or {}).get("total", 0),
    }


def _aggregate_multiseed(rows: list[dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    num_cols = [c for c in df.columns if c not in ("model", "seed")]
    agg_rows = []
    for model_name, grp in df.groupby("model", sort=False):
        rec: dict[str, Any] = {"model": model_name, "n_seeds": len(grp)}
        for col in num_cols:
            vals = grp[col].dropna().to_numpy(dtype=float)
            if vals.size == 0:
                rec[f"{col}_mean"] = float("nan")
                rec[f"{col}_std"] = float("nan")
                rec[col] = "N/A"
            else:
                m, s = float(vals.mean()), float(vals.std())
                rec[f"{col}_mean"] = m
                rec[f"{col}_std"] = s
                rec[col] = f"{m:.3f} ± {s:.3f}" if col not in ("Params",) else f"{int(m):,}"
        agg_rows.append(rec)
    return pd.DataFrame(agg_rows)


def _run_scenario_wise_eval(
    models: dict[str, torch.nn.Module],
    test_ds: SceneDataset,
    test_loader: Any,
    device: torch.device,
) -> pd.DataFrame:
    # Build kinematic + density tags per scene_id deterministically
    tags_by_sid: dict[str, list[str]] = {}
    for idx in range(len(test_ds)):
        sc = test_ds[idx]
        kin_tags = classify_av2_scene_kinematics(
            sc["agent_hist"].numpy(),
            sc["agent_hist_mask"].numpy(),
            sc["agent_future"].numpy(),
            sc["agent_future_mask"].numpy(),
            int(sc["focal_index"]),
        )
        raw_tags = [t for t in sc["scenario_tags"] if t.startswith("city_")]
        tags_by_sid[sc["scene_id"]] = kin_tags + raw_tags

    ev = ModelEvaluator(device=device, focal_only=True, miss_threshold_m=2.0)
    rows = []
    for m_name, model in models.items():
        res = ev.evaluate(model, test_loader, measure_latency=False, include_all_agents=False)
        by_tag: dict[str, list[dict[str, float]]] = {}
        for sm in res["per_scene"]:
            for tag in tags_by_sid.get(sm["scene_id"], []):
                by_tag.setdefault(tag, []).append(sm)
        agg = scenario_metrics(by_tag)
        for tag, metrics in sorted(agg.items()):
            rows.append({
                "model": m_name,
                "scenario_tag": tag,
                "n_scenes": len(by_tag[tag]),
                "minADE@6": metrics.get("min_ade_k", float("nan")),
                "minFDE@6": metrics.get("min_fde_k", float("nan")),
                "ADE": metrics.get("ade", float("nan")),
                "FDE": metrics.get("fde", float("nan")),
                "MissRate@6": metrics.get("miss_rate_k", float("nan")),
            })
    return pd.DataFrame(rows)


def _run_safety_analysis(
    models: dict[str, torch.nn.Module],
    test_loader: Any,
    device: torch.device,
) -> pd.DataFrame:
    rows = []
    with torch.no_grad():
        for m_name, model in models.items():
            model = model.to(device).eval()
            total_alerts = 0
            scenes_with_alerts = 0
            total_scenes = 0
            min_ttcs: list[float] = []

            for batch in test_loader:
                batch_dev = batch.to(device)
                out = model(batch_dev)
                pred_np = out.trajectories.cpu().float().numpy()  # [B, A, K, T, 2]
                probs_np = out.mode_probs.cpu().float().numpy()   # [B, A, K]
                valid_a_mask = batch.agent_hist_mask.any(dim=-1).cpu().numpy()  # [B, A]

                for bi in range(pred_np.shape[0]):
                    total_scenes += 1
                    active_idx = np.flatnonzero(valid_a_mask[bi])
                    if active_idx.size < 2:
                        continue
                    top_k = np.argmax(probs_np[bi, active_idx], axis=-1)
                    top_traj = pred_np[bi, active_idx, top_k]  # [A_active, T, 2]
                    aids = [f"a_{i}" for i in active_idx]
                    events = detect_trajectory_conflicts(top_traj, aids, threshold_m=1.5)
                    if events:
                        scenes_with_alerts += 1
                        total_alerts += len(events)
                    # Min TTC across active pairs
                    scene_ttcs = []
                    for ii in range(len(active_idx)):
                        for jj in range(ii + 1, len(active_idx)):
                            ttc = time_to_conflict(top_traj[ii], top_traj[jj], threshold_m=3.5, dt=0.1)
                            if ttc is not None:
                                scene_ttcs.append(ttc)
                    if scene_ttcs:
                        min_ttcs.append(min(scene_ttcs))

            rows.append({
                "model": m_name,
                "label": "PROXIMITY ALERTS (not confirmed collisions)",
                "scenes_evaluated": total_scenes,
                "scenes_with_proximity_alert": scenes_with_alerts,
                "alert_scene_rate": scenes_with_alerts / max(total_scenes, 1),
                "total_proximity_events": total_alerts,
                "mean_min_ttc_sec": float(np.mean(min_ttcs)) if min_ttcs else float("nan"),
            })
    return pd.DataFrame(rows)


def _plot_multiseed_comparison(agg_df: pd.DataFrame, fig_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    metrics = [("focal_minADE@6", "Focal minADE@6 (m)"), ("focal_minFDE@6", "Focal minFDE@6 (m)"), ("NLL", "Bivariate NLL")]
    colors = ["#4C72B0", "#DD8452", "#55A868"]
    for ax, (col, title) in zip(axes, metrics):
        means = agg_df[f"{col}_mean"].to_numpy()
        stds = agg_df[f"{col}_std"].to_numpy()
        bars = ax.bar(agg_df["model"], means, yerr=stds, capsize=4, color=colors[:len(agg_df)])
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
        ax.tick_params(axis="x", rotation=15)
    fig.suptitle("Argoverse 2 Held-Out Test (200 Scenes) — 3-Seed Mean ± Std", fontsize=11)
    fig.tight_layout()
    out = fig_dir / "multiseed_benchmark_comparison.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MOBI-05 Phase 5 Argoverse 2 Research Experiments.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    parser.add_argument("--force-retrain", action="store_true")
    parser.add_argument("--out-dir", default="artifacts/experiments/phase5_av2")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    tables_dir = out_dir / "tables"
    figures_dir = out_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(args.device)
    data_dir = Path("data/processed/argoverse2")
    train_ds = SceneDataset.from_npz(data_dir / "train.npz")
    val_ds = SceneDataset.from_npz(data_dir / "val.npz")
    test_ds = SceneDataset.from_npz(data_dir / "test.npz")

    val_loader = make_scene_dataloader(val_ds, batch_size=args.batch_size, shuffle=False, seed=42, num_workers=0, pin_memory=(device.type == "cuda"))
    test_loader = make_scene_dataloader(test_ds, batch_size=args.batch_size, shuffle=False, seed=42, num_workers=0, pin_memory=(device.type == "cuda"))

    evaluator = ModelEvaluator(device=device, focal_only=True, miss_threshold_m=2.0)

    # ------------------------------------------------------------------
    # 1. Three-seed benchmark (CV, Social LSTM, Interaction Transformer)
    # ------------------------------------------------------------------
    print("\n=== [Phase 5.1] 3-Seed Benchmark on Argoverse 2 ===")
    seed_rows: list[dict[str, Any]] = []
    s42_evals: dict[str, dict[str, Any]] = {}

    # Constant Velocity (deterministic baseline)
    cv_cfg = load_experiment_config(dataset_config="configs/dataset/argoverse2.yaml", model_config="configs/model/cv.yaml")
    cv_model = _load_model(cv_cfg, None, device)
    cv_res = evaluator.evaluate(cv_model, test_loader, measure_latency=True)
    s42_evals["constant_velocity"] = cv_res
    for s in args.seeds:
        seed_rows.append(_extract_summary_row("constant_velocity", s, cv_res))

    # Social LSTM & Interaction Transformer across all 3 seeds
    for m_key, m_cfg_path, short in [
        ("social_lstm", "configs/model/lstm.yaml", "lstm"),
        ("interaction_transformer", "configs/model/transformer.yaml", "transformer"),
    ]:
        for s in args.seeds:
            print(f"\n--- {m_key} | seed={s} ---")
            cfg = load_experiment_config(
                dataset_config="configs/dataset/argoverse2.yaml",
                model_config=m_cfg_path,
                overrides={"training": {"epochs": args.epochs, "batch_size": args.batch_size}, "hardware": {"device": args.device}},
            )
            train_loader = make_scene_dataloader(train_ds, batch_size=args.batch_size, shuffle=True, seed=s, num_workers=0, pin_memory=(device.type == "cuda"))
            ckpt_dir = Path(f"artifacts/checkpoints/av2_s{s}_{short}")
            best_pt = _train_if_needed(cfg, train_loader, val_loader, ckpt_dir, seed=s, force=args.force_retrain)
            model = _load_model(cfg, best_pt, device)
            res = evaluator.evaluate(model, test_loader, measure_latency=True)
            evaluator.save_results(res, out_dir / "per_seed" / f"{m_key}_s{s}_test.json")
            seed_rows.append(_extract_summary_row(m_key, s, res))
            if s == args.seeds[0]:
                s42_evals[m_key] = res

    pd.DataFrame(seed_rows).to_csv(tables_dir / "multiseed_per_seed.csv", index=False)
    agg_df = _aggregate_multiseed(seed_rows)
    agg_df.to_csv(tables_dir / "multiseed_benchmark.csv", index=False)
    (tables_dir / "multiseed_benchmark.json").write_text(agg_df.to_json(orient="records", indent=2), encoding="utf-8")
    print("\n[3-Seed Benchmark Summary]")
    print(agg_df[["model", "focal_minADE@6", "focal_minFDE@6", "focal_MR@6", "NLL", "ECE", "Latency_ms", "Params"]].to_string(index=False))

    # ------------------------------------------------------------------
    # 2. Ablation Studies (seed 42): Full vs No-A2A vs No-Map vs No-NLL
    # ------------------------------------------------------------------
    print("\n=== [Phase 5.2] Ablation Studies (seed=42) ===")
    ablation_specs = [
        ("full_model", {}, Path("artifacts/checkpoints/av2_s42_transformer")),
        ("no_a2a_interaction", {"model": {"use_a2a_interaction": False}}, Path("artifacts/checkpoints/av2_ablation_no_a2a_s42")),
        ("no_map", {"model": {"use_map": False}}, Path("artifacts/checkpoints/av2_ablation_no_map_s42")),
        ("no_uncertainty_nll", {"model": {"use_uncertainty_nll": False}}, Path("artifacts/checkpoints/av2_ablation_no_nll_s42")),
    ]
    ablation_rows: list[dict[str, Any]] = []
    train_loader_42 = make_scene_dataloader(train_ds, batch_size=args.batch_size, shuffle=True, seed=42, num_workers=0, pin_memory=(device.type == "cuda"))

    for ab_name, ab_over, ckpt_dir in ablation_specs:
        print(f"\n--- Ablation: {ab_name} ---")
        overrides = {"training": {"epochs": args.epochs, "batch_size": args.batch_size}, "hardware": {"device": args.device}}
        for k, v in ab_over.items():
            overrides.setdefault(k, {}).update(v)
        cfg = load_experiment_config(
            dataset_config="configs/dataset/argoverse2.yaml",
            model_config="configs/model/transformer.yaml",
            overrides=overrides,
        )
        best_pt = _train_if_needed(cfg, train_loader_42, val_loader, ckpt_dir, seed=42, force=args.force_retrain)
        model = _load_model(cfg, best_pt, device)
        res = evaluator.evaluate(model, test_loader, measure_latency=True)
        evaluator.save_results(res, out_dir / "ablations" / f"{ab_name}_s42_test.json")
        row = _extract_summary_row(ab_name, 42, res)
        ablation_rows.append(row)

    ab_df = pd.DataFrame(ablation_rows)
    ab_df.to_csv(tables_dir / "ablations_summary.csv", index=False)
    (tables_dir / "ablations_summary.json").write_text(ab_df.to_json(orient="records", indent=2), encoding="utf-8")
    print("\n[Ablations Summary]")
    print(ab_df[["model", "focal_minADE@6", "focal_minFDE@6", "focal_MR@6", "NLL", "ECE"]].to_string(index=False))

    # ------------------------------------------------------------------
    # 3. Scenario-Wise & Safety Analysis (seed 42 models on test.npz)
    # ------------------------------------------------------------------
    print("\n=== [Phase 5.3] Scenario-Wise & Safety Analysis ===")
    lstm_42_cfg = load_experiment_config(dataset_config="configs/dataset/argoverse2.yaml", model_config="configs/model/lstm.yaml")
    tf_42_cfg = load_experiment_config(dataset_config="configs/dataset/argoverse2.yaml", model_config="configs/model/transformer.yaml")
    s42_models = {
        "constant_velocity": cv_model,
        "social_lstm": _load_model(lstm_42_cfg, Path("artifacts/checkpoints/av2_s42_lstm/best.pt"), device),
        "interaction_transformer": _load_model(tf_42_cfg, Path("artifacts/checkpoints/av2_s42_transformer/best.pt"), device),
    }

    scen_df = _run_scenario_wise_eval(s42_models, test_ds, test_loader, device)
    scen_df.to_csv(tables_dir / "scenario_wise_eval.csv", index=False)
    (tables_dir / "scenario_wise_eval.json").write_text(scen_df.to_json(orient="records", indent=2), encoding="utf-8")

    safety_df = _run_safety_analysis(s42_models, test_loader, device)
    safety_df.to_csv(tables_dir / "safety_proximity_summary.csv", index=False)
    (tables_dir / "safety_proximity_summary.json").write_text(safety_df.to_json(orient="records", indent=2), encoding="utf-8")
    print("\n[Safety Proximity Summary]")
    print(safety_df.to_string(index=False))

    # ------------------------------------------------------------------
    # 4. Publication Plots
    # ------------------------------------------------------------------
    print("\n=== [Phase 5.4] Generating Publication Plots ===")
    _plot_multiseed_comparison(agg_df, figures_dir)
    plot_comparison_table(ab_df.rename(columns={"focal_minADE@6": "minADE@6 (m)"}), metric_col="minADE@6 (m)", output_dir=figures_dir, title="Interaction Transformer Ablations (minADE@6)")
    for m_name, res in s42_evals.items():
        cal = (res.get("uncertainty") or {}).get("calibration")
        if cal:
            plot_calibration(cal, model_name=m_name, output_dir=figures_dir)
    for hist_p, label in [
        (Path("artifacts/checkpoints/av2_s42_lstm/history.jsonl"), "av2_s42_lstm"),
        (Path("artifacts/checkpoints/av2_s42_transformer/history.jsonl"), "av2_s42_transformer"),
    ]:
        if hist_p.exists():
            p = plot_training_curves(hist_p, output_dir=figures_dir, title=f"Training Curves — {label}")
            # Rename to avoid overwriting default stem
            target_p = figures_dir / f"training_curves_{label}.png"
            if p != target_p:
                p.replace(target_p)

    print(f"\n[Phase 5] All tables and figures saved to {out_dir}")


if __name__ == "__main__":
    main()
