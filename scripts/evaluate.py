"""Unified CLI evaluation script for Constant Velocity, Social LSTM, and Interaction Transformer."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch

from mobi05.core.config import load_experiment_config
from mobi05.core.device import resolve_device
from mobi05.core.registry import MODEL_REGISTRY
from mobi05.evaluation.evaluator import ModelEvaluator
from mobi05.evaluation.safety import export_failure_cases
from mobi05.models import (  # noqa: F401 - ensures model registration
    ConstantVelocityPredictor,
    InteractionTransformerPredictor,
    SocialLSTMPredictor,
)
from mobi05.training import SceneDataset, make_scene_dataloader


def _load_model(model_config: str, checkpoint_path: str | None, device: torch.device) -> torch.nn.Module:
    cfg = load_experiment_config(model_config=model_config)
    model_cls = MODEL_REGISTRY._items[cfg["model"]["type"]]
    model = model_cls.from_config(cfg)
    if checkpoint_path and checkpoint_path.lower() != "none":
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state)
    return model.to(device).eval()


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate MOBI-05 models on a processed NPZ split.")
    parser.add_argument("--dataset-config", default="configs/dataset/synthetic.yaml")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--data-dir", default=None, help="Processed dataset directory containing <split>.npz")
    parser.add_argument(
        "--model-configs",
        nargs="+",
        default=["configs/model/cv.yaml", "configs/model/lstm.yaml", "configs/model/transformer.yaml"],
    )
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        default=["none", "none", "none"],
        help="Checkpoint paths aligned with --model-configs (use 'none' for CV or untrained).",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="auto", help="auto | cuda | cpu")
    parser.add_argument("--all-agents", action="store_true", help="Use all valid agents as primary scope.")
    parser.add_argument("--miss-threshold", type=float, default=2.0)
    parser.add_argument("--output-dir", default="artifacts/experiments/eval")
    args = parser.parse_args()

    if len(args.model_configs) != len(args.checkpoints):
        raise ValueError("--model-configs and --checkpoints must have the same length.")

    cfg = load_experiment_config(dataset_config=args.dataset_config)
    data_dir = Path(args.data_dir if args.data_dir is not None else cfg["dataset"]["processed_dir"])
    npz_path = data_dir / f"{args.split}.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"Split file not found: {npz_path}")

    device = resolve_device(args.device)
    ds = SceneDataset.from_npz(npz_path)
    loader = make_scene_dataloader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        seed=42,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    models: dict[str, torch.nn.Module] = {}
    for mcfg_path, ckpt_path in zip(args.model_configs, args.checkpoints):
        mcfg = load_experiment_config(model_config=mcfg_path)
        name = mcfg["model"]["name"]
        models[name] = _load_model(mcfg_path, ckpt_path, device)

    evaluator = ModelEvaluator(
        device=device,
        focal_only=not args.all_agents,
        miss_threshold_m=args.miss_threshold,
    )
    comparison = evaluator.compare_models(models, loader, measure_latency=True)

    out_dir = Path(args.output_dir)
    evaluator.save_comparison(comparison, out_dir)
    for name, res in comparison.items():
        if res.get("per_scene"):
            export_failure_cases(res, out_dir / "failures" / name, top_k=20)


if __name__ == "__main__":
    main()
