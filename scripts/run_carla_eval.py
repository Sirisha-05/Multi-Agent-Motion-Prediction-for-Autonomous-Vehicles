"""Evaluate existing CV, Social LSTM, and Interaction Transformer checkpoints on CARLA.

Strictly enforces source separation:
  - Refuses to run on Argoverse 2 or synthetic data paths/manifests.
  - Preserves existing AV2 checkpoints read-only.
  - Exports CARLA simulator results separately to ``artifacts/experiments/carla_eval/``
    with explicit domain-shift documentation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from mobi05.core.config import load_experiment_config
from mobi05.core.device import resolve_device
from mobi05.core.registry import MODEL_REGISTRY
from mobi05.evaluation.evaluator import ModelEvaluator
from mobi05.evaluation.safety import export_failure_cases
from mobi05.models import (  # noqa: F401
    ConstantVelocityPredictor,
    InteractionTransformerPredictor,
    SocialLSTMPredictor,
)
from mobi05.training import SceneDataset, make_scene_dataloader


def _assert_carla_dataset_only(data_dir: Path, split: str) -> Path:
    """Prevent accidental evaluation on Argoverse 2 or synthetic NPZ files."""
    parts_lower = [p.lower() for p in data_dir.parts]
    if any(p in ("argoverse2", "av2") or "argoverse" in p or "synthetic" in p for p in parts_lower):
        raise ValueError(
            f"Refusing to run CARLA evaluation on non-CARLA directory: {data_dir}"
        )
    npz_path = data_dir / f"{split}.npz"
    manifest_path = data_dir / f"{split}_manifest.json"
    if not npz_path.exists():
        raise FileNotFoundError(
            f"Processed CARLA split not found: {npz_path}. "
            "Record genuine CARLA traces and preprocess them to data/processed/carla/ first."
        )
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Required CARLA manifest not found: {manifest_path}. "
            "Refusing to trust directory name without verified CARLA provenance."
        )
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"CARLA manifest is empty or malformed: {manifest_path}")
    sources = {e.get("source") for e in entries}
    if sources != {"carla"} or any(bool(e.get("is_synthetic", False)) for e in entries):
        raise ValueError(f"Expected non-synthetic source={{'carla'}} in {manifest_path}, got sources={sources}")
    return npz_path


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
    parser = argparse.ArgumentParser(description="Evaluate MOBI-05 models on processed CARLA traces.")
    parser.add_argument("--dataset-config", default="configs/dataset/carla.yaml")
    parser.add_argument("--data-dir", default=None, help="Processed CARLA directory (default: data/processed/carla)")
    parser.add_argument("--split", default="test")
    parser.add_argument(
        "--lstm-checkpoint",
        default="artifacts/checkpoints/av2_s42_lstm/best.pt",
        help="Read-only AV2-trained Social LSTM checkpoint",
    )
    parser.add_argument(
        "--transformer-checkpoint",
        default="artifacts/checkpoints/av2_s42_transformer/best.pt",
        help="Read-only AV2-trained Interaction Transformer checkpoint",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", default="artifacts/experiments/carla_eval")
    args = parser.parse_args()

    cfg = load_experiment_config(dataset_config=args.dataset_config)
    data_dir = Path(args.data_dir if args.data_dir is not None else cfg["dataset"]["processed_dir"])
    npz_path = _assert_carla_dataset_only(data_dir, args.split)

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

    models = {
        "constant_velocity": _load_model("configs/model/cv.yaml", None, device),
        "social_lstm_av2_transfer": _load_model("configs/model/lstm.yaml", args.lstm_checkpoint, device),
        "interaction_transformer_av2_transfer": _load_model("configs/model/transformer.yaml", args.transformer_checkpoint, device),
    }

    evaluator = ModelEvaluator(device=device, focal_only=True, miss_threshold_m=2.0)
    comparison = evaluator.compare_models(models, loader, measure_latency=True)

    out_dir = Path(args.output_dir)
    evaluator.save_comparison(comparison, out_dir)
    for name, res in comparison.items():
        if res.get("per_scene"):
            export_failure_cases(res, out_dir / "failures" / name, top_k=20)

    notes = {
        "source": "carla",
        "evaluation_type": "cross_domain_zero_shot_transfer",
        "trained_on": "argoverse2 (1,600 train / 200 val, seed 42)",
        "evaluated_on": str(npz_path),
        "domain_shift_limitations": [
            "Models were trained on real-world Argoverse 2 U.S. city logs and evaluated zero-shot on CARLA simulator dynamics.",
            "CARLA Traffic Manager autopilot and WalkerAIController kinematics differ from human driving distributions.",
            "CARLA map lane geometry and synthetic boundary widths differ from Argoverse 2 HD maps.",
        ],
    }
    (out_dir / "carla_eval_metadata.json").write_text(json.dumps(notes, indent=2), encoding="utf-8")
    print(f"[run_carla_eval] Exported CARLA evaluation + domain-shift metadata -> {out_dir}")


if __name__ == "__main__":
    main()
