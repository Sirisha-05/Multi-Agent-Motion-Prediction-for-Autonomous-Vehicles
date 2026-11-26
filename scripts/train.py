"""CLI training script supporting CPU/CUDA AMP training on synthetic or AV2 NPZ splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mobi05.core.config import load_experiment_config
from mobi05.core.registry import MODEL_REGISTRY
from mobi05.models import (  # noqa: F401 - ensures model registration
    ConstantVelocityPredictor,
    InteractionTransformerPredictor,
    SocialLSTMPredictor,
)
from mobi05.training import SceneDataset, TrainConfig, Trainer, make_scene_dataloader


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a MOBI-05 motion prediction model.")
    parser.add_argument("--dataset-config", default="configs/dataset/synthetic.yaml")
    parser.add_argument("--model-config", default="configs/model/transformer.yaml")
    parser.add_argument("--data-dir", default=None, help="Processed dataset directory containing train.npz / val.npz")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None, help="auto | cuda | cpu")
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()

    overrides: dict = {}
    if args.epochs is not None:
        overrides.setdefault("training", {})["epochs"] = args.epochs
    if args.batch_size is not None:
        overrides.setdefault("training", {})["batch_size"] = args.batch_size
    if args.device is not None:
        overrides.setdefault("hardware", {})["device"] = args.device

    cfg = load_experiment_config(
        dataset_config=args.dataset_config,
        model_config=args.model_config,
        overrides=overrides or None,
    )
    data_dir = Path(args.data_dir if args.data_dir is not None else cfg["dataset"]["processed_dir"])
    train_ds = SceneDataset.from_npz(data_dir / "train.npz")
    val_ds = SceneDataset.from_npz(data_dir / "val.npz")

    tcfg = TrainConfig.from_config(cfg, checkpoint_dir=args.checkpoint_dir, seed=args.seed)
    num_workers = int(cfg.get("hardware", {}).get("num_workers", 0))
    pin_mem = bool(cfg.get("hardware", {}).get("pin_memory", True))

    train_loader = make_scene_dataloader(
        train_ds,
        batch_size=tcfg.batch_size,
        shuffle=True,
        seed=tcfg.seed,
        num_workers=num_workers,
        pin_memory=pin_mem,
    )
    val_loader = make_scene_dataloader(
        val_ds,
        batch_size=tcfg.batch_size,
        shuffle=False,
        seed=tcfg.seed,
        num_workers=num_workers,
        pin_memory=pin_mem,
    )

    model_cls = MODEL_REGISTRY._items[cfg["model"]["type"]]
    model = model_cls.from_config(cfg)
    trainer = Trainer(model, cfg, tcfg)

    if not trainer.has_trainable:
        stats = trainer.evaluate_loader(val_loader)
        print(json.dumps({"model": cfg["model"]["name"], "dataset_label": cfg["dataset"].get("label"), **stats}, indent=2))
        return

    summary = trainer.fit(train_loader, val_loader, resume_from=args.resume)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
