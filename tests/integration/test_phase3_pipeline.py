"""Phase 3 integration test: Studio -> NPZ -> SceneDataset -> CV/LSTM/Transformer -> Checkpoints."""

from __future__ import annotations

from pathlib import Path

import torch

from mobi05.adapters import (
    SplitConfig,
    StudioAdapter,
    VectorizerConfig,
    save_canonical_dataset_npz,
    split_canonical_scenes,
)
from mobi05.core.config import load_experiment_config
from mobi05.models import (
    ConstantVelocityPredictor,
    InteractionTransformerPredictor,
    SocialLSTMPredictor,
)
from mobi05.training import SceneDataset, TrainConfig, Trainer, make_scene_dataloader


def test_end_to_end_synthetic_training_and_eval_all_models(tmp_path: Path) -> None:
    cfg = load_experiment_config(
        dataset_config="configs/dataset/synthetic.yaml",
        model_config="configs/model/transformer.yaml",
        overrides={
            "training": {"epochs": 2, "batch_size": 4, "grad_accum_steps": 1},
            "hardware": {"device": "cpu", "amp": False},
        },
    )
    adapter = StudioAdapter(vectorizer_config=VectorizerConfig.from_config(cfg))
    scenes = adapter.load_canonical_scenes(num_scenes=26, base_seed=42)
    part, _ = split_canonical_scenes(scenes, SplitConfig(seed=42))
    save_canonical_dataset_npz(part["train"], tmp_path, "train")
    save_canonical_dataset_npz(part["val"], tmp_path, "val")

    train_ds = SceneDataset.from_npz(tmp_path / "train.npz")
    val_ds = SceneDataset.from_npz(tmp_path / "val.npz")
    train_loader = make_scene_dataloader(train_ds, batch_size=4, shuffle=True, seed=42, pin_memory=False)
    val_loader = make_scene_dataloader(val_ds, batch_size=4, shuffle=False, seed=42, pin_memory=False)

    # 1. Constant Velocity baseline eval
    cv_cfg = load_experiment_config(
        dataset_config="configs/dataset/synthetic.yaml",
        model_config="configs/model/cv.yaml",
        overrides={"hardware": {"device": "cpu", "amp": False}},
    )
    cv = ConstantVelocityPredictor.from_config(cv_cfg)
    cv_stats = Trainer(cv, cv_cfg).evaluate_loader(val_loader)
    assert cv_stats["val_focal_minade"] >= 0.0

    # 2. Interaction Transformer training + checkpoint reload parity
    tf = InteractionTransformerPredictor.from_config(cfg)
    tcfg = TrainConfig.from_config(cfg, checkpoint_dir=str(tmp_path / "tf_ckpt"))
    summary = Trainer(tf, cfg, tcfg).fit(train_loader, val_loader)
    assert summary["epochs_ran"] == 2
    assert (tmp_path / "tf_ckpt" / "best.pt").exists()

    tf_reloaded = InteractionTransformerPredictor.from_config(cfg)
    trainer_reload = Trainer(tf_reloaded, cfg, tcfg)
    trainer_reload.load_checkpoint(tmp_path / "tf_ckpt" / "best.pt", load_optimizer=False)
    re_stats = trainer_reload.evaluate_loader(val_loader)
    assert abs(re_stats["val_loss"] - summary["best_val_loss"]) < 1e-4

    # 3. Social LSTM quick smoke
    lstm_cfg = load_experiment_config(
        dataset_config="configs/dataset/synthetic.yaml",
        model_config="configs/model/lstm.yaml",
        overrides={"training": {"epochs": 1, "batch_size": 4, "grad_accum_steps": 1}, "hardware": {"device": "cpu", "amp": False}},
    )
    lstm = SocialLSTMPredictor.from_config(lstm_cfg)
    lstm_sum = Trainer(lstm, lstm_cfg, TrainConfig.from_config(lstm_cfg, checkpoint_dir=str(tmp_path / "lstm_ckpt"))).fit(
        train_loader, val_loader
    )
    assert lstm_sum["epochs_ran"] == 1
