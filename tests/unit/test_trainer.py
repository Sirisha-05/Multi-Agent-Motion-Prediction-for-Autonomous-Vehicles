"""Stage 4 Phase 3 tests: Trainer, checkpoint save/resume, early stopping, and VRAM monitor."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from mobi05.adapters import StudioAdapter
from mobi05.core.config import load_experiment_config
from mobi05.models import InteractionTransformerPredictor, SocialLSTMPredictor
from mobi05.training import SceneDataset, TrainConfig, Trainer, make_scene_dataloader


def _make_mini_loaders(seed: int = 42):
    adapter = StudioAdapter()
    scenes = adapter.load_canonical_scenes(num_scenes=12, base_seed=seed)
    train_ds = SceneDataset.from_canonical_scenes(scenes[:8])
    val_ds = SceneDataset.from_canonical_scenes(scenes[8:])
    train_loader = make_scene_dataloader(train_ds, batch_size=4, shuffle=True, seed=seed, pin_memory=False)
    val_loader = make_scene_dataloader(val_ds, batch_size=4, shuffle=False, seed=seed, pin_memory=False)
    return train_loader, val_loader


def test_trainer_smoke_checkpoint_save_and_resume_cpu(tmp_path: Path) -> None:
    cfg = load_experiment_config(
        dataset_config="configs/dataset/synthetic.yaml",
        model_config="configs/model/lstm.yaml",
        overrides={"training": {"epochs": 2, "batch_size": 4, "grad_accum_steps": 1}, "hardware": {"device": "cpu", "amp": False}},
    )
    train_loader, val_loader = _make_mini_loaders()
    model = SocialLSTMPredictor.from_config(cfg)
    tcfg = TrainConfig.from_config(cfg, checkpoint_dir=str(tmp_path / "ckpt_lstm"))
    trainer = Trainer(model, cfg, tcfg)
    summary = trainer.fit(train_loader, val_loader)

    assert summary["epochs_ran"] == 2
    assert summary["is_synthetic"] is True
    assert (tmp_path / "ckpt_lstm" / "best.pt").exists()
    assert (tmp_path / "ckpt_lstm" / "last.pt").exists()
    assert (tmp_path / "ckpt_lstm" / "history.jsonl").exists()

    # Resume for 1 additional epoch
    cfg_res = load_experiment_config(
        dataset_config="configs/dataset/synthetic.yaml",
        model_config="configs/model/lstm.yaml",
        overrides={"training": {"epochs": 3, "batch_size": 4, "grad_accum_steps": 1}, "hardware": {"device": "cpu", "amp": False}},
    )
    model_2 = SocialLSTMPredictor.from_config(cfg_res)
    trainer_2 = Trainer(model_2, cfg_res, TrainConfig.from_config(cfg_res, checkpoint_dir=str(tmp_path / "ckpt_lstm")))
    resumed = trainer_2.fit(train_loader, val_loader, resume_from=tmp_path / "ckpt_lstm" / "last.pt")
    assert resumed["epochs_ran"] == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_trainer_cuda_amp_transformer_smoke_and_vram(tmp_path: Path) -> None:
    cfg = load_experiment_config(
        dataset_config="configs/dataset/synthetic.yaml",
        model_config="configs/model/transformer.yaml",
        overrides={"training": {"epochs": 2, "batch_size": 4, "grad_accum_steps": 1}, "hardware": {"device": "cuda", "amp": True}},
    )
    train_loader, val_loader = _make_mini_loaders()
    model = InteractionTransformerPredictor.from_config(cfg)
    tcfg = TrainConfig.from_config(cfg, checkpoint_dir=str(tmp_path / "ckpt_tf"))
    trainer = Trainer(model, cfg, tcfg)
    summary = trainer.fit(train_loader, val_loader)

    assert summary["device"] == "cuda"
    assert summary["amp_enabled"] is True
    assert summary["within_vram_budget"] is True
    assert summary["peak_vram_mb"] > 0.0
    assert summary["peak_vram_mb"] < 3500.0
