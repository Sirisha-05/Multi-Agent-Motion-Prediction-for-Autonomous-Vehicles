"""Phase 2 integration test: Road Studio -> Scenario Lab -> Vectorizer -> Splits -> NPZ -> SceneBatch."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from mobi05.adapters import (
    DatasetSplits,
    SplitConfig,
    StudioAdapter,
    VectorizerConfig,
    collate_canonical_scenes,
    save_canonical_dataset_npz,
    split_canonical_scenes,
)
from mobi05.core.config import load_experiment_config


def test_end_to_end_synthetic_cpu_pipeline(tmp_path: Path) -> None:
    cfg = load_experiment_config(dataset_config="configs/dataset/synthetic.yaml")
    vec_cfg = VectorizerConfig.from_config(cfg)
    adapter = StudioAdapter(
        vectorizer_config=vec_cfg,
        dt=float(cfg["horizon"]["dt"]),
        obs_noise_std_m=float(cfg["dataset"]["sensor_noise_std_m"]),
    )

    scenes = adapter.load_canonical_scenes(
        num_scenes=39,
        scenarios=cfg["dataset"]["scenarios"],
        base_seed=42,
    )
    assert len(scenes) == 39

    partitioned, splits = split_canonical_scenes(
        scenes,
        config=SplitConfig(
            train_ratio=cfg["dataset"]["split_ratios"]["train"],
            val_ratio=cfg["dataset"]["split_ratios"]["val"],
            test_ratio=cfg["dataset"]["split_ratios"]["test"],
            seed=42,
        ),
        config_snapshot=cfg,
    )
    splits.verify_disjoint()

    for split_name, split_scenes in partitioned.items():
        save_canonical_dataset_npz(split_scenes, tmp_path, split_name)
    splits_path = splits.save(tmp_path / "splits.json")

    loaded_splits = DatasetSplits.load(splits_path)
    assert sum(loaded_splits.counts.values()) == 39
    assert loaded_splits.counts["train"] > 0
    assert loaded_splits.counts["val"] > 0
    assert loaded_splits.counts["test"] > 0

    train_npz = np.load(tmp_path / "train.npz")
    train_manifest = json.loads((tmp_path / "train_manifest.json").read_text(encoding="utf-8"))
    assert train_npz["agent_hist"].shape[0] == len(train_manifest)
    assert all(item["is_synthetic"] is True and item["source"] == "synthetic" for item in train_manifest)

    batch = collate_canonical_scenes(partitioned["train"][:4])
    batch.validate()
    assert batch.agent_hist.device.type == "cpu"
