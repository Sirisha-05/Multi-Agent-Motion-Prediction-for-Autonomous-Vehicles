"""Stage 4 Phase 2 tests: deterministic, group-disjoint, stratified data splits."""

from __future__ import annotations

import pytest

from mobi05.adapters import (
    DatasetSplits,
    SplitConfig,
    StudioAdapter,
    create_deterministic_splits,
    split_canonical_scenes,
)


def test_deterministic_splits_reproducibility_and_disjointness(tmp_path) -> None:
    scene_ids = [f"s_{i:03d}" for i in range(60)]
    labels = ["straight_driving" if i < 30 else "left_turn" for i in range(60)]
    groups = [f"log_{i // 3:02d}" for i in range(60)]  # 20 groups of 3 scenes each

    cfg = SplitConfig(train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42)
    sp1 = create_deterministic_splits(
        scene_ids, groups=groups, stratify_labels=labels, config=cfg, group_by_name="log_id", stratify_by_name="scenario"
    )
    sp2 = create_deterministic_splits(
        scene_ids, groups=groups, stratify_labels=labels, config=cfg, group_by_name="log_id", stratify_by_name="scenario"
    )

    assert sp1.train_ids == sp2.train_ids
    assert sp1.val_ids == sp2.val_ids
    assert sp1.test_ids == sp2.test_ids
    assert len(sp1.train_ids) + len(sp1.val_ids) + len(sp1.test_ids) == 60

    group_map = dict(zip(scene_ids, groups))
    sp1.verify_disjoint(groups_by_id=group_map)

    out_path = sp1.save(tmp_path / "splits.json")
    loaded = DatasetSplits.load(out_path)
    assert loaded.train_ids == sp1.train_ids
    assert loaded.counts == sp1.counts


def test_split_leakage_detection_and_canonical_split() -> None:
    bad = DatasetSplits(
        train_ids=["a", "b"],
        val_ids=["b", "c"],
        test_ids=["d"],
        seed=42,
        ratios={"train": 0.5, "val": 0.25, "test": 0.25},
    )
    with pytest.raises(ValueError, match="leakage"):
        bad.verify_disjoint()

    adapter = StudioAdapter()
    scenes = adapter.load_canonical_scenes(num_scenes=26, base_seed=42)
    partitioned, splits = split_canonical_scenes(scenes, SplitConfig(seed=42))
    assert len(partitioned["train"]) + len(partitioned["val"]) + len(partitioned["test"]) == 26
    assert set(splits.label_distribution["train"].keys())
