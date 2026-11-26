"""Stage 3 Phase 3 tests: SceneDataset, variable-agent batching, NPZ load, and determinism."""

from __future__ import annotations

from pathlib import Path

import torch

from mobi05.adapters import StudioAdapter, save_canonical_dataset_npz
from mobi05.training.dataset import SceneDataset, make_scene_dataloader


def test_scene_dataset_variable_agent_batching_and_reproducibility(tmp_path: Path) -> None:
    adapter = StudioAdapter()
    # Mix scenarios with different agent counts (e.g., dense_intersection=10 vs pedestrian_emergence=3)
    scenes = adapter.load_canonical_scenes(
        num_scenes=6,
        scenarios=["pedestrian_emergence", "dense_intersection"],
        base_seed=42,
    )
    npz_path = save_canonical_dataset_npz(scenes, tmp_path, "mix")

    ds_mem = SceneDataset.from_canonical_scenes(scenes, trim_inactive_agents=True)
    ds_disk = SceneDataset.from_npz(npz_path, trim_inactive_agents=True)
    assert len(ds_mem) == len(ds_disk) == 6

    # Verify individual items have variable agent counts (3 vs 10)
    assert ds_disk[0]["agent_hist"].shape[0] == 3
    assert ds_disk[1]["agent_hist"].shape[0] == 10

    loader_a = make_scene_dataloader(ds_disk, batch_size=2, shuffle=True, seed=99)
    loader_b = make_scene_dataloader(ds_disk, batch_size=2, shuffle=True, seed=99)

    batches_a = list(loader_a)
    batches_b = list(loader_b)
    assert len(batches_a) == 3
    for ba, bb in zip(batches_a, batches_b):
        ba.validate()
        assert ba.scene_ids == bb.scene_ids
        assert torch.equal(ba.agent_hist, bb.agent_hist)
        assert torch.equal(ba.agent_future, bb.agent_future)
        # Dynamic variable-agent batch padding should never inflate to 32 when max in batch <= 10
        assert ba.agent_hist.shape[1] <= 10
        assert (ba.focal_index == 0).all()
