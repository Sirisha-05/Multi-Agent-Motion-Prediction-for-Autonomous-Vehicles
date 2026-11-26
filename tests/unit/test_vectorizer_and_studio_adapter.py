"""Stage 3 Phase 2 tests: Trajectory Vectorizer, reversibility, missing masks, and StudioAdapter."""

from __future__ import annotations

import numpy as np
import pytest

from mobi05.adapters import (
    StudioAdapter,
    TrajectoryVectorizer,
    VectorizerConfig,
    collate_canonical_scenes,
    save_canonical_dataset_npz,
)
from mobi05.core.registry import ADAPTER_REGISTRY
from mobi05.studio.scenarios import generate_scenario


def test_vectorizer_shapes_masks_ids_and_reversibility() -> None:
    raw = generate_scenario("pedestrian_emergence", seed=42, obs_noise_std_m=0.0)
    vec = TrajectoryVectorizer(VectorizerConfig())
    canon = vec.vectorize(raw)

    assert canon.source == "synthetic"
    assert canon.is_synthetic is True
    assert canon.focal_index == 0
    assert canon.agent_hist.shape == (32, 50, 9)
    assert canon.agent_type.shape == (32,)
    assert canon.agent_hist_mask.shape == (32, 50)
    assert canon.agent_future.shape == (32, 60, 2)
    assert canon.agent_future_mask.shape == (32, 60)
    assert canon.lane_polylines.shape == (64, 10, 8)
    assert canon.lane_mask.shape == (64, 10)
    assert canon.lane_center.shape == (64, 2)
    assert canon.lane_heading.shape == (64,)

    # Focal agent at slot 0, anchored at (0, 0) at t_obs - 1
    assert canon.agent_ids[0] == raw.focal_agent_id
    assert np.allclose(canon.agent_hist[0, -1, :2], [0.0, 0.0], atol=1e-5)
    assert np.isclose(canon.agent_hist[0, -1, 4], 1.0, atol=1e-5)  # cos(0)
    assert np.isclose(canon.agent_hist[0, -1, 5], 0.0, atol=1e-5)  # sin(0)

    # Missing observations in emergent_ped before step 25 must be masked & zeroed
    ped_slot = canon.agent_ids.index("emergent_ped")
    assert not canon.agent_hist_mask[ped_slot, :25].any()
    assert canon.agent_hist_mask[ped_slot, 25:].all()
    assert np.allclose(canon.agent_hist[ped_slot, :25, :], 0.0)

    # Reversibility: focal future transforms cleanly back to original world trajectory
    focal_raw = next(a for a in raw.agents if a.agent_id == raw.focal_agent_id)
    recovered_world = vec.inverse_transform_points(canon, canon.agent_future[0])
    assert np.allclose(recovered_world, focal_raw.positions[50:], atol=1e-4)

    # Unused padded slots must be strictly masked False
    active_count = len([aid for aid in canon.agent_ids if aid])
    assert active_count == len(raw.agents)
    assert not canon.agent_hist_mask[active_count:].any()
    assert canon.agent_type[active_count:].sum() == 0


def test_studio_adapter_and_batch_collation(tmp_path) -> None:
    adapter: StudioAdapter = ADAPTER_REGISTRY.build("synthetic")
    scenes = adapter.load_canonical_scenes(num_scenes=13, base_seed=100)
    assert len(scenes) == 13
    assert all(s.is_synthetic and s.source == "synthetic" for s in scenes)

    batch = collate_canonical_scenes(scenes[:4])
    batch.validate()
    assert batch.agent_hist.shape == (4, 32, 50, 9)
    assert len(batch.agent_ids) == 4
    assert batch.agent_ids[0][0] == "ego"

    out_npz = save_canonical_dataset_npz(scenes[:4], tmp_path, "mini_train")
    assert out_npz.exists()
    loaded = np.load(out_npz)
    assert loaded["agent_hist"].shape == (4, 32, 50, 9)
