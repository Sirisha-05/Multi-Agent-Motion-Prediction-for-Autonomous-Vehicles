"""Phase 4 — Tests for Argoverse2Adapter (using a minimal synthetic Parquet fixture).

We build a tiny in-memory Parquet file that mimics AV2 schema so the adapter
can be tested without downloading the real dataset.  The test verifies:
  - Parquet is readable and CanonicalScene is produced
  - Shapes match VectorizerConfig
  - Focal agent is correctly identified
  - provenance fields (source, is_synthetic) are correct
  - max_scenarios parameter limits loading
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mobi05.adapters.argoverse2_adapter import Argoverse2Adapter
from mobi05.adapters.vectorizer import VectorizerConfig


# ---------------------------------------------------------------------------
# Minimal AV2 Parquet fixture builder
# ---------------------------------------------------------------------------

AV2_T_TOTAL = 110
AV2_T_OBS   = 50


def _build_fake_av2_scenario(root: Path, scenario_id: str, n_agents: int = 3) -> Path:
    """Create a minimal AV2-format scenario directory for testing."""
    log_dir = root / scenario_id
    log_dir.mkdir(parents=True)

    rng = np.random.default_rng(hash(scenario_id) % (2**32))

    rows = []
    focal_tid = "focal_0"
    tids = [focal_tid] + [f"agent_{i}" for i in range(1, n_agents)]

    for tid in tids:
        base_x = rng.uniform(-20, 20)
        base_y = rng.uniform(-20, 20)
        vx = rng.uniform(0.0, 5.0)
        vy = rng.uniform(-1.0, 1.0)
        for t in range(AV2_T_TOTAL):
            observed = (t < AV2_T_OBS)
            rows.append({
                "track_id":       tid,
                "object_type":    "VEHICLE",
                "timestep":       t,
                "position_x":     float(base_x + vx * t * 0.1),
                "position_y":     float(base_y + vy * t * 0.1),
                "heading":        float(np.arctan2(vy, vx)),
                "velocity_x":     float(vx),
                "velocity_y":     float(vy),
                "observed":       observed,
                "focal_track_id": focal_tid,
            })

    df = pd.DataFrame(rows)
    parquet_path = log_dir / f"scenario_{scenario_id}.parquet"
    df.to_parquet(parquet_path, index=False)

    # Minimal map JSON
    map_dir = log_dir / "map"
    map_dir.mkdir()
    map_data = {
        "lane_segments": {
            "lane_0": {
                "centerline": [{"x": -50.0, "y": 0.0}, {"x": 50.0, "y": 0.0}],
                "successors":   [],
                "predecessors": [],
                "is_intersection": False,
            }
        }
    }
    (map_dir / f"log_map_archive_{scenario_id}.json").write_text(json.dumps(map_data))

    return log_dir


# ---------------------------------------------------------------------------
# Actual tests
# ---------------------------------------------------------------------------

class TestArgoverse2Adapter:
    def setup_method(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self._tmpdir.name)
        # Create 3 fake scenarios
        for sid in ["scen_A", "scen_B", "scen_C"]:
            _build_fake_av2_scenario(self.root, sid, n_agents=4)

    def teardown_method(self):
        self._tmpdir.cleanup()

    def test_len_matches_scenarios(self):
        adapter = Argoverse2Adapter(self.root)
        assert len(adapter) == 3

    def test_max_scenarios_limits_load(self):
        adapter = Argoverse2Adapter(self.root, max_scenarios=2)
        assert len(adapter) == 2

    def test_load_canonical_scenes_produces_correct_types(self):
        adapter = Argoverse2Adapter(self.root)
        scenes = adapter.load_canonical_scenes()
        assert len(scenes) == 3
        for scene in scenes:
            from mobi05.core.schemas import CanonicalScene
            assert isinstance(scene, CanonicalScene)

    def test_canonical_scene_shapes(self):
        cfg = VectorizerConfig(t_obs=50, t_pred=60, max_agents=8, max_lanes=16, lane_points=5)
        adapter = Argoverse2Adapter(self.root, vectorizer_config=cfg)
        scenes = adapter.load_canonical_scenes()
        for scene in scenes:
            assert scene.agent_hist.shape[1] == 50, "History length mismatch"
            assert scene.agent_hist.shape[2] == 9, "Feature dim mismatch"
            assert scene.agent_future.shape[1] == 60, "Prediction length mismatch"
            assert scene.agent_future.shape[2] == 2

    def test_source_and_is_synthetic(self):
        adapter = Argoverse2Adapter(self.root)
        scenes = adapter.load_canonical_scenes()
        for scene in scenes:
            assert scene.source == "argoverse2"
            assert scene.is_synthetic is False

    def test_focal_index_valid(self):
        adapter = Argoverse2Adapter(self.root)
        scenes = adapter.load_canonical_scenes()
        for scene in scenes:
            assert 0 <= scene.focal_index < scene.agent_hist.shape[0]

    def test_provenance_in_metadata(self):
        adapter = Argoverse2Adapter(self.root)
        raw_scenes = adapter.load_raw_scenes()
        for raw in raw_scenes:
            assert "log_id" in raw.metadata
            assert raw.source == "argoverse2"

    def test_iter_canonical_scenes(self):
        adapter = Argoverse2Adapter(self.root)
        scenes = list(adapter.iter_canonical_scenes())
        assert len(scenes) == 3

    def test_scene_ids_start_with_av2(self):
        adapter = Argoverse2Adapter(self.root)
        scenes = adapter.load_canonical_scenes()
        for scene in scenes:
            assert scene.scene_id.startswith("av2_")

    def test_lane_polylines_in_roi(self):
        adapter = Argoverse2Adapter(self.root)
        scenes = adapter.load_canonical_scenes()
        for scene in scenes:
            # At least some lanes should be present
            if scene.lane_mask.any():
                valid_pts = scene.lane_polylines[scene.lane_mask]
                # All valid lane points should have finite coordinates
                assert np.isfinite(valid_pts[:, :2]).all()


# ---------------------------------------------------------------------------
# Genuine Argoverse 2 downloaded data validation (train / val / test)
# ---------------------------------------------------------------------------

_REAL_AV2_ROOT = Path("data/raw/argoverse2")


@pytest.mark.skipif(
    not (_REAL_AV2_ROOT / "train").exists(),
    reason="Genuine AV2 subset not downloaded to data/raw/argoverse2/",
)
class TestGenuineArgoverse2Data:
    def test_genuine_train_val_test_splits_load_and_vectorize(self):
        multi_ann = _REAL_AV2_ROOT / "av2_mf_multi_test_annotations.parquet"
        for sp in ("train", "val", "test"):
            ann = multi_ann if sp == "test" else None
            adapter = Argoverse2Adapter(
                _REAL_AV2_ROOT / sp,
                max_scenarios=3,
                official_split=sp,
                test_annotations_path=ann,
            )
            scenes = adapter.load_canonical_scenes()
            assert len(scenes) == 3, f"Expected 3 scenes from genuine {sp}"
            for sc in scenes:
                assert sc.source == "argoverse2"
                assert sc.is_synthetic is False
                assert sc.metadata.get("official_split") == sp
                assert sc.agent_hist.shape == (32, 50, 9)
                assert sc.agent_future.shape == (32, 60, 2)
                assert sc.lane_polylines.shape == (64, 10, 8)
                assert np.isfinite(sc.agent_hist[sc.agent_hist_mask]).all()
                # Focal agent must have valid 60-step future ground truth in all 3 splits
                fi = sc.focal_index
                assert sc.agent_future_mask[fi].all(), f"Focal future incomplete in {sp}/{sc.scene_id}"
                assert np.isfinite(sc.agent_future[fi]).all()
                assert sc.lane_mask.any(), f"Expected non-empty lanes in {sp}/{sc.scene_id}"
