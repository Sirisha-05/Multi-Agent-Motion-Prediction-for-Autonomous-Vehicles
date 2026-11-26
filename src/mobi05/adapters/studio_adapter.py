"""StudioAdapter bridging the Road Studio / Scenario Laboratory to CanonicalScene."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from mobi05.adapters.base import BaseSceneAdapter
from mobi05.adapters.vectorizer import TrajectoryVectorizer, VectorizerConfig
from mobi05.core.registry import ADAPTER_REGISTRY
from mobi05.core.schemas import CanonicalScene, RawScene
from mobi05.studio.scenarios import ALL_SCENARIOS, generate_scenario
from mobi05.studio.scenario_tagger import tag_scene


@ADAPTER_REGISTRY.register("synthetic")
@ADAPTER_REGISTRY.register("studio")
class StudioAdapter(BaseSceneAdapter):
    """Adapter generating clearly labeled SYNTHETIC scenes via Scenario Laboratory."""

    source = "synthetic"
    is_synthetic = True

    def __init__(
        self,
        vectorizer_config: VectorizerConfig | None = None,
        dt: float = 0.1,
        obs_noise_std_m: float = 0.04,
    ) -> None:
        self.vectorizer = TrajectoryVectorizer(vectorizer_config)
        self.dt = dt
        self.obs_noise_std_m = obs_noise_std_m

    def load_raw_scenes(
        self,
        num_scenes: int = 26,
        scenarios: tuple[str, ...] | list[str] = ALL_SCENARIOS,
        base_seed: int = 42,
        **kwargs: Any,
    ) -> list[RawScene]:
        """Deterministically generate a balanced set of SYNTHETIC RawScene instances."""
        if num_scenes <= 0:
            return []
        scenario_list = list(scenarios)
        scenes: list[RawScene] = []
        for idx in range(num_scenes):
            scenario_name = scenario_list[idx % len(scenario_list)]
            scene_seed = base_seed + idx * 17
            raw = generate_scenario(
                name=scenario_name,
                seed=scene_seed,
                dt=self.dt,
                t_obs=self.vectorizer.cfg.t_obs,
                t_pred=self.vectorizer.cfg.t_pred,
                obs_noise_std_m=self.obs_noise_std_m,
            )
            raw.scene_id = f"syn_{idx:05d}_{scenario_name}_s{scene_seed}"
            raw.scenario_tags = tag_scene(raw)
            raw.metadata["label"] = "SYNTHETIC"
            raw.metadata["primary_scenario"] = scenario_name
            scenes.append(raw)
        return scenes

    def load_canonical_scenes(self, **kwargs: Any) -> list[CanonicalScene]:
        """Generate SYNTHETIC scenes and vectorize them on CPU."""
        raw_scenes = self.load_raw_scenes(**kwargs)
        return [self.vectorizer.vectorize(raw) for raw in raw_scenes]


def save_canonical_dataset_npz(
    scenes: list[CanonicalScene],
    out_dir: str | Path,
    split_name: str,
) -> Path:
    """Persist vectorized CanonicalScenes into a compact compressed NPZ + JSON manifest."""
    if not scenes:
        raise ValueError(f"Cannot save empty split {split_name!r} to NPZ.")
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    npz_path = target_dir / f"{split_name}.npz"
    manifest_path = target_dir / f"{split_name}_manifest.json"

    np.savez_compressed(
        npz_path,
        origin_xy=np.stack([s.origin_xy for s in scenes], axis=0),
        origin_yaw=np.array([s.origin_yaw for s in scenes], dtype=np.float32),
        agent_hist=np.stack([s.agent_hist for s in scenes], axis=0),
        agent_type=np.stack([s.agent_type for s in scenes], axis=0),
        agent_hist_mask=np.stack([s.agent_hist_mask for s in scenes], axis=0),
        agent_future=np.stack([s.agent_future for s in scenes], axis=0),
        agent_future_mask=np.stack([s.agent_future_mask for s in scenes], axis=0),
        focal_index=np.array([s.focal_index for s in scenes], dtype=np.int64),
        lane_polylines=np.stack([s.lane_polylines for s in scenes], axis=0),
        lane_mask=np.stack([s.lane_mask for s in scenes], axis=0),
        lane_center=np.stack([s.lane_center for s in scenes], axis=0),
        lane_heading=np.stack([s.lane_heading for s in scenes], axis=0),
    )
    manifest = [
        {
            "scene_id": s.scene_id,
            "source": s.source,
            "is_synthetic": s.is_synthetic,
            "agent_ids": s.agent_ids,
            "lane_ids": s.lane_ids,
            "scenario_tags": s.scenario_tags,
            "primary_scenario": s.metadata.get("primary_scenario", s.scenario_tags[0] if s.scenario_tags else "unknown"),
        }
        for s in scenes
    ]
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return npz_path
