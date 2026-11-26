"""PyTorch SceneDataset and variable-agent collate utilities for CanonicalScene data."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from mobi05.core.schemas import AgentType, CanonicalScene, SceneBatch


class SceneDataset(Dataset[dict[str, Any]]):
    """Dataset over CanonicalScene tensors supporting in-memory or NPZ-backed storage."""

    def __init__(
        self,
        agent_hist: np.ndarray,
        agent_type: np.ndarray,
        agent_hist_mask: np.ndarray,
        agent_future: np.ndarray,
        agent_future_mask: np.ndarray,
        focal_index: np.ndarray,
        lane_polylines: np.ndarray,
        lane_mask: np.ndarray,
        lane_center: np.ndarray,
        lane_heading: np.ndarray,
        scene_ids: list[str],
        sources: list[str],
        agent_ids: list[list[str]],
        scenario_tags: list[list[str]],
        trim_inactive_agents: bool = True,
    ) -> None:
        n = len(scene_ids)
        if agent_hist.shape[0] != n:
            raise ValueError(f"Mismatched sample count: {agent_hist.shape[0]} vs {n}")
        self.agent_hist = agent_hist
        self.agent_type = agent_type
        self.agent_hist_mask = agent_hist_mask
        self.agent_future = agent_future
        self.agent_future_mask = agent_future_mask
        self.focal_index = focal_index
        self.lane_polylines = lane_polylines
        self.lane_mask = lane_mask
        self.lane_center = lane_center
        self.lane_heading = lane_heading
        self.scene_ids = scene_ids
        self.sources = sources
        self.agent_ids = agent_ids
        self.scenario_tags = scenario_tags
        self.trim_inactive_agents = trim_inactive_agents

    @classmethod
    def from_canonical_scenes(
        cls,
        scenes: list[CanonicalScene],
        trim_inactive_agents: bool = True,
    ) -> SceneDataset:
        if not scenes:
            raise ValueError("Cannot construct SceneDataset from empty scene list.")
        return cls(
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
            scene_ids=[s.scene_id for s in scenes],
            sources=[s.source for s in scenes],
            agent_ids=[list(s.agent_ids) for s in scenes],
            scenario_tags=[list(s.scenario_tags) for s in scenes],
            trim_inactive_agents=trim_inactive_agents,
        )

    @classmethod
    def from_npz(
        cls,
        npz_path: str | Path,
        manifest_path: str | Path | None = None,
        allowed_scene_ids: set[str] | None = None,
        trim_inactive_agents: bool = True,
    ) -> SceneDataset:
        """Load dataset arrays from NPZ + JSON manifest with optional split filtering."""
        npz_file = Path(npz_path)
        if manifest_path is None:
            stem = npz_file.stem
            manifest_path = npz_file.parent / f"{stem}_manifest.json"
        m_file = Path(manifest_path)

        with np.load(npz_file) as data:
            n_total = int(data["agent_hist"].shape[0])
            if m_file.exists():
                manifest = json.loads(m_file.read_text(encoding="utf-8"))
            else:
                manifest = [
                    {
                        "scene_id": f"{npz_file.stem}_{i:05d}",
                        "source": "synthetic",
                        "agent_ids": [],
                        "scenario_tags": [],
                    }
                    for i in range(n_total)
                ]

            if allowed_scene_ids is not None:
                keep_idx = [i for i, item in enumerate(manifest) if item["scene_id"] in allowed_scene_ids]
            else:
                keep_idx = list(range(n_total))
            if not keep_idx:
                raise ValueError(f"No matching scenes left in {npz_file} after split filtering.")

            idx_arr = np.asarray(keep_idx, dtype=np.int64)
            filtered_manifest = [manifest[i] for i in keep_idx]
            return cls(
                agent_hist=data["agent_hist"][idx_arr],
                agent_type=data["agent_type"][idx_arr],
                agent_hist_mask=data["agent_hist_mask"][idx_arr],
                agent_future=data["agent_future"][idx_arr],
                agent_future_mask=data["agent_future_mask"][idx_arr],
                focal_index=data["focal_index"][idx_arr],
                lane_polylines=data["lane_polylines"][idx_arr],
                lane_mask=data["lane_mask"][idx_arr],
                lane_center=data["lane_center"][idx_arr],
                lane_heading=data["lane_heading"][idx_arr],
                scene_ids=[m["scene_id"] for m in filtered_manifest],
                sources=[m.get("source", "synthetic") for m in filtered_manifest],
                agent_ids=[list(m.get("agent_ids", [])) for m in filtered_manifest],
                scenario_tags=[list(m.get("scenario_tags", [])) for m in filtered_manifest],
                trim_inactive_agents=trim_inactive_agents,
            )

    def __len__(self) -> int:
        return len(self.scene_ids)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        h = self.agent_hist[idx]
        t = self.agent_type[idx]
        hm = self.agent_hist_mask[idx]
        f = self.agent_future[idx]
        fm = self.agent_future_mask[idx]
        f_idx = int(self.focal_index[idx])
        a_ids = list(self.agent_ids[idx]) if idx < len(self.agent_ids) else []

        if self.trim_inactive_agents:
            active = hm.any(axis=-1) | fm.any(axis=-1)
            active[f_idx] = True
            active_indices = np.flatnonzero(active)
            # Reindex focal_index inside compact active list
            new_f_idx = int(np.flatnonzero(active_indices == f_idx)[0])
            h = h[active_indices]
            t = t[active_indices]
            hm = hm[active_indices]
            f = f[active_indices]
            fm = fm[active_indices]
            f_idx = new_f_idx
            if a_ids:
                a_ids = [a_ids[i] if i < len(a_ids) else "" for i in active_indices]

        return {
            "agent_hist": torch.from_numpy(np.ascontiguousarray(h)).float(),
            "agent_type": torch.from_numpy(np.ascontiguousarray(t)).long(),
            "agent_hist_mask": torch.from_numpy(np.ascontiguousarray(hm)).bool(),
            "agent_future": torch.from_numpy(np.ascontiguousarray(f)).float(),
            "agent_future_mask": torch.from_numpy(np.ascontiguousarray(fm)).bool(),
            "focal_index": f_idx,
            "lane_polylines": torch.from_numpy(np.ascontiguousarray(self.lane_polylines[idx])).float(),
            "lane_mask": torch.from_numpy(np.ascontiguousarray(self.lane_mask[idx])).bool(),
            "lane_center": torch.from_numpy(np.ascontiguousarray(self.lane_center[idx])).float(),
            "lane_heading": torch.from_numpy(np.ascontiguousarray(self.lane_heading[idx])).float(),
            "scene_id": self.scene_ids[idx],
            "source": self.sources[idx],
            "agent_ids": a_ids,
            "scenario_tags": list(self.scenario_tags[idx]),
        }


def collate_scene_batch(items: list[dict[str, Any]]) -> SceneBatch:
    """Pad variable-agent samples up to the batch's max active agent count."""
    if not items:
        raise ValueError("Cannot collate an empty batch.")
    b = len(items)
    max_a = max(item["agent_hist"].shape[0] for item in items)
    t_obs = items[0]["agent_hist"].shape[1]
    t_pred = items[0]["agent_future"].shape[1]

    agent_hist = torch.zeros((b, max_a, t_obs, 9), dtype=torch.float32)
    agent_type = torch.full((b, max_a), int(AgentType.PAD), dtype=torch.long)
    agent_hist_mask = torch.zeros((b, max_a, t_obs), dtype=torch.bool)
    agent_future = torch.zeros((b, max_a, t_pred, 2), dtype=torch.float32)
    agent_future_mask = torch.zeros((b, max_a, t_pred), dtype=torch.bool)
    focal_index = torch.zeros((b,), dtype=torch.long)
    agent_ids_batch: list[list[str]] = []

    for i, item in enumerate(items):
        a_i = item["agent_hist"].shape[0]
        agent_hist[i, :a_i] = item["agent_hist"]
        agent_type[i, :a_i] = item["agent_type"]
        agent_hist_mask[i, :a_i] = item["agent_hist_mask"]
        agent_future[i, :a_i] = item["agent_future"]
        agent_future_mask[i, :a_i] = item["agent_future_mask"]
        focal_index[i] = item["focal_index"]
        raw_ids = list(item["agent_ids"])
        padded_ids = (raw_ids + [""] * max_a)[:max_a]
        agent_ids_batch.append(padded_ids)

    batch = SceneBatch(
        agent_hist=agent_hist,
        agent_type=agent_type,
        agent_hist_mask=agent_hist_mask,
        agent_future=agent_future,
        agent_future_mask=agent_future_mask,
        focal_index=focal_index,
        lane_polylines=torch.stack([it["lane_polylines"] for it in items], dim=0),
        lane_mask=torch.stack([it["lane_mask"] for it in items], dim=0),
        lane_center=torch.stack([it["lane_center"] for it in items], dim=0),
        lane_heading=torch.stack([it["lane_heading"] for it in items], dim=0),
        scene_ids=[it["scene_id"] for it in items],
        sources=[it["source"] for it in items],
        agent_ids=agent_ids_batch,
        scenario_tags=[it["scenario_tags"] for it in items],
    )
    batch.validate()
    return batch


def _worker_init_fn(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_scene_dataloader(
    dataset: SceneDataset,
    batch_size: int = 16,
    shuffle: bool = False,
    seed: int = 42,
    num_workers: int = 0,
    pin_memory: bool = True,
) -> DataLoader[SceneBatch]:
    """Build a reproducible PyTorch DataLoader emitting validated SceneBatch objects."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory and torch.cuda.is_available(),
        collate_fn=collate_scene_batch,
        generator=generator if shuffle else None,
        worker_init_fn=_worker_init_fn if num_workers > 0 else None,
    )
