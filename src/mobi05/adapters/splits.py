"""Deterministic, group-aware, stratified train/val/test dataset splitting."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from mobi05.core.schemas import CanonicalScene


@dataclass(frozen=True)
class SplitConfig:
    """Configuration for deterministic train/val/test dataset splitting."""

    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    seed: int = 42

    def validate(self) -> None:
        ratios = (self.train_ratio, self.val_ratio, self.test_ratio)
        if any(r < 0.0 for r in ratios):
            raise ValueError(f"Split ratios must be non-negative, got {ratios}")
        total = sum(ratios)
        if not np.isclose(total, 1.0, atol=1e-5):
            raise ValueError(f"Split ratios must sum to 1.0, got {total}")


@dataclass
class DatasetSplits:
    """Disjoint split assignments plus saved metadata and stratification summary."""

    train_ids: list[str]
    val_ids: list[str]
    test_ids: list[str]
    seed: int
    ratios: dict[str, float]
    group_by: str | None = None
    stratify_by: str | None = None
    counts: dict[str, int] = field(default_factory=dict)
    label_distribution: dict[str, dict[str, int]] = field(default_factory=dict)
    config_snapshot: dict[str, Any] = field(default_factory=dict)

    def verify_disjoint(self, groups_by_id: dict[str, str] | None = None) -> None:
        """Raise ValueError if any scene ID or group ID appears in multiple splits."""
        sets = {
            "train": set(self.train_ids),
            "val": set(self.val_ids),
            "test": set(self.test_ids),
        }
        if len(sets["train"]) != len(self.train_ids) or len(sets["val"]) != len(self.val_ids) or len(sets["test"]) != len(self.test_ids):
            raise ValueError("Duplicate scene_id detected within a split.")
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            overlap = sets[a] & sets[b]
            if overlap:
                raise ValueError(f"Scene leakage between {a} and {b}: {sorted(overlap)[:5]}")

        if groups_by_id is not None:
            g_sets = {split: {groups_by_id[sid] for sid in sids} for split, sids in sets.items()}
            for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
                g_overlap = g_sets[a] & g_sets[b]
                if g_overlap:
                    raise ValueError(f"Group leakage between {a} and {b}: {sorted(g_overlap)[:5]}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> DatasetSplits:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**data)


def _allocate_counts(
    n: int,
    ratios: tuple[float, float, float],
    deficits: np.ndarray | None = None,
) -> tuple[int, int, int]:
    """Allocate integer counts summing to n via largest-remainder + global deficit tie-breaking."""
    if n == 0:
        return 0, 0, 0
    raw = np.array(ratios, dtype=np.float64) * n
    floors = np.floor(raw).astype(int)
    remainder = int(n - floors.sum())
    if remainder > 0:
        fracs = raw - floors
        if deficits is not None:
            # Prefer splits behind their cumulative global target when strata are small
            scores = fracs + 0.25 * deficits
        else:
            scores = fracs
        order = np.argsort(-scores, kind="stable")
        for idx in order[:remainder]:
            floors[idx] += 1
    return int(floors[0]), int(floors[1]), int(floors[2])


def create_deterministic_splits(
    scene_ids: list[str],
    groups: list[str] | None = None,
    stratify_labels: list[str] | None = None,
    config: SplitConfig | None = None,
    group_by_name: str | None = None,
    stratify_by_name: str | None = None,
    config_snapshot: dict[str, Any] | None = None,
) -> DatasetSplits:
    """Create reproducible, disjoint, optionally group-preserving & stratified splits."""
    cfg = config or SplitConfig()
    cfg.validate()

    if len(set(scene_ids)) != len(scene_ids):
        raise ValueError("scene_ids must be unique.")
    if groups is not None and len(groups) != len(scene_ids):
        raise ValueError("groups length must match scene_ids length.")
    if stratify_labels is not None and len(stratify_labels) != len(scene_ids):
        raise ValueError("stratify_labels length must match scene_ids length.")

    eff_groups = groups if groups is not None else list(scene_ids)
    eff_labels = stratify_labels if stratify_labels is not None else ["all"] * len(scene_ids)

    group_to_scenes: dict[str, list[str]] = defaultdict(list)
    group_to_label_counts: dict[str, Counter[str]] = defaultdict(Counter)
    label_by_scene = dict(zip(scene_ids, eff_labels))
    group_by_scene = dict(zip(scene_ids, eff_groups))

    for sid, gid, lbl in zip(scene_ids, eff_groups, eff_labels):
        group_to_scenes[gid].append(sid)
        group_to_label_counts[gid][lbl] += 1

    # Bucket groups by their dominant label (sorted for full determinism)
    stratum_groups: dict[str, list[str]] = defaultdict(list)
    for gid in sorted(group_to_scenes.keys()):
        dominant_label = sorted(group_to_label_counts[gid].items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        stratum_groups[dominant_label].append(gid)

    rng = np.random.default_rng(cfg.seed)
    ratios = (cfg.train_ratio, cfg.val_ratio, cfg.test_ratio)

    train_ids: list[str] = []
    val_ids: list[str] = []
    test_ids: list[str] = []
    allocated_groups = np.zeros(3, dtype=np.float64)
    seen_groups = 0.0

    for stratum in sorted(stratum_groups.keys()):
        gids = list(stratum_groups[stratum])
        perm = rng.permutation(len(gids))
        shuffled = [gids[i] for i in perm]
        seen_groups += len(shuffled)
        expected_so_far = seen_groups * np.array(ratios, dtype=np.float64)
        deficits = expected_so_far - allocated_groups
        n_tr, n_va, n_te = _allocate_counts(len(shuffled), ratios, deficits=deficits)
        allocated_groups += np.array([n_tr, n_va, n_te], dtype=np.float64)

        for gid in shuffled[:n_tr]:
            train_ids.extend(group_to_scenes[gid])
        for gid in shuffled[n_tr : n_tr + n_va]:
            val_ids.extend(group_to_scenes[gid])
        for gid in shuffled[n_tr + n_va : n_tr + n_va + n_te]:
            test_ids.extend(group_to_scenes[gid])

    def _dist(ids: list[str]) -> dict[str, int]:
        c = Counter(label_by_scene[sid] for sid in ids)
        return dict(sorted(c.items()))

    splits = DatasetSplits(
        train_ids=train_ids,
        val_ids=val_ids,
        test_ids=test_ids,
        seed=cfg.seed,
        ratios={"train": cfg.train_ratio, "val": cfg.val_ratio, "test": cfg.test_ratio},
        group_by=group_by_name,
        stratify_by=stratify_by_name,
        counts={"train": len(train_ids), "val": len(val_ids), "test": len(test_ids)},
        label_distribution={
            "train": _dist(train_ids),
            "val": _dist(val_ids),
            "test": _dist(test_ids),
        },
        config_snapshot=config_snapshot or {},
    )
    splits.verify_disjoint(groups_by_id=group_by_scene)
    return splits


def split_canonical_scenes(
    scenes: list[CanonicalScene],
    config: SplitConfig | None = None,
    group_key: str | None = None,
    config_snapshot: dict[str, Any] | None = None,
) -> tuple[dict[str, list[CanonicalScene]], DatasetSplits]:
    """Partition CanonicalScene objects into disjoint train/val/test dictionaries."""
    scene_ids = [s.scene_id for s in scenes]
    groups = [str(s.metadata.get(group_key, s.scene_id)) for s in scenes] if group_key else None
    labels = [
        str(s.metadata.get("primary_scenario", s.scenario_tags[0] if s.scenario_tags else "unknown"))
        for s in scenes
    ]
    splits = create_deterministic_splits(
        scene_ids=scene_ids,
        groups=groups,
        stratify_labels=labels,
        config=config,
        group_by_name=group_key,
        stratify_by_name="primary_scenario",
        config_snapshot=config_snapshot,
    )
    by_id = {s.scene_id: s for s in scenes}
    partitioned = {
        "train": [by_id[sid] for sid in splits.train_ids],
        "val": [by_id[sid] for sid in splits.val_ids],
        "test": [by_id[sid] for sid in splits.test_ids],
    }
    return partitioned, splits
