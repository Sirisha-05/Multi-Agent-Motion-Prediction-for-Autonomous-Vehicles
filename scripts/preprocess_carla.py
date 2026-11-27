"""Preprocess offline CARLA trace JSONs into canonical NPZ splits for evaluation.

Strictly enforces CARLA provenance:
  - Refuses Argoverse 2 or synthetic paths.
  - Validates CarlaTrace v1.0.0 schema, 10 Hz timestamps, actor masks, and 50/60 horizons.
  - Exports ``data/processed/carla/<split>.npz``, ``<split>_manifest.json`` (``source="carla"``),
    and ``splits.json``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mobi05.adapters.carla_adapter import CarlaAdapter
from mobi05.adapters.carla_trace import load_carla_trace
from mobi05.adapters.studio_adapter import save_canonical_dataset_npz
from mobi05.adapters.vectorizer import VectorizerConfig


def _assert_carla_paths(raw_dir: Path, out_dir: Path) -> None:
    for p in (raw_dir, out_dir):
        parts_lower = [part.lower() for part in p.parts]
        if any(part in ("argoverse2", "av2") or "argoverse" in part or "synthetic" in part for part in parts_lower):
            raise ValueError(f"Refusing to mix CARLA preprocessing with non-CARLA path: {p}")


def preprocess_carla_traces(
    raw_dir: str | Path = "data/raw/carla_traces",
    out_dir: str | Path = "data/processed/carla",
    split_name: str = "test",
    max_scenarios: int | None = None,
) -> Path:
    """Validate CARLA traces and save canonical NPZ + manifest with ``source='carla'``."""
    raw_path = Path(raw_dir)
    out_path = Path(out_dir)
    _assert_carla_paths(raw_path, out_path)

    trace_files = sorted(raw_path.glob("*.json"))
    if max_scenarios is not None:
        trace_files = trace_files[:max_scenarios]
    if not trace_files:
        raise FileNotFoundError(f"No CARLA trace JSON files found in: {raw_path}")

    for tf in trace_files:
        trace = load_carla_trace(tf)
        if trace.t_obs != 50 or trace.t_pred != 60:
            raise ValueError(f"Trace {tf} must have t_obs=50, t_pred=60; got {trace.t_obs}/{trace.t_pred}")

    adapter = CarlaAdapter(
        trace_dir=raw_path,
        max_scenarios=max_scenarios,
        vectorizer_config=VectorizerConfig(t_obs=50, t_pred=60),
    )
    scenes = adapter.load_canonical_scenes()
    if not scenes:
        raise RuntimeError(f"No valid CanonicalScene objects vectorized from {raw_path}")

    npz_path = save_canonical_dataset_npz(scenes, out_path, split_name)
    manifest_path = out_path / f"{split_name}_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for row, sc in zip(manifest, scenes):
        row["source"] = "carla"
        row["is_synthetic"] = False
        row["official_split"] = split_name
        row["town_name"] = sc.metadata.get("town_name", "unknown")
        row["scenario_type"] = sc.metadata.get("scenario_type", "unknown")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    splits_json = {
        "source": "carla",
        "is_synthetic": False,
        "protocol": "carla_offline_trace_evaluation",
        "counts": {split_name: len(scenes)},
        "splits": {split_name: [r["scene_id"] for r in manifest]},
    }
    (out_path / "splits.json").write_text(json.dumps(splits_json, indent=2), encoding="utf-8")
    return npz_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess CARLA raw traces into canonical NPZ.")
    parser.add_argument("--raw-dir", default="data/raw/carla_traces")
    parser.add_argument("--out-dir", default="data/processed/carla")
    parser.add_argument("--split", default="test")
    parser.add_argument("--max-scenarios", type=int, default=None)
    args = parser.parse_args()

    npz_path = preprocess_carla_traces(
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        split_name=args.split,
        max_scenarios=args.max_scenarios,
    )
    print(f"[preprocess_carla] Exported canonical CARLA split -> {npz_path}")


if __name__ == "__main__":
    main()
