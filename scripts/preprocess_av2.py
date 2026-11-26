"""CLI script to preprocess Argoverse 2 official splits separately into NPZ files.

Preserves official ``train``, ``val``, and ``test`` provenance without mixing
splits. Official ``test`` scenarios (0..49) are paired with released future
annotations from ``av2_mf_multi_test_annotations.parquet`` (or focal fallback).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mobi05.adapters.argoverse2_adapter import Argoverse2Adapter
from mobi05.adapters.studio_adapter import save_canonical_dataset_npz
from mobi05.adapters.vectorizer import VectorizerConfig
from mobi05.core.config import load_experiment_config


def _preprocess_split(
    split_name: str,
    split_dir: Path,
    out_dir: Path,
    vcfg: VectorizerConfig,
    max_scenarios: int | None,
    test_annotations_path: Path | None = None,
) -> list[dict]:
    adapter = Argoverse2Adapter(
        data_root=split_dir,
        max_scenarios=max_scenarios,
        vectorizer_config=vcfg,
        official_split=split_name,
        test_annotations_path=test_annotations_path,
    )
    print(f"[preprocess_av2] {split_name}: discovered {len(adapter)} scenarios in {split_dir}")
    scenes = adapter.load_canonical_scenes()
    if not scenes:
        raise RuntimeError(f"No valid CanonicalScene objects loaded from {split_dir}")

    npz_path = save_canonical_dataset_npz(scenes, out_dir, split_name)
    manifest_path = out_dir / f"{split_name}_manifest.json"
    existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for row, s in zip(existing_manifest, scenes):
        row["scenario_id"] = s.metadata.get("scenario_id", s.scene_id.replace("av2_", ""))
        row["official_split"] = split_name
        row["city"] = s.metadata.get("city", "unknown")
    manifest_path.write_text(json.dumps(existing_manifest, indent=2), encoding="utf-8")
    print(f"  Saved {split_name}: {len(scenes)} scenes -> {npz_path} (manifest: {manifest_path})")
    return existing_manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preprocess Argoverse 2 official splits separately into canonical NPZ files."
    )
    parser.add_argument("--dataset-config", default="configs/dataset/argoverse2.yaml")
    parser.add_argument("--raw-root", default=None, help="Raw AV2 root containing train/, val/, test/")
    parser.add_argument("--out-dir", default=None, help="Output directory for processed NPZ splits")
    parser.add_argument("--max-scenarios", type=int, default=None, help="Optional cap per split")
    args = parser.parse_args()

    cfg = load_experiment_config(dataset_config=args.dataset_config)
    raw_root = Path(args.raw_root if args.raw_root is not None else cfg["dataset"]["raw_dir"])
    out_dir = Path(args.out_dir if args.out_dir is not None else cfg["dataset"]["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    vcfg = VectorizerConfig.from_config(cfg)

    multi_ann = raw_root / "av2_mf_multi_test_annotations.parquet"
    focal_ann = raw_root / "av2_mf_focal_test_annotations.parquet"
    test_ann = multi_ann if multi_ann.exists() else (focal_ann if focal_ann.exists() else None)

    splits_summary: dict[str, list[str]] = {}
    provenance: dict[str, str] = {}

    for sp in ("train", "val", "test"):
        sp_dir = raw_root / sp
        if not sp_dir.exists():
            raise FileNotFoundError(f"Expected official split directory missing: {sp_dir}")
        ann = test_ann if sp == "test" else None
        rows = _preprocess_split(sp, sp_dir, out_dir, vcfg, args.max_scenarios, test_annotations_path=ann)
        splits_summary[sp] = [r["scene_id"] for r in rows]
        for r in rows:
            provenance[r["scene_id"]] = sp

    # Assert zero leakage across official splits
    tr_s, va_s, te_s = set(splits_summary["train"]), set(splits_summary["val"]), set(splits_summary["test"])
    assert tr_s.isdisjoint(va_s) and tr_s.isdisjoint(te_s) and va_s.isdisjoint(te_s), "Split overlap detected!"

    splits_json = {
        "source": "argoverse2",
        "is_synthetic": False,
        "protocol": "official_train_val_test_separated",
        "test_annotations_used": str(test_ann) if test_ann else None,
        "counts": {sp: len(ids) for sp, ids in splits_summary.items()},
        "splits": splits_summary,
        "official_split_by_scene_id": provenance,
    }
    (out_dir / "splits.json").write_text(json.dumps(splits_json, indent=2), encoding="utf-8")
    print(f"[preprocess_av2] Completed all 3 official splits -> {out_dir / 'splits.json'}")


if __name__ == "__main__":
    main()
