"""CPU CLI utility to generate and split the clearly labeled SYNTHETIC Studio dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

from mobi05.adapters import (
    SplitConfig,
    StudioAdapter,
    VectorizerConfig,
    save_canonical_dataset_npz,
    split_canonical_scenes,
)
from mobi05.core.config import load_experiment_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate SYNTHETIC Road Studio dataset and splits.")
    parser.add_argument("--dataset-config", default="configs/dataset/synthetic.yaml")
    parser.add_argument("--num-scenes", type=int, default=None, help="Override number of scenes to generate.")
    parser.add_argument("--out-dir", default=None, help="Override processed output directory.")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    args = parser.parse_args()

    cfg = load_experiment_config(dataset_config=args.dataset_config)
    ds_cfg = cfg["dataset"]
    num_scenes = int(args.num_scenes if args.num_scenes is not None else ds_cfg["num_scenes"])
    out_dir = Path(args.out_dir if args.out_dir is not None else ds_cfg["processed_dir"])
    seed = int(args.seed if args.seed is not None else cfg["reproducibility"]["default_seed"])

    vec_cfg = VectorizerConfig.from_config(cfg)
    adapter = StudioAdapter(
        vectorizer_config=vec_cfg,
        dt=float(cfg["horizon"]["dt"]),
        obs_noise_std_m=float(ds_cfg.get("sensor_noise_std_m", 0.04)),
    )
    scenes = adapter.load_canonical_scenes(
        num_scenes=num_scenes,
        scenarios=ds_cfg["scenarios"],
        base_seed=seed,
    )

    ratios = ds_cfg["split_ratios"]
    split_cfg = SplitConfig(
        train_ratio=float(ratios["train"]),
        val_ratio=float(ratios["val"]),
        test_ratio=float(ratios["test"]),
        seed=seed,
    )
    partitioned, splits = split_canonical_scenes(scenes, config=split_cfg, config_snapshot=cfg)

    for split_name, split_scenes in partitioned.items():
        if split_scenes:
            save_canonical_dataset_npz(split_scenes, out_dir, split_name)
    splits.save(out_dir / "splits.json")
    print(f"Generated {len(scenes)} SYNTHETIC scenes in {out_dir} -> counts={splits.counts}")


if __name__ == "__main__":
    main()
