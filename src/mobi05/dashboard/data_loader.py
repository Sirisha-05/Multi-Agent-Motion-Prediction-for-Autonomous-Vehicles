"""Lazy, source-isolated data, artifact, and model loaders for the MOBI-05 dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
import torch

from mobi05.adapters.carla_adapter import is_carla_available
from mobi05.core.config import load_experiment_config
from mobi05.core.registry import MODEL_REGISTRY
from mobi05.models import (  # noqa: F401
    ConstantVelocityPredictor,
    InteractionTransformerPredictor,
    SocialLSTMPredictor,
)

ROOT_DIR = Path(".")
DATA_PROCESSED = ROOT_DIR / "data" / "processed"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
PHASE5_DIR = ARTIFACTS_DIR / "experiments" / "phase5_av2"


def load_json_safe(path: Path) -> Any | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_csv_safe(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    return pd.read_csv(path)


def load_multiseed_tables() -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    tables = PHASE5_DIR / "tables"
    return (
        load_csv_safe(tables / "multiseed_benchmark.csv"),
        load_csv_safe(tables / "multiseed_per_seed.csv"),
    )


def load_ablation_table() -> pd.DataFrame | None:
    return load_csv_safe(PHASE5_DIR / "tables" / "ablations_summary.csv")


def load_scenario_table() -> pd.DataFrame | None:
    return load_csv_safe(PHASE5_DIR / "tables" / "scenario_wise_eval.csv")


def load_safety_table() -> pd.DataFrame | None:
    return load_csv_safe(PHASE5_DIR / "tables" / "safety_proximity_summary.csv")


def load_eval_json(model_key: str, seed: int = 42) -> dict[str, Any] | None:
    if model_key == "constant_velocity":
        return load_json_safe(ARTIFACTS_DIR / "experiments" / "av2_s42_test_eval" / "constant_velocity_eval.json")
    return load_json_safe(PHASE5_DIR / "per_seed" / f"{model_key}_s{seed}_test.json")


def load_failure_cases(model_key: str) -> list[dict[str, Any]]:
    data = load_json_safe(ARTIFACTS_DIR / "experiments" / "av2_s42_test_eval" / "failures" / model_key / "failure_cases.json")
    if isinstance(data, dict):
        return list(data.get("cases", []))
    return []


def load_splits_manifest(source: str) -> dict[str, Any] | None:
    folder = "argoverse2" if source == "argoverse2" else ("synthetic_smoke" if source == "synthetic" else "carla")
    return load_json_safe(DATA_PROCESSED / folder / "splits.json")


@st.cache_data(max_entries=2, show_spinner=False)
def load_npz_split(source: str, split: str) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]] | tuple[None, list]:
    """Load a single processed NPZ split + manifest lazily (strictly source-separated)."""
    folder = "argoverse2" if source == "argoverse2" else ("synthetic_smoke" if source == "synthetic" else "carla")
    base = DATA_PROCESSED / folder
    npz_path = base / f"{split}.npz"
    manifest_path = base / f"{split}_manifest.json"
    if not npz_path.exists():
        return None, []
    with np.load(npz_path, allow_pickle=False) as npz:
        arrays = {k: npz[k] for k in npz.files}
    manifest = load_json_safe(manifest_path) or []
    return arrays, manifest


def discover_checkpoints() -> list[dict[str, Any]]:
    """Discover all saved training checkpoints and their summary/config metadata."""
    ckpt_root = ARTIFACTS_DIR / "checkpoints"
    if not ckpt_root.exists():
        return []
    items: list[dict[str, Any]] = []
    for d in sorted(ckpt_root.iterdir()):
        if not d.is_dir():
            continue
        summary = load_json_safe(d / "summary.json") or {}
        best_pt = d / "best.pt"
        items.append({
            "name": d.name,
            "path": str(d),
            "has_best": best_pt.exists(),
            "best_pt": str(best_pt) if best_pt.exists() else None,
            "history_path": str(d / "history.jsonl") if (d / "history.jsonl").exists() else None,
            "config_path": str(d / "resolved_config.json") if (d / "resolved_config.json").exists() else None,
            "dataset_source": summary.get("dataset_source", "unknown"),
            "is_synthetic": summary.get("is_synthetic", None),
            "model_type": summary.get("model_type", "unknown"),
            "seed": summary.get("seed", None),
            "epochs_ran": summary.get("epochs_ran", None),
            "best_val_loss": summary.get("best_val_loss", None),
            "val_minade": summary.get("final_val_focal_minade", None),
            "val_minfde": summary.get("final_val_focal_minfde", None),
            "peak_vram_mb": summary.get("peak_vram_mb", None),
            "summary": summary,
        })
    return items


def load_history_jsonl(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return []
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def load_model_for_inference(
    model_type: str,
    checkpoint_path: str | None = None,
    device: str = "cpu",
) -> torch.nn.Module:
    """Load one model on demand for single-scene inference."""
    cfg_map = {
        "constant_velocity": "configs/model/cv.yaml",
        "social_lstm": "configs/model/lstm.yaml",
        "interaction_transformer": "configs/model/transformer.yaml",
    }
    cfg = load_experiment_config(model_config=cfg_map[model_type])
    # Respect ablation flags if checkpoint has resolved_config.json
    if checkpoint_path:
        resolved = load_json_safe(Path(checkpoint_path).parent / "resolved_config.json")
        if resolved and "model" in resolved:
            cfg["model"].update(resolved["model"])
    model_cls = MODEL_REGISTRY._items[cfg["model"]["type"]]
    model = model_cls.from_config(cfg)
    if checkpoint_path and model_type != "constant_velocity":
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state)
    return model.to(device).eval()


def get_carla_status() -> dict[str, Any]:
    """Return genuine CARLA installation, raw trace, processed split, and eval status."""
    raw_dir = ROOT_DIR / "data" / "raw" / "carla_traces"
    proc_dir = DATA_PROCESSED / "carla"
    eval_dir = ARTIFACTS_DIR / "experiments" / "carla_eval"
    raw_traces = sorted(raw_dir.glob("*.json")) if raw_dir.exists() else []
    proc_npz = sorted(proc_dir.glob("*.npz")) if proc_dir.exists() else []
    eval_csv = eval_dir / "comparison_table.csv"
    return {
        "carla_pkg_installed": is_carla_available(),
        "raw_trace_dir": str(raw_dir),
        "raw_trace_count": len(raw_traces),
        "raw_trace_files": [str(p) for p in raw_traces],
        "processed_dir": str(proc_dir),
        "processed_npz_count": len(proc_npz),
        "eval_results_available": eval_csv.exists(),
    }
