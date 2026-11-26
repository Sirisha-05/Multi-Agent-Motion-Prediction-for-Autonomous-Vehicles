"""MOBI-05 Research visualisation utilities.

All figures are saved to disk (artifacts/experiments/figures/) as PNG files.
No interactive display is triggered — pyplot is used in Agg backend mode so
this module works headlessly on Windows.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")          # Headless — no display required
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


FIGURES_DIR = Path("artifacts/experiments/figures")


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


# ---------------------------------------------------------------------------
# Training curves
# ---------------------------------------------------------------------------

def plot_training_curves(
    history_jsonl_path: str | Path,
    output_dir: str | Path | None = None,
    title: str = "Training Curves",
) -> Path:
    """Plot training and validation loss curves from a JSONL history file.

    Returns the path to the saved PNG.
    """
    history_jsonl_path = Path(history_jsonl_path)
    out_dir = _ensure_dir(Path(output_dir) if output_dir else FIGURES_DIR)

    records: list[dict] = []
    with open(history_jsonl_path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    epochs = [r.get("epoch", i) for i, r in enumerate(records)]
    train_loss = [r.get("train_loss") for r in records]
    val_loss   = [r.get("val_loss") for r in records]

    fig, ax = plt.subplots(figsize=(8, 4))
    if any(v is not None for v in train_loss):
        ax.plot(epochs, train_loss, label="Train loss", linewidth=1.5)
    if any(v is not None for v in val_loss):
        ax.plot(epochs, val_loss, label="Val loss", linewidth=1.5, linestyle="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    stem = history_jsonl_path.stem.replace("history", "").strip("_") or "model"
    out_path = out_dir / f"training_curves_{stem}.png"
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"[Plot] Training curves → {out_path}")
    return out_path


# ---------------------------------------------------------------------------
# Model comparison bar chart
# ---------------------------------------------------------------------------

def plot_comparison_table(
    results_df: pd.DataFrame,
    metric_col: str = "minADE@6 (m)",
    output_dir: str | Path | None = None,
    title: str = "Model Comparison",
) -> Path:
    """Bar chart comparing models on a single metric column.

    Returns the path to the saved PNG.
    """
    out_dir = _ensure_dir(Path(output_dir) if output_dir else FIGURES_DIR)

    if "model" not in results_df.columns or metric_col not in results_df.columns:
        raise ValueError(
            f"DataFrame must have 'model' and '{metric_col}' columns. "
            f"Got: {list(results_df.columns)}"
        )

    df = results_df.dropna(subset=[metric_col]).copy()
    # Convert to numeric if stored as string (e.g., "1.23±0.04")
    df[metric_col] = pd.to_numeric(
        df[metric_col].astype(str).str.split("±").str[0], errors="coerce"
    )

    fig, ax = plt.subplots(figsize=(max(5, len(df) * 1.4), 4))
    bars = ax.bar(df["model"], df[metric_col], color=["#4C72B0", "#DD8452", "#55A868"][:len(df)])
    ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=9)
    ax.set_ylabel(metric_col)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    out_path = out_dir / f"comparison_{metric_col.replace(' ', '_').replace('/', '_')}.png"
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"[Plot] Comparison bar chart → {out_path}")
    return out_path


# ---------------------------------------------------------------------------
# Reliability / calibration diagram
# ---------------------------------------------------------------------------

def plot_calibration(
    calibration_data: dict[str, Any],
    model_name: str = "model",
    output_dir: str | Path | None = None,
) -> Path:
    """Plot reliability diagram (observed fraction vs expected confidence).

    calibration_data : output of uncertainty.calibration_analysis()
    Returns path to saved PNG.
    """
    out_dir = _ensure_dir(Path(output_dir) if output_dir else FIGURES_DIR)

    expected = np.array(calibration_data["expected_confidences"])
    observed = np.array(calibration_data["observed_fractions"])
    ece      = calibration_data.get("ece", float("nan"))

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration", linewidth=1)
    ax.plot(expected, observed, "o-", label=f"{model_name}  (ECE={ece:.3f})", linewidth=1.5)
    ax.set_xlabel("Expected confidence")
    ax.set_ylabel("Observed fraction")
    ax.set_title("Reliability Diagram")
    ax.legend()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    out_path = out_dir / f"calibration_{model_name}.png"
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"[Plot] Calibration diagram → {out_path}")
    return out_path
