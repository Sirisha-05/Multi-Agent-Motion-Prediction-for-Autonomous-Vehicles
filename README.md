---
title: Multi-Agent Motion Prediction
emoji: 🚗
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
---

# MOBI-05: Multi-Agent Motion Prediction and Interaction-Aware Trajectory Forecasting

B.Tech Capstone Research Project investigating multi-agent autonomous vehicle motion prediction, multimodal uncertainty calibration, interaction modeling, and cross-domain sim-to-real transfer across **Synthetic Road Studio**, an **Argoverse 2 subset**, and **CARLA 0.9.15**.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Sources["1. Data Sources (Strictly Isolated)"]
        SYN["Road Environment Studio<br/>(Synthetic, 390 scenes)"]
        AV2["Argoverse 2 Subset<br/>(1,600 train / 200 val / 200 test)"]
        CARLA["CARLA 0.9.15 Traces<br/>(14 scenes: Town01, Town03, Town05)"]
    end

    subgraph Adapters["2. Adapters & Canonical Vectorizer"]
        SA["StudioAdapter"]
        AA["Argoverse2Adapter"]
        CA["CarlaAdapter + CarlaTrace + CarlaMap"]
        VEC["Canonical Vectorizer<br/>(50 obs @ 10 Hz -> 60 pred @ 10 Hz)"]
        NPZ["Canonical NPZ + Manifest + splits.json"]
    end

    subgraph Models["3. Motion Prediction Models (K=6 Modes)"]
        CV["ConstantVelocityPredictor<br/>(0 params, kinematic baseline)"]
        LSTM["SocialLSTMPredictor<br/>(284,950 params, radial social pooling)"]
        TF["InteractionTransformerPredictor<br/>(511,858 params, A2A + A2L attention)"]
    end

    subgraph Eval["4. Evaluation, Safety & UI"]
        EV["Evaluator & Uncertainty<br/>(ADE, FDE, minADE@6, minFDE@6, MR@6, NLL, ECE)"]
        SAF["Safety Proximity Engine<br/>(TTC & proximity alerts)"]
        UI["Streamlit Dashboard (app.py)<br/>(10 interactive views)"]
    end

    SYN --> SA --> VEC
    AV2 --> AA --> VEC
    CARLA --> CA --> VEC
    VEC --> NPZ

    NPZ --> CV --> EV
    NPZ --> LSTM --> EV
    NPZ --> TF --> EV

    EV --> SAF
    EV --> UI
    SAF --> UI
```

---

## Implemented Modules & Phases

| Phase | Scope | Key Modules |
|---|---|---|
| **1 — Core Foundation** | Configs, SE(2) geometry, device/VRAM monitor, registries, schemas | `src/mobi05/core/` (`schemas.py`, `config.py`, `geometry.py`, `device.py`, `registry.py`) |
| **2 — Road Studio & Vectorizer** | Parametric road layouts, kinematic agent sim, scenario tagging, NPZ vectorization | `src/mobi05/studio/`, `src/mobi05/adapters/vectorizer.py`, `studio_adapter.py`, `splits.py` |
| **3 — Prediction Models & Trainer** | CV, Social LSTM, Interaction Transformer, multimodal NLL/WTA losses, AMP trainer | `src/mobi05/models/`, `src/mobi05/training/` (`dataset.py`, `trainer.py`) |
| **4 — Evaluation & Safety Engine** | Multimodal metrics, uncertainty calibration (NLL, ECE, Brier, entropy), proximity/TTC alerts | `src/mobi05/evaluation/` (`evaluator.py`, `metrics.py`, `uncertainty.py`, `safety.py`, `latency.py`) |
| **5 — Argoverse 2 Experiments** | Real AV2 subset preprocessing, 3-seed training/evaluation, 4-variant ablations, scenario breakdown | `src/mobi05/adapters/argoverse2_adapter.py`, `scripts/preprocess_av2.py`, `scripts/run_phase5_experiments.py` |
| **6 — Visualization & Failure Export** | Calibration plots, training curves, scenario-wise tables, failure-case export | `src/mobi05/evaluation/plotting.py`, `experiment_runner.py`, `scenario_classifier.py` |
| **7 — Interactive Dashboard** | 10-page Midnight Titanium Streamlit research dashboard | `app.py`, `src/mobi05/dashboard/` |
| **8 — CARLA 0.9.15 Integration** | Atomic 10 Hz trace recorder, schema validation, isolated CARLA preprocessing, zero-shot AV2→CARLA eval | `src/mobi05/adapters/carla_*.py`, `scripts/record_carla_traces.py`, `preprocess_carla.py`, `run_carla_eval.py` |

---

## Prediction Models

All models share the same `BaseMotionPredictor` contract (`K = 6` trajectory modes, 5.0 s history `T_obs = 50` at 10 Hz, 6.0 s future `T_pred = 60` at 10 Hz, bivariate Gaussian uncertainty `(mu_x, mu_y, sigma_x, sigma_y, rho)`):

1. **`ConstantVelocityPredictor` (`constant_velocity` / `cv`, 0 trainable params):** Recency-weighted velocity estimation over observed history with analytical yaw/speed spread across `K = 6` modes and growing analytical uncertainty.
2. **`SocialLSTMPredictor` (`social_lstm` / `lstm`, 284,950 params):** 2-layer LSTM temporal encoder (`hidden_dim=96`), radial social pooling (`social_radius_m=35.0`), optional lane context fusion, and K-mode GRU trajectory decoder.
3. **`InteractionTransformerPredictor` (`interaction_transformer`, 511,858 params):** Temporal encoder with relative spatial multi-head attention (`SpatialMultiHeadAttention`) for Agent-to-Agent (A2A) and Agent-to-Lane (A2L) interaction reasoning, plus K-mode trajectory & uncertainty head.

---

## Datasets & Provenance Isolation

Adapters enforce source tagging (`source`, `is_synthetic`) and path/manifest guards so synthetic, AV2, and CARLA datasets are never mixed:

- **Synthetic Road Studio (`data/processed/synthetic_smoke/`):** 390 synthetic scenes (283 train / 54 val / 53 test) generated procedurally for smoke testing and scenario laboratory prototyping.
- **Argoverse 2 Subset (`data/processed/argoverse2/`):** **Subset** of 2,000 real-world U.S. city scenarios (1,600 train / 200 val / 200 test) following official split separation. *Not* the full Argoverse 2 benchmark.
- **CARLA 0.9.15 (`data/processed/carla/`):** 14 recorded 10 Hz mixed-traffic traces across `Town01` (4 seeds), `Town03` (6 seeds), and `Town05` (4 seeds), evaluated as `test` only (`cross_domain_zero_shot_transfer` using AV2-trained checkpoints; no CARLA training or fine-tuning).

---

## Key Verified Results

> Full tables, ablations, scenario breakdowns, and caveats are documented in [docs/experiments_and_results.md](docs/experiments_and_results.md).

### 1. Argoverse 2 Subset — 3-Seed Benchmark (`N = 200` test scenes, seeds `42, 123, 2026`)

| Model | Focal ADE (m) | Focal minADE@6 (m) | Focal minFDE@6 (m) | Focal MR@6 | NLL | ECE | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Constant Velocity | **4.473 ± 0.000** | 3.376 ± 0.000 | 8.692 ± 0.000 | **0.760 ± 0.000** | 13.107 ± 0.000 | 0.227 ± 0.000 | **16.738 ± 0.000** |
| Social LSTM | 11.137 ± 3.900 | 2.834 ± 0.013 | 6.006 ± 0.094 | 0.807 ± 0.034 | 4.508 ± 0.149 | 0.341 ± 0.106 | 28.764 ± 1.199 |
| Interaction Transformer | 5.763 ± 0.686 | **2.483 ± 0.040** | **5.430 ± 0.126** | 0.770 ± 0.064 | **3.978 ± 0.043** | **0.155 ± 0.022** | 25.844 ± 0.283 |

### 2. CARLA Zero-Shot Cross-Domain Transfer (`N = 14` scenes, AV2 seed-42 checkpoints → CARLA)

| Model | ADE (m) | FDE (m) | minADE@6 (m) | minFDE@6 (m) | MissRate@6 | NLL | ECE | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Constant Velocity | **3.439** | **8.719** | **2.452** | 6.526 | **0.429** | 10.442 | 0.205 | **4.913** |
| Social LSTM (AV2→CARLA) | 7.544 | 16.254 | 4.092 | 8.575 | 0.857 | 5.494 | 0.096 | 22.389 |
| Interaction Transformer (AV2→CARLA) | 4.580 | 9.737 | 2.791 | **5.990** | 0.929 | **4.531** | **0.060** | 25.257 |

**Key Domain-Shift Finding:** Under zero-shot AV2→CARLA transfer, `ConstantVelocityPredictor` outperforms both neural models on `ADE`, `FDE`, `minADE@6`, and `MissRate@6`, while `InteractionTransformerPredictor` retains better `minFDE@6` (5.990 m), `NLL` (4.531), and `ECE` (0.060). This reflects real simulator-to-real-world domain shift (CARLA Traffic Manager autopilot & WalkerAIController kinematics, synthetic lane geometry, and a small `N = 14` test set containing some stationary-future scenes).

---

## Environments & Setup (Windows 11 / CUDA)

MOBI-05 uses **two separate Python environments** so the CARLA 0.9.15 Python wheel (`numpy==1.26.4`) never conflicts with the main PyTorch/Streamlit environment (`numpy>=2.0`):

1. **Main Research Environment (`.venv`):**
   - Python `3.10.11`, PyTorch `2.14.1+cu126` (CUDA 12.6 on RTX 3050 Laptop 4 GB VRAM), Streamlit, Plotly, Shapely, PyArrow, `av2` (optional for raw AV2 maps).
   - Install editable package & dev dependencies:
     ```powershell
     .\.venv\Scripts\python.exe -m pip install -e ".[dev]"
     ```
2. **CARLA Recording Environment (`D:\CARLA_0.9.15\.venv_carla310`):**
   - Python `3.10.11`, `carla==0.9.15`, `numpy==1.26.4`.
   - Used **only** to run `scripts/record_carla_traces.py` against CARLA 0.9.15 (`CarlaUE4.exe`). All preprocessing, validation, training, evaluation, and dashboard rendering run in `.venv`.

---

## Common Commands

### Tests
```powershell
.\.venv\Scripts\python.exe -m pytest
```
*(Note: On Windows, `tests/unit/test_models.py::test_models_cuda_execution_and_amp_stability` passes all assertions but can trigger native exit code `0xC0000409` during `pytest` process teardown; see [docs/cuda_teardown_findings.md](docs/cuda_teardown_findings.md). Standalone training and evaluation scripts exit cleanly with code `0`.)*

### Synthetic Dataset Generation
```powershell
.\.venv\Scripts\python.exe scripts/generate_studio_dataset.py --dataset-config configs/dataset/synthetic.yaml
```

### Argoverse 2 Preprocessing, Training & Phase 5 Experiments
```powershell
# Preprocess official train/val/test splits separately
.\.venv\Scripts\python.exe scripts/preprocess_av2.py --dataset-config configs/dataset/argoverse2.yaml

# Train a single model
.\.venv\Scripts\python.exe scripts/train.py --dataset-config configs/dataset/argoverse2.yaml --model-config configs/model/transformer.yaml --seed 42

# Evaluate models on a processed split
.\.venv\Scripts\python.exe scripts/evaluate.py --dataset-config configs/dataset/argoverse2.yaml --split test --model-configs configs/model/cv.yaml configs/model/lstm.yaml configs/model/transformer.yaml --checkpoints none artifacts/checkpoints/av2_s42_lstm/best.pt artifacts/checkpoints/av2_s42_transformer/best.pt

# Run full Phase 5 multi-seed benchmark + ablations + scenario/safety tables
.\.venv\Scripts\python.exe scripts/run_phase5_experiments.py
```

### CARLA Recording, Preprocessing & Zero-Shot Evaluation
```powershell
# 1. Record a 10 Hz CARLA trace (uses CARLA Python 3.10 venv)
D:\CARLA_0.9.15\.venv_carla310\Scripts\python.exe scripts/record_carla_traces.py --town Town05 --seed 700 --num-vehicles 10 --num-pedestrians 8 --num-scenarios 1 --out-dir data/raw/carla_traces --startup-timeout 120 --api-timeout 45 --record-timeout 120 --launch-server

# 2. Preprocess raw CARLA JSON traces into canonical NPZ (uses main .venv)
.\.venv\Scripts\python.exe scripts/preprocess_carla.py --raw-dir data/raw/carla_traces --out-dir data/processed/carla --split test

# 3. Run zero-shot AV2 -> CARLA evaluation (uses main .venv)
.\.venv\Scripts\python.exe scripts/run_carla_eval.py
```

### Interactive Research Dashboard
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```
Launches the 10-view Streamlit dashboard (`Research Overview`, `Road Environment Studio`, `Scenario Laboratory`, `Motion Prediction Explorer`, `Model Comparison`, `Research Evaluation`, `Safety & Uncertainty Analysis`, `Experiment Manager`, `Dataset Explorer`, and `CARLA Integration Status`).

---

## Documentation Index
- [PROJECT_STATUS.md](PROJECT_STATUS.md) — Current implementation status across Phases 1–8 and known environment notes.
- [docs/experiments_and_results.md](docs/experiments_and_results.md) — Detailed AV2 multi-seed, ablation, scenario-wise, safety proximity, and CARLA zero-shot results.
- [docs/cuda_teardown_findings.md](docs/cuda_teardown_findings.md) — Reproducible Windows `pytest` CUDA teardown (`0xC0000409`) investigation.
