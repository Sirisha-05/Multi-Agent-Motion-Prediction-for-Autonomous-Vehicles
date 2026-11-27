# MOBI-05 — Project Status

**Last Updated:** 2026-11-27  
**Project:** Multi-Agent Motion Prediction and Interaction-Aware Trajectory Forecasting for Autonomous Vehicles  
**Hardware:** Windows 11 · Intel i7-12650H · 16 GB RAM · NVIDIA RTX 3050 Laptop GPU (4 GB VRAM)  
**Main Environment:** `.venv` · Python 3.10.11 · PyTorch 2.14.1+cu126 (CUDA 12.6)  
**CARLA Environment:** `D:\CARLA_0.9.15\.venv_carla310` · Python 3.10.11 · `carla==0.9.15` · `numpy==1.26.4`

---

## 1. Completed Phases & Modules (Phases 1–8)

### Phase 1 — Environment & Core Foundation
- `src/mobi05/core/schemas.py` (`AgentTrack`, `AgentType`, `CanonicalScene`, `PredictionOutput`, `RawScene`, `RoadNetwork`, `SafetyReport`, `SceneBatch`, `TrafficControl`, `TrafficLightState`)
- `src/mobi05/core/config.py` (`load_yaml`, `deep_merge`, `load_experiment_config`)
- `src/mobi05/core/geometry.py` (SE(2) transforms, polyline utilities)
- `src/mobi05/core/device.py` (`resolve_device`, `seed_everything`, `VRAMMonitor`, `get_gpu_memory_info`)
- `src/mobi05/core/registry.py` (`Registry`, `MODEL_REGISTRY`, `ADAPTER_REGISTRY`)
- `configs/base.yaml`, `configs/dataset/*.yaml`, `configs/model/*.yaml`, `configs/experiments/*.yaml`

### Phase 2 — Road Studio, Scenario Laboratory, Vectorizer & Splits
- `src/mobi05/studio/road_elements.py`, `layouts.py`, `agents_sim.py`, `scenarios.py`, `scenario_tagger.py`
- `src/mobi05/adapters/base.py`, `vectorizer.py`, `studio_adapter.py`, `splits.py`
- `scripts/generate_studio_dataset.py`
- Generated synthetic dataset: `data/processed/synthetic_smoke/` (390 SYNTHETIC scenes: 283 train, 54 val, 53 test)

### Phase 3 — Prediction Models, Losses & Training Engine
- `src/mobi05/models/base.py`, `constant_velocity.py`, `social_lstm.py`, `interaction_transformer.py`, `losses.py`
- `src/mobi05/training/dataset.py`, `trainer.py`
- `scripts/train.py`

### Phase 4 — Evaluation, Uncertainty & Safety Engine
- `src/mobi05/evaluation/` (`metrics.py`, `latency.py`, `evaluator.py`, `uncertainty.py`, `safety.py`, `experiment_runner.py`, `plotting.py`, `scenario_classifier.py`)
- Single-mode `argmax(mode_probs)` ADE/FDE, independent `minADE@K` / `minFDE@K` (`K=6`), separate `focal_metrics` and `all_agent_metrics`, bivariate Gaussian NLL, mode entropy, Brier score, calibration ECE, and proximity/TTC safety alerts.
- CLI scripts: `scripts/evaluate.py`, `scripts/investigate_cuda_teardown.py`

### Phase 5 & 6 — Argoverse 2 Subset Training, Ablations & Figures
- `src/mobi05/adapters/argoverse2_adapter.py`, `scripts/download_av2_subset.py`, `scripts/preprocess_av2.py`, `scripts/run_phase5_experiments.py`
- Preprocessed AV2 **subset** (`data/processed/argoverse2/`): 1,600 train / 200 val / 200 test (`official_train_val_test_separated`).
- Completed 3-seed benchmark (`42`, `123`, `2026`), 4-variant seed-42 ablation study, scenario-wise evaluation across 12 tags, safety proximity summary, and 7 figures in `artifacts/experiments/phase5_av2/`.

### Phase 7 — Interactive Research Dashboard
- `app.py` and `src/mobi05/dashboard/` (`data_loader.py`, `plotting_plotly.py`, `theme.py`, `views/*.py`)
- 10 interactive views covering research overview, Road Studio, Scenario Laboratory, motion prediction explorer, model comparison, research evaluation, safety & uncertainty analysis, experiment manager, dataset explorer, and CARLA status.

### Phase 8 (Stages 8.4–8.8) — CARLA 0.9.15 Integration & Zero-Shot Evaluation
- `src/mobi05/adapters/carla_adapter.py`, `carla_map.py`, `carla_recorder.py`, `carla_trace.py`, `carla_visualizer.py`
- `scripts/record_carla_traces.py`, `scripts/preprocess_carla.py`, `scripts/run_carla_eval.py`
- Recorded and validated 14 raw 10 Hz traces across `Town01` (4 seeds), `Town03` (6 seeds), and `Town05` (4 seeds).
- Preprocessed into `data/processed/carla/test.npz` (14 scenes, `agent_hist=(14,32,50,9)`, `agent_future=(14,32,60,2)`).
- Executed zero-shot AV2→CARLA evaluation into `artifacts/experiments/carla_eval/` (Stage 8.7 single-scene outputs preserved in `artifacts/experiments/carla_eval_backup_stage87/`).

---

## 2. Experiment Results Summary

Detailed tables and caveats are maintained in [docs/experiments_and_results.md](docs/experiments_and_results.md):

- **Synthetic Smoke (`synthetic_smoke`, 10 epochs, seed 42):** `InteractionTransformerPredictor` (`val minADE@6 = 4.463 m`, `minFDE@6 = 11.124 m`), `ConstantVelocityPredictor` (`4.812 m` / `13.752 m`), `SocialLSTMPredictor` (`6.396 m` / `15.061 m`).
- **Argoverse 2 Subset (`N = 200` test, 3 seeds):** `InteractionTransformerPredictor` achieved the best `focal_minADE@6` (`2.483 ± 0.040 m`), `focal_minFDE@6` (`5.430 ± 0.126 m`), `NLL` (`3.978 ± 0.043`), and `ECE` (`0.155 ± 0.022`); `ConstantVelocityPredictor` achieved lower single-mode `focal_ADE` (`4.473 m`) and `focal_MR@6` (`0.760`).
- **CARLA Zero-Shot Transfer (`N = 14` test, AV2 seed-42 checkpoints):** `ConstantVelocityPredictor` outperformed both neural models on `ADE` (`3.439 m`), `FDE` (`8.719 m`), `minADE@6` (`2.452 m`), and `MissRate@6` (`0.429`); `InteractionTransformerPredictor` achieved the best `minFDE@6` (`5.990 m`), `NLL` (`4.531`), and `ECE` (`0.060`).

---

## 3. Repository & Test Status

- **Git Status:** Local `master` branch has commits `a896cac` (initial platform) and `20bced0` (Stages 8.4–8.8). Remote `origin` is configured (`https://github.com/Sirisha-05/Multi-Agent-Motion-Prediction-for-Autonomous-Vehicles.git`); push requires GitHub PAT/OAuth authentication via Git Credential Manager.
- **Unit & Integration Tests:**
  - `tests/unit/test_carla_adapter.py`: **21 passed** (verified after Stage 8.4–8.8).
  - Full `tests/` directory includes 15 unit test modules and 3 integration test modules (`test_phase2_studio_pipeline.py`, `test_phase3_pipeline.py`, `test_phase4_pipeline.py`).

---

## 4. Known Technical Notes & Constraints

1. **Windows CUDA teardown exit code `0xC0000409`:** Isolated to `tests/unit/test_models.py::test_models_cuda_execution_and_amp_stability` during `pytest` process teardown after all assertions pass; standalone scripts exit with `0` (see [docs/cuda_teardown_findings.md](docs/cuda_teardown_findings.md)).
2. **Dataset Scope:** Argoverse 2 experiments cover a **2,000-scene subset** (1,600/200/200), not the full Argoverse 2 dataset.
3. **CARLA Evaluation Scope:** Strictly **zero-shot transfer** from AV2-trained checkpoints (`seed 42`) onto 14 offline CARLA traces; no CARLA training or fine-tuning has been performed.
4. **Safety Metrics Scope:** Safety proximity counts in `safety_proximity_summary.csv` represent **predicted-trajectory proximity/TTC alerts**, not confirmed physical collisions.
