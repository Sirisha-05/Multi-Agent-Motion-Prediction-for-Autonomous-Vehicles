# MOBI-05 — Project Status

**Last Updated:** 2026-11-26  
**Project:** Multi-Agent Motion Prediction and Interaction-Aware Trajectory Forecasting for Autonomous Vehicles  
**Hardware:** Windows 11 · Intel i7-12650H · 16 GB RAM · NVIDIA RTX 3050 Laptop GPU (4 GB VRAM)  
**Environment:** `.venv` · Python 3.10.11 · PyTorch 2.14.1+cu126 (CUDA 12.6)  

---

## 1. Completed Modules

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

---

## 2. Existing Checkpoints & Synthetic Experiment Results

All results below are from **SYNTHETIC** scenes (`data/processed/synthetic_smoke/`, 390 scenes, 10 epochs, RTX 3050, AMP fp16, seed 42):

| Model | Checkpoint | Best Val Loss | Val minADE@6 | Val minFDE@6 | Peak VRAM | Time |
|-------|------------|---------------|--------------|--------------|-----------|------|
| Constant Velocity | *(eval only)* | — | 4.812 m | 13.752 m | — | — |
| Social LSTM | `artifacts/checkpoints/synthetic_smoke_lstm/best.pt` | 8.181 | 6.396 m | 15.061 m | 404.25 MiB | 143.35 s |
| Interaction Transformer | `artifacts/checkpoints/synthetic_smoke_transformer/best.pt` | 7.819 | 4.463 m | 11.124 m | 244.12 MiB | 142.57 s |

Logs preserved in:
- `artifacts/checkpoints/synthetic_smoke_lstm/{history.jsonl,summary.json}`
- `artifacts/checkpoints/synthetic_smoke_transformer/{history.jsonl,summary.json}`

---

## 3. Phase 4 Status (Infrastructure Complete, Awaiting Real AV2 Data)

- `src/mobi05/adapters/argoverse2_adapter.py` — `ADAPTER_REGISTRY.register(...)` and `source`/`is_synthetic` fixed; passes synthetic Parquet fixture tests; **pending validation against genuine AV2 Motion Forecasting files**.
- `src/mobi05/adapters/carla_adapter.py` — stub registered cleanly in `ADAPTER_REGISTRY` (`NotImplementedError` until Phase 6).
- `src/mobi05/evaluation/` (`metrics.py`, `latency.py`, `evaluator.py`, `uncertainty.py`, `safety.py`, `experiment_runner.py`, `plotting.py`) — complete:
  - Most-probable mode (`argmax(mode_probs)`) for single-mode ADE/FDE.
  - Independent `minADE@K` / `minFDE@K` across `K=6` modes.
  - Separate `focal_metrics` and `all_agent_metrics` reporting.
  - `uncertainty` integration (bivariate Gaussian NLL, mode entropy, Brier displacement score, calibration ECE).
  - `export_failure_cases` sorting fixed.
- CLI scripts added: `scripts/preprocess_av2.py`, `scripts/evaluate.py` (both verified via `--help`).
- CUDA teardown investigation: `scripts/investigate_cuda_teardown.py` and `docs/cuda_teardown_findings.md` updated with reproducible 6-case subprocess results and pytest bisection.

---

## 4. Test Results (Current Verified State)

- Full `pytest` suite: **99 passed** (`test_evaluation_metrics.py`: 21 passed, `test_safety_calibration.py`: 15 passed, `test_argoverse2_adapter.py`: 13 passed, `test_phase4_pipeline.py`: 6 passed, plus all 44 Phase 1–3 tests).
- Note: Full `pytest` process still exits with `-1073740791` (`0xC0000409`) after printing `99 passed` due to `test_models_cuda_execution_and_amp_stability` teardown on Windows (see `docs/cuda_teardown_findings.md`). Standalone training/evaluation scripts exit with `0`.

---

## 5. Known Bugs & Blockers

1. **Windows CUDA teardown exit code `0xC0000409`** — isolated to `test_models_cuda_execution_and_amp_stability` inside `pytest` (`0` in all 6 standalone CUDA/CPU test cases).
2. **No real Argoverse 2 data downloaded yet** — awaiting user approval of storage calculation & subset download proposal.
3. **Git repository** has no initial commit yet (`master` has untracked files only).

---

## 6. Exact Next Implementation Tasks

1. Await user approval for Argoverse 2 subset download to `D:\Personal\4-1\MOBI-05-RESEARCH\data\raw\argoverse2\`.
2. Install `av2` (if needed for map API) and download approved AV2 subset.
3. Validate `Argoverse2Adapter` against genuine AV2 Parquet + map files and run `scripts/preprocess_av2.py`.
4. Proceed to Phase 5 (real AV2 training & 3-seed evaluation).
