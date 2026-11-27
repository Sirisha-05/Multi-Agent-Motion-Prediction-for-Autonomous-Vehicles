# MOBI-05 Experiments & Results

This document summarizes all verified experiment outputs stored in `artifacts/experiments/` and checkpoint logs in `artifacts/checkpoints/`.

---

## 1. Datasets Evaluated

| Dataset | Directory | Split Counts | Source / Provenance |
|---|---|---|---|
| **Synthetic Road Studio** | `data/processed/synthetic_smoke/` | 283 train / 54 val / 53 test (390 total) | `is_synthetic: true`, procedural studio scenarios |
| **Argoverse 2 Subset** | `data/processed/argoverse2/` | 1,600 train / 200 val / 200 test (2,000 total) | `source: "argoverse2"`, `is_synthetic: false`, `official_train_val_test_separated` |
| **CARLA 0.9.15 Traces** | `data/processed/carla/` | 14 test (Town01: 4, Town03: 6, Town05: 4) | `source: "carla"`, `is_synthetic: false`, `carla_offline_trace_evaluation` |

All datasets use the canonical 10 Hz tensor contract: `T_obs = 50` (5.0 s history), `T_pred = 60` (6.0 s future), `A_max = 32` agents, `K = 6` predicted modes.

---

## 2. Synthetic Smoke Benchmark (`synthetic_smoke`, Seed 42)

Trained for 10 epochs on NVIDIA RTX 3050 Laptop GPU (4 GB VRAM, AMP fp16):

| Model | Best Val Loss | Val minADE@6 (m) | Val minFDE@6 (m) | Peak VRAM | Training Time |
|---|---:|---:|---:|---:|---:|
| Constant Velocity *(eval only)* | — | 4.812 | 13.752 | — | — |
| Social LSTM | 8.181 | 6.396 | 15.061 | 404.25 MiB | 143.35 s |
| Interaction Transformer | **7.819** | **4.463** | **11.124** | 244.12 MiB | 142.57 s |

---

## 3. Argoverse 2 Subset — 3-Seed Benchmark (`N = 200` Test Scenes)

Results from `artifacts/experiments/phase5_av2/tables/multiseed_benchmark.csv` across seeds `42`, `123`, and `2026`.

### Focal-Agent Metrics (`mean ± std`)

| Model | Params | Focal ADE (m) | Focal FDE (m) | Focal minADE@6 (m) | Focal minFDE@6 (m) | Focal MR@6 |
|---|---:|---:|---:|---:|---:|---:|
| Constant Velocity | 0 | **4.473 ± 0.000** | **11.345 ± 0.000** | 3.376 ± 0.000 | 8.692 ± 0.000 | **0.760 ± 0.000** |
| Social LSTM | 284,950 | 11.137 ± 3.900 | 22.979 ± 6.986 | 2.834 ± 0.013 | 6.006 ± 0.094 | 0.807 ± 0.034 |
| Interaction Transformer | 511,858 | 5.763 ± 0.686 | 13.405 ± 1.333 | **2.483 ± 0.040** | **5.430 ± 0.126** | 0.770 ± 0.064 |

### All-Agent, Uncertainty Calibration & Latency (`mean ± std`)

| Model | All minADE@6 (m) | All minFDE@6 (m) | NLL | ECE | Brier | Entropy | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Constant Velocity | 2.501 ± 0.000 | 6.267 ± 0.000 | 13.107 ± 0.000 | 0.227 ± 0.000 | **60.961 ± 0.000** | 1.498 ± 0.000 | **16.738 ± 0.000** |
| Social LSTM | 2.088 ± 0.005 | 4.401 ± 0.024 | 4.508 ± 0.149 | 0.341 ± 0.106 | 174.782 ± 10.974 | 1.785 ± 0.003 | 28.764 ± 1.199 |
| Interaction Transformer | **2.045 ± 0.002** | **4.388 ± 0.104** | **3.978 ± 0.043** | **0.155 ± 0.022** | 98.020 ± 12.522 | 1.686 ± 0.028 | 25.844 ± 0.283 |

**Observations:**
- `InteractionTransformerPredictor` achieves the strongest multimodal accuracy (`focal_minADE@6 = 2.483 m`, `focal_minFDE@6 = 5.430 m`) and probabilistic calibration (`NLL = 3.978`, `ECE = 0.155`).
- `ConstantVelocityPredictor` retains lower single-mode (`argmax`) `focal_ADE` and `focal_MR@6` than both learned models on this 1,600-scene training subset.

---

## 4. Interaction Transformer Ablation Study (AV2 Subset, Seed 42, `N = 200`)

Results from `artifacts/experiments/phase5_av2/tables/ablations_summary.csv`:

| Variant | Params | Focal ADE (m) | Focal minADE@6 (m) | Focal minFDE@6 (m) | Focal MR@6 | NLL | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| `full_model` | 511,858 | 6.721 | 2.537 | 5.542 | 0.805 | **3.923** | 0.184 |
| `no_a2a_interaction` | 361,706 | 6.360 | 2.722 | 6.072 | 0.815 | 4.058 | 0.196 |
| `no_map` | 421,774 | **4.897** | 2.478 | **5.301** | 0.690 | 4.043 | **0.121** |
| `no_uncertainty_nll` | 511,858 | 6.336 | **2.467** | 5.410 | **0.670** | 12.601 | 0.327 |

**Takeaways:**
- Removing Agent-to-Agent attention (`no_a2a_interaction`) degrades multimodal `focal_minADE@6` (`2.537 m -> 2.722 m`) and `focal_minFDE@6` (`5.542 m -> 6.072 m`).
- Removing uncertainty NLL supervision (`no_uncertainty_nll`) causes severe probabilistic degradation (`NLL: 3.923 -> 12.601`, `ECE: 0.184 -> 0.327`), confirming its necessity for calibrated uncertainty.
- On this 1,600-scene subset, `no_map` achieved slightly lower `focal_minADE@6` and `focal_MR@6` than `full_model` while `full_model` achieved the best `NLL`.

---

## 5. Scenario-Wise & Safety Proximity Analysis (AV2 Subset, `N = 200`)

- **Scenario-Wise Evaluation (`artifacts/experiments/phase5_av2/tables/scenario_wise_eval.csv`):** Evaluates all three models across 6 cities (`austin` 45, `dearborn` 28, `miami` 57, `palo-alto` 13, `pittsburgh` 31, `washington-dc` 26) and 6 traffic/maneuver regimes (`dense_traffic` 194, `moderate_traffic` 6, `straight_cruising` 124, `lateral_maneuver` 41, `turning` 26, `stationary_or_low_speed` 9). On `turning` scenes (`N = 26`), `InteractionTransformerPredictor` achieves `minADE@6 = 5.104 m` vs `5.611 m` (Social LSTM) and `6.442 m` (Constant Velocity).
- **Safety Proximity Summary (`artifacts/experiments/phase5_av2/tables/safety_proximity_summary.csv`):** Labeled explicitly as **`PROXIMITY ALERTS (not confirmed collisions)`**:
  - `constant_velocity`: 195 / 200 scenes (`0.975`), 66,377 proximity events, mean min TTC `0.267 s`.
  - `social_lstm`: 195 / 200 scenes (`0.975`), 66,031 proximity events, mean min TTC `0.200 s`.
  - `interaction_transformer`: 197 / 200 scenes (`0.985`), 68,998 proximity events, mean min TTC `0.309 s`.

---

## 6. CARLA Cross-Domain Zero-Shot Transfer (`N = 14` Scenes)

Results from `artifacts/experiments/carla_eval/comparison_table.csv` and `carla_eval_metadata.json`.  
Evaluation type: **`cross_domain_zero_shot_transfer`** — AV2-trained checkpoints (`seed 42`, 1,600 train / 200 val) evaluated directly on 14 CARLA 0.9.15 traces (`Town01`: 4, `Town03`: 6, `Town05`: 4) with **no CARLA training or fine-tuning**.

| Model | ADE (m) | FDE (m) | minADE@6 (m) | minFDE@6 (m) | MissRate@6 | NLL | ECE | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Constant Velocity | **3.439** | **8.719** | **2.452** | 6.526 | **0.429** | 10.442 | 0.205 | **4.913** |
| Social LSTM (AV2→CARLA) | 7.544 | 16.254 | 4.092 | 8.575 | 0.857 | 5.494 | 0.096 | 22.389 |
| Interaction Transformer (AV2→CARLA) | 4.580 | 9.737 | 2.791 | **5.990** | 0.929 | **4.531** | **0.060** | 25.257 |

### Domain-Shift Findings & Limitations

1. **Kinematic & Behavioral Shift:** Models trained on human U.S. urban driving in Argoverse 2 encounter deterministic CARLA `TrafficManager` autopilot and `WalkerAIController` kinematics, where constant-velocity extrapolation aligns more closely with short-horizon autopilot motion.
2. **Map Representation Shift:** CARLA synthetic lane centerlines and road boundary widths differ from Argoverse 2 HD maps.
3. **Small Sample Size & Stationary-Future Scenes:** The CARLA test set has `N = 14` scenes, including 4 scenes where the focal vehicle came to a stop before or during the prediction horizon (`s42`, `s200`, `s400`, `s500`), which amplifies sensitivity of aggregate `MissRate@6` and `ADE`.
4. **Probabilistic Calibration Advantage Preserved:** Despite higher displacement error than Constant Velocity, `InteractionTransformerPredictor` maintains substantially better probabilistic calibration (`NLL = 4.531` vs `10.442`, `ECE = 0.060` vs `0.205`) and lowest `minFDE@6` (`5.990 m`).
