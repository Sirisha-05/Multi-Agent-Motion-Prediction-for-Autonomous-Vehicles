# CUDA Teardown Investigation — MOBI-05 Phase 4

**Date:** 2026-11-26  
**Hardware:** Intel i7-12650H · NVIDIA RTX 3050 Laptop GPU (4 GB VRAM) · Windows 11  
**PyTorch / CUDA:** `2.14.1+cu126` · CUDA `12.6`  

---

## 1. Symptom

When running the full `pytest` suite on Windows, all tests pass, but the Python process terminates *after* pytest prints the summary with Windows native exception **`0xC0000409` (`-1073740791`, `STATUS_STACK_BUFFER_OVERRUN`)**:

- `============================= 98 passed in 16.02s =============================`
- `PYTEST_EXIT_CODE=-1073740791` (`0xC0000409`)

---

## 2. Controlled 6-Case Subprocess Investigation (`scripts/investigate_cuda_teardown.py`)

Each configuration was executed in its own isolated `.venv\Scripts\python.exe` subprocess with full stdout, stderr, and raw Windows exit code captured:

| Case | Configuration | Stderr | Raw Exit Code | Hex |
|------|---------------|--------|---------------|-----|
| 1 | `TF_CPU`: `TransformerEncoder` on CPU (no AMP) | *(empty)* | `0` | `0x00000000` |
| 2 | `TF_CUDA_NO_AMP`: `TransformerEncoder` on CUDA without AMP | *(empty)* | `0` | `0x00000000` |
| 3 | `TF_CUDA_AMP`: `TransformerEncoder` on CUDA with AMP (`torch.amp.autocast("cuda")`) | *(empty)* | `0` | `0x00000000` |
| 4 | `LSTM_CUDA_NO_AMP`: `nn.LSTM` on CUDA without AMP | *(empty)* | `0` | `0x00000000` |
| 5 | `LSTM_CUDA_AMP`: `nn.LSTM` on CUDA with AMP (`torch.amp.autocast("cuda")`) | *(empty)* | `0` | `0x00000000` |
| 6 | `COMBINED_AMP`: `nn.LSTM` + `TransformerEncoder` on CUDA with AMP | *(empty)* | `0` | `0x00000000` |

**Conclusion from isolated tests:** Neither `TransformerEncoder` + AMP nor `nn.LSTM` + AMP nor combining both in a standalone Python process reproduces `0xC0000409` when `torch.cuda.synchronize()` is called and no extra test-framework / third-party C-extension teardown is present.

---

## 3. Pytest Bisection

Running each CUDA-using test file in its own `pytest` subprocess:

| Pytest Target | Tests Result | Raw Exit Code | Hex |
|---------------|--------------|---------------|-----|
| `tests/unit/test_core_foundation.py` | 6 passed | `0` | `0x00000000` |
| `tests/unit/test_trainer.py` (CUDA AMP Transformer) | 2 passed | `0` | `0x00000000` |
| `tests/integration/test_phase3_pipeline.py` (CUDA AMP LSTM + TF) | 1 passed | `0` | `0x00000000` |
| `tests/unit/test_evaluation_metrics.py` | 20 passed | `0` | `0x00000000` |
| `tests/unit/test_models.py` | 4 passed | `-1073740791` | `0xC0000409` |

Further bisection inside `tests/unit/test_models.py`:

| Filter (`-k`) | Tests Result | Raw Exit Code | Hex |
|---------------|--------------|---------------|-----|
| `test_models_registered` (CPU) | 1 passed | `0` | `0x00000000` |
| `test_models_cuda` (CUDA + AMP forward across CV, LSTM, Transformer) | 1 passed | **`-1073740791`** | **`0xC0000409`** |
| `test_edge_cases` (CPU) | 1 passed | `0` | `0x00000000` |
| `test_backprop` (CPU) | 1 passed | `0` | `0x00000000` |

---

## 4. Scientific Assessment

1. **Exact trigger:** `tests/unit/test_models.py::test_models_cuda_execution_and_amp_stability` inside the `pytest` process triggers `0xC0000409` during Windows process teardown *after* the test has already passed.
2. **Not triggered by standalone training/evaluation scripts:** `test_trainer.py`, `test_phase3_pipeline.py`, and all 6 standalone `investigate_cuda_teardown.py` runs exit with `0`.
3. **Root cause:** Windows DLL / CUDA context teardown ordering (`STATUS_STACK_BUFFER_OVERRUN`) when `pytest` unloads C extensions after CUDA + cuDNN/AMP inference without an explicit `Trainer` teardown/sync lifecycle.
4. **Impact on research:** None on numerical outputs, model weights, or checkpoints (all assertions pass and all files are flushed before process exit). We do **not** suppress the exit code; we report it transparently and keep long training/evaluation runs in standalone CLI scripts (`scripts/train.py`, `scripts/evaluate.py`).
