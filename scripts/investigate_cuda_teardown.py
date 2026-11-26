"""
Scientific CUDA teardown investigation for MOBI-05 — Phase 4.

Tests the 5 requested configurations (plus a combined LSTM + Transformer run)
in isolated subprocesses so stdout, stderr, and raw Windows process exit codes
(e.g. 0 vs 0xC0000409 / -1073740791) are captured without interference.

Configurations:
    1. TF_CPU           : TransformerEncoder on CPU (no AMP)
    2. TF_CUDA_NO_AMP   : TransformerEncoder on CUDA without AMP
    3. TF_CUDA_AMP      : TransformerEncoder on CUDA with AMP (torch.amp.autocast)
    4. LSTM_CUDA_NO_AMP : nn.LSTM on CUDA without AMP
    5. LSTM_CUDA_AMP    : nn.LSTM on CUDA with AMP (torch.amp.autocast)
    6. COMBINED_AMP     : Both nn.LSTM and TransformerEncoder on CUDA with AMP

Usage:
    .\.venv\Scripts\python.exe scripts\investigate_cuda_teardown.py TF_CPU
"""

from __future__ import annotations

import sys

import torch
import torch.nn as nn


def run_transformer(device: torch.device, use_amp: bool) -> None:
    enc_layer = nn.TransformerEncoderLayer(
        d_model=64,
        nhead=4,
        dim_feedforward=128,
        batch_first=True,
        norm_first=True,
    )
    enc = nn.TransformerEncoder(
        enc_layer,
        num_layers=2,
        enable_nested_tensor=False,
    ).to(device)
    x = torch.randn(8, 50, 64, device=device, requires_grad=True)
    if use_amp:
        with torch.amp.autocast("cuda"):
            out = enc(x)
            loss = out.pow(2).mean()
    else:
        out = enc(x)
        loss = out.pow(2).mean()
    loss.backward()
    if device.type == "cuda":
        torch.cuda.synchronize()
    print(f"  Transformer output shape: {tuple(out.shape)}, loss: {loss.item():.6f}")


def run_lstm(device: torch.device, use_amp: bool) -> None:
    lstm = nn.LSTM(input_size=4, hidden_size=32, num_layers=2, batch_first=True).to(device)
    x = torch.randn(8, 50, 4, device=device, requires_grad=True)
    if use_amp:
        with torch.amp.autocast("cuda"):
            out, _ = lstm(x)
            loss = out.pow(2).mean()
    else:
        out, _ = lstm(x)
        loss = out.pow(2).mean()
    loss.backward()
    if device.type == "cuda":
        torch.cuda.synchronize()
    print(f"  LSTM output shape: {tuple(out.shape)}, loss: {loss.item():.6f}")


def main() -> int:
    case = sys.argv[1].upper() if len(sys.argv) > 1 else "TF_CPU"
    cuda_ok = torch.cuda.is_available()
    print(f"[CUDA-INVESTIGATION] Case={case}")
    print(f"  PyTorch={torch.__version__}, CUDA_available={cuda_ok}, CUDA={torch.version.cuda}")
    if cuda_ok:
        print(f"  Device={torch.cuda.get_device_name(0)}")

    if case == "TF_CPU":
        run_transformer(torch.device("cpu"), use_amp=False)
    elif case == "TF_CUDA_NO_AMP":
        if not cuda_ok:
            print("CUDA unavailable", file=sys.stderr)
            return 2
        run_transformer(torch.device("cuda"), use_amp=False)
    elif case == "TF_CUDA_AMP":
        if not cuda_ok:
            print("CUDA unavailable", file=sys.stderr)
            return 2
        run_transformer(torch.device("cuda"), use_amp=True)
    elif case == "LSTM_CUDA_NO_AMP":
        if not cuda_ok:
            print("CUDA unavailable", file=sys.stderr)
            return 2
        run_lstm(torch.device("cuda"), use_amp=False)
    elif case == "LSTM_CUDA_AMP":
        if not cuda_ok:
            print("CUDA unavailable", file=sys.stderr)
            return 2
        run_lstm(torch.device("cuda"), use_amp=True)
    elif case == "COMBINED_AMP":
        if not cuda_ok:
            print("CUDA unavailable", file=sys.stderr)
            return 2
        run_lstm(torch.device("cuda"), use_amp=True)
        run_transformer(torch.device("cuda"), use_amp=True)
    else:
        print(f"Unknown case: {case}", file=sys.stderr)
        return 2

    print(f"[CUDA-INVESTIGATION] Case={case} finished Python body cleanly (returning 0).")
    sys.stdout.flush()
    sys.stderr.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
