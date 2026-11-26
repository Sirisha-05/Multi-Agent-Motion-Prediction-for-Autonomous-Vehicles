"""VRAM-aware AMP training engine with checkpointing, resuming, and early stopping."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from mobi05.core.device import VRAMMonitor, resolve_device, seed_everything
from mobi05.core.schemas import PredictionOutput, SceneBatch
from mobi05.models.losses import compute_loss_from_config


@dataclass
class TrainConfig:
    """Configuration for the MOBI-05 training loop."""

    epochs: int = 20
    batch_size: int = 16
    grad_accum_steps: int = 2
    lr: float = 5e-4
    min_lr: float = 1e-5
    weight_decay: float = 1e-4
    grad_clip_norm: float = 5.0
    early_stopping_patience: int = 7
    amp: bool = True
    device: str = "auto"
    vram_budget_mb: float = 3500.0
    seed: int = 42
    deterministic: bool = True
    checkpoint_dir: str = "artifacts/checkpoints/run"
    experiment_name: str = "mobi05_run"

    @classmethod
    def from_config(cls, cfg: dict[str, Any], checkpoint_dir: str | None = None, seed: int | None = None) -> TrainConfig:
        tr = cfg.get("training", {})
        hw = cfg.get("hardware", {})
        rep = cfg.get("reproducibility", {})
        ds = cfg.get("dataset", {})
        mdl = cfg.get("model", {})
        eff_seed = int(seed if seed is not None else rep.get("default_seed", 42))
        default_ckpt = f"artifacts/checkpoints/{ds.get('source', 'unknown')}_{mdl.get('type', 'model')}_s{eff_seed}"
        return cls(
            epochs=int(tr.get("epochs", 20)),
            batch_size=int(tr.get("batch_size", 16)),
            grad_accum_steps=int(tr.get("grad_accum_steps", 2)),
            lr=float(tr.get("lr", 5e-4)),
            min_lr=float(tr.get("min_lr", 1e-5)),
            weight_decay=float(tr.get("weight_decay", 1e-4)),
            grad_clip_norm=float(tr.get("grad_clip_norm", 5.0)),
            early_stopping_patience=int(tr.get("early_stopping_patience", 7)),
            amp=bool(hw.get("amp", True)),
            device=str(hw.get("device", "auto")),
            vram_budget_mb=float(hw.get("vram_budget_mb", 3500.0)),
            seed=eff_seed,
            deterministic=bool(rep.get("deterministic", True)),
            checkpoint_dir=checkpoint_dir or default_ckpt,
            experiment_name=f"{ds.get('name', 'dataset')}_{mdl.get('name', 'model')}_s{eff_seed}",
        )


def _compute_focal_kinematic_snapshot(
    output: PredictionOutput,
    batch: SceneBatch,
) -> tuple[float, float]:
    """Compute focal-agent minADE@K and minFDE@K for epoch progress logging."""
    with torch.no_grad():
        focal_out = output.focal_view(batch.focal_index)
        pred = focal_out.trajectories.squeeze(1).float()  # [B, K, T, 2]
        b = pred.shape[0]
        idx = torch.arange(b, device=pred.device)
        tgt = batch.agent_future[idx, batch.focal_index].float()  # [B, T, 2]
        mask = batch.agent_future_mask[idx, batch.focal_index]  # [B, T]
        err = torch.linalg.norm(pred - tgt.unsqueeze(1), dim=-1)  # [B, K, T]
        mask_f = mask.float().unsqueeze(1)
        ade_k = (err * mask_f).sum(dim=-1) / mask_f.sum(dim=-1).clamp(min=1.0)
        t_last = mask.long().sum(dim=-1).clamp(min=1) - 1  # [B]
        fde_k = err[idx, :, t_last]  # [B, K]
        min_ade = float(ade_k.min(dim=-1).values.mean().item())
        min_fde = float(fde_k.min(dim=-1).values.mean().item())
        return min_ade, min_fde


class Trainer:
    """AMP-enabled, 4 GB VRAM-safe training and checkpointing engine."""

    def __init__(
        self,
        model: nn.Module,
        full_config: dict[str, Any],
        train_config: TrainConfig | None = None,
    ) -> None:
        self.cfg = full_config
        self.tcfg = train_config or TrainConfig.from_config(full_config)
        seed_everything(self.tcfg.seed, deterministic=self.tcfg.deterministic)

        self.device = resolve_device(self.tcfg.device)
        self.model = model.to(self.device)
        self.use_amp = bool(self.tcfg.amp and self.device.type == "cuda")
        self.vram_monitor = VRAMMonitor(self.device, budget_mb=self.tcfg.vram_budget_mb)

        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        self.has_trainable = len(trainable_params) > 0
        self.optimizer = (
            torch.optim.AdamW(
                trainable_params,
                lr=self.tcfg.lr,
                weight_decay=self.tcfg.weight_decay,
            )
            if self.has_trainable
            else None
        )
        self.scheduler = (
            torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=max(1, self.tcfg.epochs),
                eta_min=self.tcfg.min_lr,
            )
            if self.optimizer is not None
            else None
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        self.ckpt_dir = Path(self.tcfg.checkpoint_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.history: list[dict[str, Any]] = []
        self.best_val_loss = float("inf")
        self.start_epoch = 1

    def save_checkpoint(self, path: str | Path, epoch: int) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        ds = self.cfg.get("dataset", {})
        mdl = self.cfg.get("model", {})
        payload = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict() if self.optimizer is not None else None,
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler is not None else None,
            "scaler_state_dict": self.scaler.state_dict() if self.use_amp else None,
            "best_val_loss": self.best_val_loss,
            "history": self.history,
            "config": self.cfg,
            "train_config": asdict(self.tcfg),
            "model_type": mdl.get("type", "unknown"),
            "dataset_source": ds.get("source", "unknown"),
            "is_synthetic": bool(ds.get("is_synthetic", False)),
        }
        torch.save(payload, out_path)
        return out_path

    def load_checkpoint(self, path: str | Path, load_optimizer: bool = True) -> dict[str, Any]:
        ckpt = torch.load(Path(path), map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        if load_optimizer and self.optimizer is not None and ckpt.get("optimizer_state_dict") is not None:
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if load_optimizer and self.scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
            self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if load_optimizer and self.use_amp and ckpt.get("scaler_state_dict") is not None:
            self.scaler.load_state_dict(ckpt["scaler_state_dict"])
        self.best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        self.history = list(ckpt.get("history", []))
        self.start_epoch = int(ckpt.get("epoch", 0)) + 1
        return ckpt

    def _run_train_epoch(self, loader: DataLoader[SceneBatch]) -> dict[str, float]:
        if not self.has_trainable or self.optimizer is None:
            raise RuntimeError("Cannot run gradient training on a parameter-free baseline model.")
        self.model.train()
        accum = max(1, self.tcfg.grad_accum_steps)
        self.optimizer.zero_grad(set_to_none=True)

        total_loss = 0.0
        total_reg = 0.0
        total_mode = 0.0
        num_steps = 0
        optimizer_stepped = False

        for step_idx, batch in enumerate(loader, start=1):
            batch_dev = batch.to(self.device, non_blocking=(self.device.type == "cuda"))
            with torch.amp.autocast(self.device.type, enabled=self.use_amp):
                out = self.model(batch_dev)
                loss, parts = compute_loss_from_config(out, batch_dev, self.cfg)
                scaled_loss = loss / accum

            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss encountered at step {step_idx}: {parts}")

            self.scaler.scale(scaled_loss).backward()
            if step_idx % accum == 0 or step_idx == len(loader):
                self.scaler.unscale_(self.optimizer)
                if self.tcfg.grad_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.tcfg.grad_clip_norm)
                scale_before = self.scaler.get_scale() if self.use_amp else 1.0
                self.scaler.step(self.optimizer)
                self.scaler.update()
                if not self.use_amp or self.scaler.get_scale() >= scale_before:
                    optimizer_stepped = True
                self.optimizer.zero_grad(set_to_none=True)

            total_loss += parts["loss_total"]
            total_reg += parts["loss_reg"]
            total_mode += parts["loss_mode"]
            num_steps += 1

        denom = max(1, num_steps)
        return {
            "train_loss": total_loss / denom,
            "train_reg": total_reg / denom,
            "train_mode": total_mode / denom,
            "_optimizer_stepped": float(optimizer_stepped),
        }

    @torch.no_grad()
    def evaluate_loader(self, loader: DataLoader[SceneBatch]) -> dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        total_reg = 0.0
        total_mode = 0.0
        ade_sum = 0.0
        fde_sum = 0.0
        num_batches = 0

        for batch in loader:
            batch_dev = batch.to(self.device, non_blocking=(self.device.type == "cuda"))
            with torch.amp.autocast(self.device.type, enabled=self.use_amp):
                out = self.model(batch_dev)
                _, parts = compute_loss_from_config(out, batch_dev, self.cfg)
            min_ade, min_fde = _compute_focal_kinematic_snapshot(out, batch_dev)
            total_loss += parts["loss_total"]
            total_reg += parts["loss_reg"]
            total_mode += parts["loss_mode"]
            ade_sum += min_ade
            fde_sum += min_fde
            num_batches += 1

        denom = max(1, num_batches)
        return {
            "val_loss": total_loss / denom,
            "val_reg": total_reg / denom,
            "val_mode": total_mode / denom,
            "val_focal_minade": ade_sum / denom,
            "val_focal_minfde": fde_sum / denom,
        }

    def fit(
        self,
        train_loader: DataLoader[SceneBatch],
        val_loader: DataLoader[SceneBatch],
        resume_from: str | Path | None = None,
    ) -> dict[str, Any]:
        """Train until epochs complete or early stopping triggers."""
        if resume_from is not None:
            self.load_checkpoint(resume_from, load_optimizer=True)

        self.vram_monitor.reset()
        history_path = self.ckpt_dir / "history.jsonl"
        if self.start_epoch == 1 and history_path.exists():
            history_path.unlink()

        no_improve = 0
        run_t0 = time.perf_counter()

        for epoch in range(self.start_epoch, self.tcfg.epochs + 1):
            ep_t0 = time.perf_counter()
            train_stats = self._run_train_epoch(train_loader)
            optimizer_stepped = bool(train_stats.pop("_optimizer_stepped", 1.0))
            val_stats = self.evaluate_loader(val_loader)
            if self.scheduler is not None and optimizer_stepped:
                self.scheduler.step()

            peak_vram = self.vram_monitor.sample()
            lr_now = float(self.optimizer.param_groups[0]["lr"]) if self.optimizer is not None else 0.0
            ep_sec = time.perf_counter() - ep_t0

            row = {
                "epoch": epoch,
                **train_stats,
                **val_stats,
                "lr": lr_now,
                "epoch_time_s": round(ep_sec, 3),
                "peak_vram_mb": round(peak_vram, 2),
            }
            self.history.append(row)
            with history_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")

            improved = val_stats["val_loss"] < self.best_val_loss - 1e-5
            if improved:
                self.best_val_loss = val_stats["val_loss"]
                self.save_checkpoint(self.ckpt_dir / "best.pt", epoch)
                no_improve = 0
            else:
                no_improve += 1

            self.save_checkpoint(self.ckpt_dir / "last.pt", epoch)
            if no_improve >= self.tcfg.early_stopping_patience:
                break

        total_time = time.perf_counter() - run_t0
        summary = {
            "experiment_name": self.tcfg.experiment_name,
            "device": str(self.device),
            "amp_enabled": self.use_amp,
            "dataset_source": self.cfg.get("dataset", {}).get("source", "unknown"),
            "is_synthetic": bool(self.cfg.get("dataset", {}).get("is_synthetic", False)),
            "model_type": self.cfg.get("model", {}).get("type", "unknown"),
            "seed": self.tcfg.seed,
            "epochs_ran": len(self.history),
            "best_val_loss": self.best_val_loss,
            "final_train_loss": self.history[-1]["train_loss"] if self.history else None,
            "final_val_focal_minade": self.history[-1]["val_focal_minade"] if self.history else None,
            "final_val_focal_minfde": self.history[-1]["val_focal_minfde"] if self.history else None,
            "peak_vram_mb": round(self.vram_monitor.peak_mb, 2),
            "within_vram_budget": self.vram_monitor.peak_mb <= self.tcfg.vram_budget_mb,
            "total_time_s": round(total_time, 3),
            "best_checkpoint": str(self.ckpt_dir / "best.pt"),
        }
        (self.ckpt_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary
