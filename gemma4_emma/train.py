"""Recovery distillation loop for Gemma 4 Emma (CUDA / Apple Silicon MPS / CPU)."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import torch
from torch.utils.data import DataLoader

from .lastkv import DeepChunkKLDistillLoss


@dataclass
class TrainConfig:
    lr_backbone: float = 2e-4
    lr_adapters: float = 5e-4
    weight_decay: float = 0.01
    max_steps: int = 2000
    warmup_steps: int = 100
    grad_accum: int = 1
    grad_clip: float = 1.0
    log_every: int = 25
    save_every: int = 500
    save_final: bool = True
    bf16: bool = True
    kl_weight: float = 1.0
    ce_weight: float = 0.25
    deep_chunk_weight: float = 4.0
    chunk_size: int = 512


def _cosine_lr(step: int, max_steps: int, peak: float, warmup: int) -> float:
    if step < warmup:
        return peak * (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, max_steps - warmup)
    return peak * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def _split_backbone_and_adapters(model: torch.nn.Module) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter]]:
    backbone_params, adapter_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "lastkv_adapters" in name.lower():
            adapter_params.append(p)
        else:
            backbone_params.append(p)
    return backbone_params, adapter_params


def _cycle(loader: Iterable):
    while True:
        for batch in loader:
            yield batch


def train_emma_distill(
    model: torch.nn.Module,
    train_loader: DataLoader,
    cfg: TrainConfig,
    out_dir: Path,
) -> list[dict]:
    """Run same-weight Full-KV -> quantized 1-KV DeepChunk KL + CE recovery."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    use_autocast = cfg.bf16 and device.type in {"cuda", "mps"}
    autocast_dtype = torch.bfloat16 if use_autocast else torch.float32

    backbone_params, adapter_params = _split_backbone_and_adapters(model)
    param_groups = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": cfg.lr_backbone, "weight_decay": cfg.weight_decay, "kind": "backbone"})
    if adapter_params:
        param_groups.append({"params": adapter_params, "lr": cfg.lr_adapters, "weight_decay": 0.0, "kind": "adapters"})
    optimizer = torch.optim.AdamW(param_groups)

    loss_fn = DeepChunkKLDistillLoss(
        kl_weight=cfg.kl_weight,
        ce_weight=cfg.ce_weight,
        chunk_size=cfg.chunk_size,
        deep_chunk_weight=cfg.deep_chunk_weight,
    )

    model.train()
    optimizer.zero_grad(set_to_none=True)
    logs: list[dict] = []
    t0 = time.time()

    for step, batch in enumerate(_cycle(train_loader)):
        if step >= cfg.max_steps:
            break

        for g in optimizer.param_groups:
            peak = cfg.lr_adapters if g["kind"] == "adapters" else cfg.lr_backbone
            g["lr"] = _cosine_lr(step, cfg.max_steps, peak, cfg.warmup_steps)

        ids = batch["input_ids"].to(device)
        labels = batch.get("labels")
        labels = labels.to(device) if labels is not None else ids

        with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=use_autocast):
            with torch.no_grad():
                t_out = model(input_ids=ids, force_full_kv=True)
            s_out = model(input_ids=ids, force_full_kv=False)
            d_out = loss_fn(s_out.logits, t_out.logits, labels=labels)
            loss = d_out["loss"]

        (loss / cfg.grad_accum).backward()

        if (step + 1) % cfg.grad_accum == 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                [p for g in optimizer.param_groups for p in g["params"]], cfg.grad_clip
            )
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            if step % cfg.log_every == 0 or step == cfg.max_steps - 1:
                entry = {
                    "step": step,
                    "loss": float(loss.detach().item()),
                    "kl_loss": float(d_out["kl_loss"].item()),
                    "ce_loss": float(d_out["ce_loss"].item()),
                    "grad_norm": float(grad_norm),
                    "seconds": round(time.time() - t0, 2),
                }
                logs.append(entry)
                print(
                    f"  [distill] step {step + 1}/{cfg.max_steps} | "
                    f"loss={entry['loss']:.4f} kl={entry['kl_loss']:.4f} ce={entry['ce_loss']:.4f} "
                    f"grad={entry['grad_norm']:.2f} ({entry['seconds']:.1f}s)",
                    flush=True,
                )

            if (step + 1) % cfg.save_every == 0:
                _save_ckpt(model, out_dir / "checkpoints" / f"step-{step + 1}")

    if cfg.save_final:
        _save_ckpt(model, out_dir / "checkpoints" / "final")
    (out_dir / "train_log.json").write_text(json.dumps(logs, indent=2) + "\n")
    (out_dir / "train_config.json").write_text(json.dumps(asdict(cfg), indent=2) + "\n")
    return logs


def _save_ckpt(model: torch.nn.Module, ckpt_dir: Path) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    base = getattr(model, "base_model", model)
    if hasattr(base, "save_pretrained"):
        base.save_pretrained(ckpt_dir)
    else:
        torch.save(base.state_dict(), ckpt_dir / "model.pt")
    if hasattr(model, "export_lastkv_adapters"):
        model.export_lastkv_adapters(ckpt_dir)
