"""Evaluation helpers: perplexity and Full-KV vs LastKV+TurboQuant+ parity."""

from __future__ import annotations

import math

import torch
from torch.utils.data import DataLoader


@torch.no_grad()
def perplexity(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    force_full_kv: bool = False,
    max_batches: int | None = None,
) -> float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        ids = batch["input_ids"].to(device)
        attn = batch.get("attention_mask")
        attn = attn.to(device) if attn is not None else None
        out = model(input_ids=ids, attention_mask=attn, labels=ids, force_full_kv=force_full_kv)
        n = (int(attn.sum().item()) if attn is not None else ids.numel()) - ids.size(0)
        total_loss += float(out.loss.item()) * max(n, 1)
        total_tokens += max(n, 1)
    return math.exp(total_loss / max(1, total_tokens))


@torch.no_grad()
def compare_fullkv_vs_lastkv(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    max_batches: int | None = None,
) -> dict[str, float]:
    """Compare Full-KV teacher vs triple-compressed LastKV+TurboQuant+ perplexity."""
    full_ppl = perplexity(model, loader, device, force_full_kv=True, max_batches=max_batches)
    lastkv_ppl = perplexity(model, loader, device, force_full_kv=False, max_batches=max_batches)
    return {
        "full_kv_ppl": full_ppl,
        "lastkv_ppl": lastkv_ppl,
        "ppl_delta": lastkv_ppl - full_ppl,
    }
