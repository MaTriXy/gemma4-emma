"""Wanda-style structured MLP pruning for Gemma 4 / decoder transformers."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class PruneStats:
    layer_name: str
    dim_before: int
    dim_after: int


def _find_layers(model: nn.Module) -> nn.ModuleList:
    candidates = [
        getattr(getattr(model, "model", None), "language_model", None),
        getattr(getattr(model, "language_model", None), "model", None),
        getattr(model, "language_model", None),
        getattr(model, "model", None),
        model,
    ]
    for cand in candidates:
        layers = getattr(cand, "layers", None)
        if layers is not None:
            return layers
    raise ValueError("Expected model with `.model.layers`, `.model.language_model.layers`, or `.layers`.")


@torch.no_grad()
def collect_mlp_activation_norms(
    model: nn.Module,
    calib_loader,
    device: torch.device,
    max_batches: int = 16,
) -> dict[int, torch.Tensor]:
    """Collect L2 input activation norms per layer for Wanda structured MLP scoring."""
    model.eval()
    norms: dict[int, torch.Tensor] = {}
    hooks = []

    for idx, layer in enumerate(_find_layers(model)):
        mlp = getattr(layer, "mlp", None)
        if mlp is None or not hasattr(mlp, "up_proj"):
            continue

        def _make_hook(layer_idx: int):
            def _hook(_mod, inp, _out):
                x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                sq = (x * x).sum(dim=0)
                norms[layer_idx] = (norms[layer_idx] + sq) if layer_idx in norms else sq
            return _hook

        hooks.append(mlp.up_proj.register_forward_hook(_make_hook(idx)))

    for i, batch in enumerate(calib_loader):
        if i >= max_batches:
            break
        ids = batch["input_ids"].to(device)
        attn = batch.get("attention_mask")
        model(input_ids=ids, attention_mask=attn.to(device) if attn is not None else None)

    for h in hooks:
        h.remove()

    return {k: v.sqrt().cpu() for k, v in norms.items()}


def _slice_linear(lin: nn.Linear, idx: torch.Tensor, dim: int) -> nn.Linear:
    if dim == 0:
        new = nn.Linear(lin.in_features, idx.numel(), bias=lin.bias is not None, device=lin.weight.device, dtype=lin.weight.dtype)
        new.weight.data.copy_(lin.weight.data.index_select(0, idx.to(lin.weight.device)))
        if lin.bias is not None:
            new.bias.data.copy_(lin.bias.data.index_select(0, idx.to(lin.weight.device)))
        return new
    new = nn.Linear(idx.numel(), lin.out_features, bias=lin.bias is not None, device=lin.weight.device, dtype=lin.weight.dtype)
    new.weight.data.copy_(lin.weight.data.index_select(1, idx.to(lin.weight.device)))
    if lin.bias is not None:
        new.bias.data.copy_(lin.bias.data)
    return new


def prune_decoder_mlps(
    model: nn.Module,
    activation_norms: dict[int, torch.Tensor],
    keep_ratio: float = 0.80,
) -> list[PruneStats]:
    """Physically resize SwiGLU MLP intermediate dimensions to ``keep_ratio``."""
    if not 0.0 < keep_ratio <= 1.0:
        raise ValueError(f"keep_ratio must be in (0, 1], got {keep_ratio}")
    if keep_ratio == 1.0:
        return []

    stats: list[PruneStats] = []
    layers = _find_layers(model)
    base_dim_before: int | None = None
    base_keep: int | None = None

    for idx, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None)
        if mlp is None or idx not in activation_norms:
            continue
        up: nn.Linear = mlp.up_proj
        gate: nn.Linear | None = getattr(mlp, "gate_proj", None)
        down: nn.Linear = mlp.down_proj

        a = activation_norms[idx].to(device=up.weight.device, dtype=torch.float32)
        scores = (up.weight.detach().float().abs() * a.unsqueeze(0)).sum(dim=1)
        if gate is not None:
            scores = scores + (gate.weight.detach().float().abs() * a.unsqueeze(0)).sum(dim=1)

        dim_before = up.out_features
        if base_dim_before is None:
            base_dim_before = dim_before
            raw_keep = max(1, int(round(dim_before * keep_ratio)))
            if dim_before >= 256:
                # Align to 64 for MLX / Metal 4-bit group quantization compatibility
                base_keep = max(64, int(round(raw_keep / 64.0)) * 64)
            else:
                base_keep = raw_keep
        if dim_before == base_dim_before:
            keep = base_keep
        elif dim_before == 2 * base_dim_before:
            # Gemma 4 `use_double_wide_mlp` layers must stay exactly 2x `config.intermediate_size`
            keep = 2 * base_keep
        else:
            raw_keep = max(1, int(round(dim_before * keep_ratio)))
            keep = max(64, int(round(raw_keep / 64.0)) * 64) if dim_before >= 256 else raw_keep

        keep_idx = torch.sort(torch.topk(scores, keep, largest=True).indices).values

        mlp.up_proj = _slice_linear(up, keep_idx, dim=0)
        if gate is not None:
            mlp.gate_proj = _slice_linear(gate, keep_idx, dim=0)
        mlp.down_proj = _slice_linear(down, keep_idx, dim=1)
        stats.append(PruneStats(layer_name=f"layers.{idx}.mlp", dim_before=dim_before, dim_after=keep))

    if stats and hasattr(model, "config"):
        text_cfg = getattr(model.config, "text_config", model.config)
        if hasattr(text_cfg, "intermediate_size"):
            text_cfg.intermediate_size = base_keep
    return stats
