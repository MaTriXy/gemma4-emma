"""Gemma-4-Aware LastKV Retrofit + Optional TurboQuant+ Donor QAT (CUDA / MPS / CPU).

Collapses Gemma 4's global-attention layers to a single shared donor global layer
while keeping native sliding-window layers untouched. Each global consumer layer
retains a bounded local window (``chunk_size``) in full precision and reads older
tokens from the quantized shared donor layer via ``DualSubspaceAdapter`` + exact
2-zone online-softmax LSE merge.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .turboquant import TurboQuantConfig, TurboQuantDonorQuantizer


def _expand_kv_heads(num_q_heads: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    num_kv_heads = k.size(1)
    if num_kv_heads != num_q_heads:
        groups = num_q_heads // num_kv_heads
        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)
    return k, v


def sdpa_with_lse(
    q_bhsd: torch.Tensor,
    k_bhsd: torch.Tensor,
    v_bhsd: torch.Tensor,
    *,
    attn_mask: torch.Tensor | None = None,
    is_causal: bool = False,
    softmax_scale: float | None = None,
    softcap: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact differentiable SDPA returning ``(out [B,H,Sq,D], lse [B,H,Sq] fp32)``."""
    _, H_q, S_q, D = q_bhsd.shape
    scale = (1.0 / math.sqrt(D)) if softmax_scale is None else float(softmax_scale)
    k_exp, v_exp = _expand_kv_heads(H_q, k_bhsd, v_bhsd)

    scores = torch.matmul(q_bhsd.float(), k_exp.float().transpose(-2, -1)) * scale
    if softcap is not None and softcap > 0.0:
        scores = torch.tanh(scores / softcap) * softcap

    if attn_mask is not None:
        m = attn_mask.to(device=q_bhsd.device)
        while m.ndim < 4:
            m = m.unsqueeze(0)
        scores = scores.masked_fill(~m, float("-inf")) if m.dtype == torch.bool else (scores + m.float())
    elif is_causal:
        S_k = k_exp.size(2)
        offset = S_k - S_q
        q_pos = torch.arange(S_q, device=q_bhsd.device).view(S_q, 1) + offset
        k_pos = torch.arange(S_k, device=q_bhsd.device).view(1, S_k)
        scores = scores.masked_fill((k_pos > q_pos).unsqueeze(0).unsqueeze(0), float("-inf"))

    lse = torch.logsumexp(scores, dim=-1)
    valid = torch.isfinite(lse)
    safe_lse = torch.where(valid, lse, torch.zeros_like(lse))
    probs = torch.where(valid.unsqueeze(-1), torch.exp(scores - safe_lse.unsqueeze(-1)), torch.zeros_like(scores))
    out = torch.matmul(probs, v_exp.float()).to(q_bhsd.dtype)
    return out, lse


def merge_lse_2way(
    o1: torch.Tensor,
    lse1: torch.Tensor,
    o2: torch.Tensor,
    lse2: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact differentiable 2-way online-softmax merge in ``[B, H, Sq, D]`` layout."""
    orig_dtype = o1.dtype
    l1, l2 = lse1.float(), lse2.float()
    m = torch.maximum(l1, l2)
    safe_m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    f1, f2 = torch.isfinite(l1), torch.isfinite(l2)
    w1 = torch.where(f1, torch.exp(torch.where(f1, l1 - safe_m, torch.zeros_like(l1))), torch.zeros_like(l1))
    w2 = torch.where(f2, torch.exp(torch.where(f2, l2 - safe_m, torch.zeros_like(l2))), torch.zeros_like(l2))
    denom = w1 + w2
    safe_denom = torch.where(denom > 0, denom, torch.ones_like(denom))
    a1 = (w1 / safe_denom).unsqueeze(-1)
    a2 = (w2 / safe_denom).unsqueeze(-1)
    lse_out = torch.where(denom > 0, safe_m + torch.log(safe_denom), torch.full_like(safe_m, float("-inf")))
    c1 = torch.where((w1 > 0).unsqueeze(-1), a1 * o1.float(), torch.zeros_like(o1, dtype=torch.float32))
    c2 = torch.where((w2 > 0).unsqueeze(-1), a2 * o2.float(), torch.zeros_like(o2, dtype=torch.float32))
    return (c1 + c2).to(orig_dtype), lse_out


class DualSubspaceAdapter(nn.Module):
    """Linear dual subspace adapter ``(M_k, M_v)`` adding 0 extra KV cache bytes."""

    def __init__(self, num_kv_heads: int, num_q_heads: int, head_dim: int, cross_head: bool = False) -> None:
        super().__init__()
        if num_q_heads % num_kv_heads != 0:
            raise ValueError(f"num_q_heads ({num_q_heads}) must be divisible by num_kv_heads ({num_kv_heads})")
        self.num_kv_heads = int(num_kv_heads)
        self.num_q_heads = int(num_q_heads)
        self.num_groups = self.num_q_heads // self.num_kv_heads
        self.head_dim = int(head_dim)
        self.cross_head = bool(cross_head)

        if self.cross_head:
            d_tot = self.num_kv_heads * self.head_dim
            self.m_k = nn.Parameter(torch.eye(d_tot))
            self.m_v = nn.Parameter(torch.eye(d_tot))
        else:
            eye = torch.eye(self.head_dim).unsqueeze(0).expand(self.num_kv_heads, -1, -1).clone()
            self.m_k = nn.Parameter(eye)
            self.m_v = nn.Parameter(eye.clone())

    def project_query(self, q_bhsd: torch.Tensor) -> torch.Tensor:
        B, H_q, Sq, D = q_bhsd.shape
        dtype = q_bhsd.dtype
        if self.cross_head:
            q_flat = (
                q_bhsd.view(B, self.num_kv_heads, self.num_groups, Sq, D)
                .permute(0, 2, 3, 1, 4)
                .reshape(B * self.num_groups * Sq, self.num_kv_heads * D)
            )
            return (
                torch.matmul(q_flat, self.m_k.to(dtype).t())
                .view(B, self.num_groups, Sq, self.num_kv_heads, D)
                .permute(0, 3, 1, 2, 4)
                .reshape(B, H_q, Sq, D)
            )
        q_h = (
            q_bhsd.view(B, self.num_kv_heads, self.num_groups, Sq, D)
            .permute(1, 0, 2, 3, 4)
            .reshape(self.num_kv_heads, B * self.num_groups * Sq, D)
        )
        return (
            torch.bmm(q_h, self.m_k.to(dtype).transpose(-1, -2))
            .view(self.num_kv_heads, B, self.num_groups, Sq, D)
            .permute(1, 0, 2, 3, 4)
            .reshape(B, H_q, Sq, D)
        )

    def project_donor_output(self, o_donor_bhsd: torch.Tensor) -> torch.Tensor:
        B, H_q, Sq, D = o_donor_bhsd.shape
        dtype = o_donor_bhsd.dtype
        if self.cross_head:
            o_flat = (
                o_donor_bhsd.view(B, self.num_kv_heads, self.num_groups, Sq, D)
                .permute(0, 2, 3, 1, 4)
                .reshape(B * self.num_groups * Sq, self.num_kv_heads * D)
            )
            return (
                torch.matmul(o_flat, self.m_v.to(dtype))
                .view(B, self.num_groups, Sq, self.num_kv_heads, D)
                .permute(0, 3, 1, 2, 4)
                .reshape(B, H_q, Sq, D)
            )
        o_h = (
            o_donor_bhsd.view(B, self.num_kv_heads, self.num_groups, Sq, D)
            .permute(1, 0, 2, 3, 4)
            .reshape(self.num_kv_heads, B * self.num_groups * Sq, D)
        )
        return (
            torch.bmm(o_h, self.m_v.to(dtype))
            .view(self.num_kv_heads, B, self.num_groups, Sq, D)
            .permute(1, 0, 2, 3, 4)
            .reshape(B, H_q, Sq, D)
        )

    def export_state(self, prefix: str = "") -> dict[str, torch.Tensor]:
        p = f"{prefix}." if prefix else ""
        return {
            f"{p}m_k": self.m_k.detach().float().cpu().contiguous(),
            f"{p}m_v": self.m_v.detach().float().cpu().contiguous(),
        }


class DeepChunkKLDistillLoss(nn.Module):
    """Position-weighted forward KL + optional CE loss emphasizing deep donor-KV chunks."""

    def __init__(
        self,
        temperature: float = 1.0,
        kl_weight: float = 1.0,
        ce_weight: float = 0.25,
        chunk_size: int = 512,
        deep_chunk_weight: float = 4.0,
        ignore_index: int = -100,
    ) -> None:
        super().__init__()
        self.temperature = float(temperature)
        self.kl_weight = float(kl_weight)
        self.ce_weight = float(ce_weight)
        self.chunk_size = int(chunk_size)
        self.deep_chunk_weight = float(deep_chunk_weight)
        self.ignore_index = int(ignore_index)

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        *,
        labels: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        s_shift = student_logits[..., :-1, :].contiguous()
        t_shift = teacher_logits[..., :-1, :].detach().contiguous()
        B, S, V = s_shift.shape
        device = s_shift.device
        t = self.temperature

        pos = torch.arange(S, device=device, dtype=torch.long).unsqueeze(0).expand(B, S)
        pos_w = torch.where(
            pos >= 2 * self.chunk_size,
            torch.full((B, S), self.deep_chunk_weight, device=device, dtype=torch.float32),
            torch.ones((B, S), device=device, dtype=torch.float32),
        )
        shift_labels = None
        if labels is not None:
            shift_labels = labels[..., 1:].contiguous()
            pos_w = pos_w * (shift_labels != self.ignore_index).float()
        denom = pos_w.sum().clamp_min(1.0)

        s_logp = F.log_softmax(s_shift.float() / t, dim=-1)
        t_logp = F.log_softmax(t_shift.float() / t, dim=-1)
        kl_tok = (t_logp.exp() * (t_logp - s_logp)).sum(dim=-1) * (t * t)
        kl_loss = (kl_tok * pos_w).sum() / denom

        loss = self.kl_weight * kl_loss
        ce_loss = kl_loss.new_zeros(())
        if self.ce_weight > 0.0 and shift_labels is not None:
            ce_tok = F.cross_entropy(
                s_shift.float().reshape(-1, V),
                shift_labels.reshape(-1),
                ignore_index=self.ignore_index,
                reduction="none",
            ).view(B, S)
            ce_loss = (ce_tok * pos_w).sum() / denom
            loss = loss + self.ce_weight * ce_loss

        return {"loss": loss, "kl_loss": kl_loss.detach(), "ce_loss": ce_loss.detach()}


@dataclass
class EmmaLastKVConfig:
    """Configuration for Gemma 4 Emma LastKV + TurboQuant+ retrofit."""

    enabled: bool = True
    chunk_size: int = 512
    sink_tokens: int = 4
    donor_layer_idx: int | None = None
    cross_head: bool = False
    turboquant: TurboQuantConfig = TurboQuantConfig(enabled=True, k_bits=4, v_bits=3, use_hadamard=True)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_global_attention_layers(hf_config: Any, num_layers: int) -> tuple[list[int], list[int]]:
    """Return ``(global_layers, sliding_layers)`` for Gemma 3/4 hybrid or dense CausalLMs."""
    text_cfg = getattr(hf_config, "text_config", hf_config)
    layer_types = getattr(text_cfg, "layer_types", None)
    if layer_types and len(layer_types) == num_layers:
        global_layers = [i for i, lt in enumerate(layer_types) if "sliding" not in str(lt).lower()]
        sliding_layers = [i for i, lt in enumerate(layer_types) if "sliding" in str(lt).lower()]
        if global_layers:
            return global_layers, sliding_layers

    pattern = getattr(text_cfg, "sliding_window_pattern", None)
    if isinstance(pattern, int) and pattern > 1:
        global_layers = [i for i in range(num_layers) if (i + 1) % pattern == 0]
        sliding_layers = [i for i in range(num_layers) if (i + 1) % pattern != 0]
        if global_layers:
            return global_layers, sliding_layers

    return list(range(num_layers)), []


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    d2 = x.shape[-1] // 2
    return torch.cat((-x[..., d2:], x[..., :d2]), dim=-1)


def _apply_rope_single(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    c = cos.unsqueeze(1).to(x.dtype)
    s = sin.unsqueeze(1).to(x.dtype)
    return (x * c) + (_rotate_half(x) * s)


def _apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return _apply_rope_single(q, cos, sin), _apply_rope_single(k, cos, sin)


def _compute_cos_sin(
    rotary_emb: nn.Module | None,
    hidden: torch.Tensor,
    pos_ids: torch.Tensor,
    head_dim: int,
    rope_theta: float,
    layer_type: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if rotary_emb is not None:
        if layer_type is not None:
            try:
                out = rotary_emb(hidden, pos_ids, layer_type)
                if isinstance(out, tuple) and len(out) == 2 and out[0].shape[-1] == head_dim:
                    return out[0], out[1]
            except TypeError:
                pass
            except Exception:
                pass
        try:
            out = rotary_emb(hidden, pos_ids)
            if isinstance(out, tuple) and len(out) == 2 and out[0].shape[-1] == head_dim:
                return out[0], out[1]
        except Exception:
            pass
    inv_freq = 1.0 / (
        float(rope_theta) ** (torch.arange(0, head_dim, 2, device=hidden.device, dtype=torch.float32) / head_dim)
    )
    freqs = torch.einsum("bs,d->bsd", pos_ids.float(), inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(hidden.dtype), emb.sin().to(hidden.dtype)


def _compute_cos_sin_map(
    rotary_emb: nn.Module | None,
    hidden: torch.Tensor,
    pos_ids: torch.Tensor,
    layer_types: list[str],
    layer_head_dims: list[int],
    rope_theta: float,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    result: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for lt, hd in zip(layer_types, layer_head_dims):
        if lt not in result:
            result[lt] = _compute_cos_sin(rotary_emb, hidden, pos_ids, hd, rope_theta, layer_type=lt)
    return result


class _SimpleOutput:
    def __init__(self, logits: torch.Tensor, loss: torch.Tensor | None = None) -> None:
        self.logits = logits
        self.loss = loss


def _resolve_backbone(base_model: nn.Module) -> nn.Module:
    """Locate the text decoder backbone (with ``.layers``) across CausalLM & Multimodal VLMs."""
    candidates = [
        getattr(getattr(base_model, "model", None), "language_model", None),
        getattr(getattr(base_model, "language_model", None), "model", None),
        getattr(base_model, "language_model", None),
        getattr(base_model, "model", None),
        base_model,
    ]
    for cand in candidates:
        if cand is not None and hasattr(cand, "layers"):
            return cand
    raise ValueError("Expected a HuggingFace CausalLM/VLM with `.model.layers` or `.model.language_model.layers`.")


class EmmaLastKVCausalLM(nn.Module):
    """Wraps a HuggingFace CausalLM for Gemma-4-aware LastKV + TurboQuant+ donor QAT."""

    def __init__(self, base_model: nn.Module, lastkv_cfg: EmmaLastKVConfig) -> None:
        super().__init__()
        self.base_model = base_model
        self.lastkv_cfg = lastkv_cfg

        self.backbone = _resolve_backbone(base_model)
        self.lm_head = getattr(base_model, "lm_head", None)
        if self.lm_head is None and hasattr(base_model, "language_model"):
            self.lm_head = getattr(base_model.language_model, "lm_head", None)
        self.config = base_model.config
        text_cfg = getattr(self.config, "text_config", self.config)

        self.num_layers = len(self.backbone.layers)
        self.num_q_heads = int(getattr(text_cfg, "num_attention_heads"))
        self.rope_theta = float(getattr(text_cfg, "rope_theta", 10000.0))
        self.sliding_window = int(getattr(text_cfg, "sliding_window", 512) or 512)
        self.softcap = getattr(text_cfg, "attn_logit_softcapping", None)
        self.final_logit_softcapping = getattr(text_cfg, "final_logit_softcapping", None)
        q_scalar = getattr(text_cfg, "query_pre_attn_scalar", None)

        self.global_layers, self.sliding_layers = detect_global_attention_layers(self.config, self.num_layers)
        self.sliding_set = set(self.sliding_layers)
        raw_layer_types = getattr(text_cfg, "layer_types", None)
        if raw_layer_types and len(raw_layer_types) == self.num_layers:
            self.layer_types = [str(lt) for lt in raw_layer_types]
        else:
            self.layer_types = ["sliding_attention" if i in self.sliding_set else "full_attention" for i in range(self.num_layers)]

        per_layer_cfg = getattr(text_cfg, "per_layer_config", None)
        try:
            fallback_head_dim = int(getattr(text_cfg, "head_dim", None) or (int(text_cfg.hidden_size) // self.num_q_heads))
        except Exception:
            fallback_head_dim = int(text_cfg.hidden_size) // self.num_q_heads
        try:
            fallback_kv_heads = int(getattr(text_cfg, "num_key_value_heads", self.num_q_heads))
        except Exception:
            fallback_kv_heads = self.num_q_heads

        self.layer_is_kv_shared: list[bool] = []
        self.layer_store_kv: list[bool] = []
        self.layer_head_dims: list[int] = []
        self.layer_num_kv_heads: list[int] = []
        self.layer_softmax_scales: list[float] = []

        for i, layer in enumerate(self.backbone.layers):
            attn = layer.self_attn
            is_shared = bool(getattr(attn, "is_kv_shared_layer", False))
            store_kv = bool(getattr(attn, "store_full_length_kv", False))
            self.layer_is_kv_shared.append(is_shared)
            self.layer_store_kv.append(store_kv)

            if hasattr(attn, "head_dim") and attn.head_dim is not None:
                hd = int(attn.head_dim)
            elif per_layer_cfg is not None and i < len(per_layer_cfg):
                hd = int(per_layer_cfg[i].head_dim)
            elif hasattr(attn, "q_proj"):
                hd = int(attn.q_proj.out_features // self.num_q_heads)
            else:
                hd = fallback_head_dim
            self.layer_head_dims.append(hd)

            if hasattr(attn, "k_proj") and attn.k_proj is not None:
                n_kv = int(attn.k_proj.out_features // hd)
            elif per_layer_cfg is not None and i < len(per_layer_cfg):
                n_kv = int(per_layer_cfg[i].num_key_value_heads)
            else:
                n_kv = fallback_kv_heads
            self.layer_num_kv_heads.append(n_kv)

            if hasattr(attn, "scaling") and attn.scaling is not None:
                scale = float(attn.scaling)
            elif q_scalar:
                scale = float(q_scalar) ** -0.5
            else:
                scale = hd ** -0.5
            self.layer_softmax_scales.append(scale)

        self.kv_shared_layers: list[int] = [i for i, flag in enumerate(self.layer_is_kv_shared) if flag]
        self.kv_shared_set: set[int] = set(self.kv_shared_layers)
        self.non_shared_global_layers: list[int] = [l for l in self.global_layers if l not in self.kv_shared_set]
        self.non_shared_sliding_layers: list[int] = [l for l in self.sliding_layers if l not in self.kv_shared_set]

        donor = lastkv_cfg.donor_layer_idx if lastkv_cfg.donor_layer_idx is not None else self.non_shared_global_layers[-1]
        if donor not in self.non_shared_global_layers:
            raise ValueError(f"donor_layer_idx={donor} must be one of non_shared_global_layers={self.non_shared_global_layers}")
        self.donor_layer: int = int(donor)
        self.consumer_global_layers: list[int] = [l for l in self.non_shared_global_layers if l != self.donor_layer]

        self.head_dim: int = self.layer_head_dims[self.donor_layer]
        self.num_kv_heads: int = self.layer_num_kv_heads[self.donor_layer]
        self.softmax_scale: float = self.layer_softmax_scales[self.donor_layer]

        ref_param = next(base_model.parameters())
        self.lastkv_adapters = nn.ModuleDict()
        for l_idx in self.consumer_global_layers:
            self.lastkv_adapters[str(l_idx)] = DualSubspaceAdapter(
                num_kv_heads=self.layer_num_kv_heads[l_idx],
                num_q_heads=self.num_q_heads,
                head_dim=self.layer_head_dims[l_idx],
                cross_head=lastkv_cfg.cross_head,
            ).to(device=ref_param.device, dtype=torch.float32)

        self.donor_quantizer = TurboQuantDonorQuantizer(lastkv_cfg.turboquant).to(device=ref_param.device)

    def _compute_per_layer_inputs(self, input_ids: torch.Tensor, inputs_embeds: torch.Tensor) -> torch.Tensor | None:
        if getattr(self.backbone, "hidden_size_per_layer_input", None):
            pli = self.backbone.get_per_layer_inputs(input_ids, inputs_embeds)
            return self.backbone.project_per_layer_inputs(inputs_embeds, pli)
        return None

    def _project_q(self, attn: nn.Module, hidden: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, head_dim: int) -> torch.Tensor:
        B, S, _ = hidden.shape
        q = attn.q_proj(hidden).view(B, S, self.num_q_heads, head_dim)
        if getattr(attn, "q_norm", None) is not None:
            q = attn.q_norm(q)
        q = q.transpose(1, 2)
        return _apply_rope_single(q, cos, sin)

    def _project_qkv(
        self,
        attn: nn.Module,
        hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        head_dim: int | None = None,
        num_kv_heads: int | None = None,
    ):
        B, S, _ = hidden.shape
        hd = self.head_dim if head_dim is None else head_dim
        n_kv = self.num_kv_heads if num_kv_heads is None else num_kv_heads
        q = attn.q_proj(hidden).view(B, S, self.num_q_heads, hd)
        k_raw = attn.k_proj(hidden).view(B, S, n_kv, hd)
        v_raw = attn.v_proj(hidden).view(B, S, n_kv, hd) if getattr(attn, "v_proj", None) is not None else k_raw
        if getattr(attn, "q_norm", None) is not None:
            q = attn.q_norm(q)
        if getattr(attn, "k_norm", None) is not None:
            k = attn.k_norm(k_raw)
        else:
            k = k_raw
        if getattr(attn, "v_norm", None) is not None:
            v = attn.v_norm(v_raw)
        else:
            v = v_raw
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        q, k = _apply_rope(q, k, cos, sin)
        return q, k, v

    def _finish_decoder_layer(
        self,
        layer: nn.Module,
        hidden: torch.Tensor,
        attn_out: torch.Tensor,
        per_layer_input: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, Hq, S, D = attn_out.shape
        o_in = attn_out.transpose(1, 2).contiguous().view(B, S, Hq * D).to(hidden.dtype)
        o_proj = layer.self_attn.o_proj(o_in)
        if hasattr(layer, "pre_feedforward_layernorm"):
            h = hidden + layer.post_attention_layernorm(o_proj)
            mlp_out = layer.mlp(layer.pre_feedforward_layernorm(h))
            if hasattr(layer, "post_feedforward_layernorm"):
                mlp_out = layer.post_feedforward_layernorm(mlp_out)
            h = h + mlp_out
        else:
            h = hidden + o_proj
            h = h + layer.mlp(layer.post_attention_layernorm(h))

        if getattr(layer, "hidden_size_per_layer_input", None) and per_layer_input is not None:
            res = h
            g = layer.act_fn(layer.per_layer_input_gate(h)) * per_layer_input
            h = res + layer.post_per_layer_input_norm(layer.per_layer_projection(g))

        if hasattr(layer, "layer_scalar"):
            h = h * layer.layer_scalar
        return h

    def _apply_lm_head(self, hidden: torch.Tensor) -> torch.Tensor:
        logits = self.lm_head(hidden) if self.lm_head is not None else hidden
        if self.final_logit_softcapping is not None and self.final_logit_softcapping > 0.0:
            cap = float(self.final_logit_softcapping)
            logits = torch.tanh(logits / cap) * cap
        return logits

    def _forward_full_kv(self, input_ids: torch.Tensor) -> torch.Tensor:
        B, S = input_ids.shape
        hidden = self.backbone.embed_tokens(input_ids)
        per_layer_inputs = self._compute_per_layer_inputs(input_ids, hidden)
        pos_ids = torch.arange(S, device=input_ids.device, dtype=torch.long).unsqueeze(0).expand(B, S)
        cos_sin_map = _compute_cos_sin_map(
            getattr(self.backbone, "rotary_emb", None), hidden, pos_ids, self.layer_types, self.layer_head_dims, self.rope_theta
        )
        q_idx = torch.arange(S, device=input_ids.device).unsqueeze(1)
        k_idx = torch.arange(S, device=input_ids.device).unsqueeze(0)
        sliding_mask = (k_idx <= q_idx) & ((q_idx - k_idx) < self.sliding_window)

        shared_kv: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for l_idx, layer in enumerate(self.backbone.layers):
            lt = self.layer_types[l_idx]
            cos, sin = cos_sin_map[lt]
            hd = self.layer_head_dims[l_idx]
            n_kv = self.layer_num_kv_heads[l_idx]
            scale = self.layer_softmax_scales[l_idx]

            norm_h = layer.input_layernorm(hidden)
            if self.layer_is_kv_shared[l_idx]:
                q = self._project_q(layer.self_attn, norm_h, cos, sin, hd)
                k, v = shared_kv[lt]
            else:
                q, k, v = self._project_qkv(layer.self_attn, norm_h, cos, sin, hd, n_kv)
                if self.layer_store_kv[l_idx]:
                    shared_kv[lt] = (k, v)

            if l_idx in self.sliding_set:
                attn_out, _ = sdpa_with_lse(
                    q, k, v, attn_mask=sliding_mask, is_causal=False,
                    softmax_scale=scale, softcap=self.softcap,
                )
            else:
                attn_out, _ = sdpa_with_lse(
                    q, k, v, is_causal=True, softmax_scale=scale, softcap=self.softcap
                )
            pli = per_layer_inputs[:, :, l_idx, :] if per_layer_inputs is not None else None
            hidden = self._finish_decoder_layer(layer, hidden, attn_out, pli)
        return self.backbone.norm(hidden)

    def _forward_lastkv(self, input_ids: torch.Tensor) -> torch.Tensor:
        B, S = input_ids.shape
        C = self.lastkv_cfg.chunk_size
        sink = self.lastkv_cfg.sink_tokens
        hidden_in = self.backbone.embed_tokens(input_ids)
        per_layer_inputs = self._compute_per_layer_inputs(input_ids, hidden_in)
        pos_ids = torch.arange(S, device=input_ids.device, dtype=torch.long).unsqueeze(0).expand(B, S)
        cos_sin_full = _compute_cos_sin_map(
            getattr(self.backbone, "rotary_emb", None), hidden_in, pos_ids, self.layer_types, self.layer_head_dims, self.rope_theta
        )

        donor_hist: list[tuple[torch.Tensor, torch.Tensor]] = []
        stored_sliding_hist: list[tuple[torch.Tensor, torch.Tensor]] = []
        sliding_prev: dict[int, tuple[torch.Tensor, torch.Tensor] | None] = {l: None for l in self.non_shared_sliding_layers}
        consumer_prev: dict[int, tuple[torch.Tensor, torch.Tensor] | None] = {
            l: None for l in self.consumer_global_layers if l < self.donor_layer
        }
        consumer_sink: dict[int, tuple[torch.Tensor, torch.Tensor] | None] = {
            l: None for l in self.consumer_global_layers if l < self.donor_layer
        }

        chunk_outputs: list[torch.Tensor] = []
        for c_start in range(0, S, C):
            c_end = min(c_start + C, S)
            q_len = c_end - c_start
            h_chunk = hidden_in[:, c_start:c_end, :]

            for l_idx in range(self.donor_layer + 1):
                layer = self.backbone.layers[l_idx]
                lt = self.layer_types[l_idx]
                cos_c = cos_sin_full[lt][0][:, c_start:c_end, :]
                sin_c = cos_sin_full[lt][1][:, c_start:c_end, :]
                hd = self.layer_head_dims[l_idx]
                n_kv = self.layer_num_kv_heads[l_idx]
                scale = self.layer_softmax_scales[l_idx]

                norm_h = layer.input_layernorm(h_chunk)
                q, k_curr, v_curr = self._project_qkv(layer.self_attn, norm_h, cos_c, sin_c, hd, n_kv)

                if l_idx == self.donor_layer:
                    if donor_hist:
                        k_all = torch.cat([torch.cat([x[0] for x in donor_hist], dim=2), k_curr], dim=2)
                        v_all = torch.cat([torch.cat([x[1] for x in donor_hist], dim=2), v_curr], dim=2)
                    else:
                        k_all, v_all = k_curr, v_curr
                    attn_out, _ = sdpa_with_lse(
                        q, k_all, v_all, is_causal=True, softmax_scale=scale, softcap=self.softcap
                    )
                    donor_hist.append(self.donor_quantizer(k_curr, v_curr))

                elif l_idx in self.sliding_set:
                    prev = sliding_prev[l_idx]
                    if prev is not None:
                        k_win = torch.cat([prev[0], k_curr], dim=2)
                        v_win = torch.cat([prev[1], v_curr], dim=2)
                        s_prev = prev[0].shape[2]
                        q_p = torch.arange(q_len, device=q.device).unsqueeze(1) + s_prev
                        k_p = torch.arange(s_prev + q_len, device=q.device).unsqueeze(0)
                        mask = (k_p <= q_p) & ((q_p - k_p) < self.sliding_window)
                        attn_out, _ = sdpa_with_lse(
                            q, k_win, v_win, attn_mask=mask, is_causal=False,
                            softmax_scale=scale, softcap=self.softcap,
                        )
                    else:
                        q_p = torch.arange(q_len, device=q.device).unsqueeze(1)
                        k_p = torch.arange(q_len, device=q.device).unsqueeze(0)
                        mask = (k_p <= q_p) & ((q_p - k_p) < self.sliding_window)
                        attn_out, _ = sdpa_with_lse(
                            q, k_curr, v_curr, attn_mask=mask, is_causal=False,
                            softmax_scale=scale, softcap=self.softcap,
                        )
                    k_keep = torch.cat([prev[0], k_curr], dim=2) if prev is not None else k_curr
                    v_keep = torch.cat([prev[1], v_curr], dim=2) if prev is not None else v_curr
                    sliding_prev[l_idx] = (k_keep[:, :, -self.sliding_window :, :], v_keep[:, :, -self.sliding_window :, :])
                    if self.layer_store_kv[l_idx]:
                        stored_sliding_hist.append((k_curr, v_curr))

                else:
                    prev = consumer_prev[l_idx]
                    adapter = self.lastkv_adapters[str(l_idx)]
                    if prev is None:
                        attn_out, _ = sdpa_with_lse(
                            q, k_curr, v_curr, is_causal=True, softmax_scale=scale, softcap=self.softcap
                        )
                    else:
                        k_loc = torch.cat([prev[0], k_curr], dim=2)
                        v_loc = torch.cat([prev[1], v_curr], dim=2)
                        s_prev = prev[0].shape[2]
                        q_p = torch.arange(q_len, device=q.device).unsqueeze(1) + s_prev
                        k_p = torch.arange(s_prev + q_len, device=q.device).unsqueeze(0)
                        own_mask = (k_p <= q_p) & ((q_p - k_p) < C)

                        k_don = torch.cat([x[0] for x in donor_hist], dim=2)
                        v_don = torch.cat([x[1] for x in donor_hist], dim=2)
                        q_abs = torch.arange(c_start, c_end, device=q.device).unsqueeze(1)
                        d_abs = torch.arange(k_don.shape[2], device=q.device).unsqueeze(0)
                        don_mask = (d_abs >= sink) & (d_abs <= q_abs - C)

                        prev_start = c_start - s_prev
                        if sink > 0 and consumer_sink[l_idx] is not None and prev_start > 0:
                            sk, sv = consumer_sink[l_idx]
                            s_valid = min(sk.shape[2], prev_start)
                            k_loc = torch.cat([sk[:, :, :s_valid, :], k_loc], dim=2)
                            v_loc = torch.cat([sv[:, :, :s_valid, :], v_loc], dim=2)
                            own_mask = torch.cat([torch.ones((q_len, s_valid), device=q.device, dtype=torch.bool), own_mask], dim=1)

                        o_own, lse_own = sdpa_with_lse(
                            q, k_loc, v_loc, attn_mask=own_mask, is_causal=False,
                            softmax_scale=scale, softcap=self.softcap,
                        )
                        if don_mask.any():
                            o_don, lse_don = sdpa_with_lse(
                                adapter.project_query(q), k_don, v_don, attn_mask=don_mask, is_causal=False,
                                softmax_scale=scale, softcap=self.softcap,
                            )
                            attn_out, _ = merge_lse_2way(adapter.project_donor_output(o_don), lse_don, o_own, lse_own)
                        else:
                            attn_out = o_own

                    if sink > 0 and consumer_sink[l_idx] is None:
                        s_take = min(sink, k_curr.shape[2])
                        consumer_sink[l_idx] = (k_curr[:, :, :s_take, :], v_curr[:, :, :s_take, :])
                    consumer_prev[l_idx] = (k_curr, v_curr)

                pli_c = per_layer_inputs[:, c_start:c_end, l_idx, :] if per_layer_inputs is not None else None
                h_chunk = self._finish_decoder_layer(layer, h_chunk, attn_out, pli_c)
            chunk_outputs.append(h_chunk)

        hidden = torch.cat(chunk_outputs, dim=1)

        if self.donor_layer < self.num_layers - 1:
            k_don_full = torch.cat([x[0] for x in donor_hist], dim=2)
            v_don_full = torch.cat([x[1] for x in donor_hist], dim=2)
            k_slide_shared = torch.cat([x[0] for x in stored_sliding_hist], dim=2) if stored_sliding_hist else None
            v_slide_shared = torch.cat([x[1] for x in stored_sliding_hist], dim=2) if stored_sliding_hist else None
            q_idx = torch.arange(S, device=hidden.device).unsqueeze(1)
            k_idx = torch.arange(S, device=hidden.device).unsqueeze(0)
            sliding_mask = (k_idx <= q_idx) & ((q_idx - k_idx) < self.sliding_window)
            own_mask = ((k_idx <= q_idx) & ((q_idx - k_idx) < C)) | ((k_idx < sink) & (k_idx <= q_idx))
            don_mask = (k_idx >= sink) & (k_idx <= q_idx - C)

            for l_idx in range(self.donor_layer + 1, self.num_layers):
                layer = self.backbone.layers[l_idx]
                lt = self.layer_types[l_idx]
                cos_f, sin_f = cos_sin_full[lt]
                hd = self.layer_head_dims[l_idx]
                n_kv = self.layer_num_kv_heads[l_idx]
                scale = self.layer_softmax_scales[l_idx]

                norm_h = layer.input_layernorm(hidden)
                if self.layer_is_kv_shared[l_idx]:
                    q = self._project_q(layer.self_attn, norm_h, cos_f, sin_f, hd)
                    if l_idx in self.sliding_set:
                        attn_out, _ = sdpa_with_lse(
                            q, k_slide_shared, v_slide_shared, attn_mask=sliding_mask, is_causal=False,
                            softmax_scale=scale, softcap=self.softcap,
                        )
                    else:
                        attn_out, _ = sdpa_with_lse(
                            q, k_don_full, v_don_full, is_causal=True,
                            softmax_scale=scale, softcap=self.softcap,
                        )
                else:
                    q, k_own, v_own = self._project_qkv(layer.self_attn, norm_h, cos_f, sin_f, hd, n_kv)
                    if l_idx in self.sliding_set:
                        attn_out, _ = sdpa_with_lse(
                            q, k_own, v_own, attn_mask=sliding_mask, is_causal=False,
                            softmax_scale=scale, softcap=self.softcap,
                        )
                        if self.layer_store_kv[l_idx]:
                            k_slide_shared, v_slide_shared = k_own, v_own
                    else:
                        adapter = self.lastkv_adapters[str(l_idx)]
                        o_own, lse_own = sdpa_with_lse(
                            q, k_own, v_own, attn_mask=own_mask, is_causal=False,
                            softmax_scale=scale, softcap=self.softcap,
                        )
                        if don_mask.any():
                            o_don, lse_don = sdpa_with_lse(
                                adapter.project_query(q), k_don_full, v_don_full, attn_mask=don_mask, is_causal=False,
                                softmax_scale=scale, softcap=self.softcap,
                            )
                            attn_out, _ = merge_lse_2way(adapter.project_donor_output(o_don), lse_don, o_own, lse_own)
                        else:
                            attn_out = o_own
                pli = per_layer_inputs[:, :, l_idx, :] if per_layer_inputs is not None else None
                hidden = self._finish_decoder_layer(layer, hidden, attn_out, pli)

        return self.backbone.norm(hidden)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        *,
        force_full_kv: bool = False,
    ) -> _SimpleOutput:
        del attention_mask
        hidden = self._forward_full_kv(input_ids) if force_full_kv else self._forward_lastkv(input_ids)
        logits = self._apply_lm_head(hidden)
        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), ignore_index=-100)
        return _SimpleOutput(logits=logits, loss=loss)

    def kv_memory_report(self, seq_len: int) -> dict[str, float | int]:
        def _per_tok_bf16(l_idx: int) -> int:
            return 2 * self.layer_num_kv_heads[l_idx] * self.layer_head_dims[l_idx] * 2

        s_slide = min(seq_len, self.sliding_window)
        s_local = min(seq_len, self.lastkv_cfg.chunk_size + self.lastkv_cfg.sink_tokens)

        global_full_bytes = sum(seq_len * _per_tok_bf16(l) for l in self.non_shared_global_layers)
        sliding_bytes = sum(s_slide * _per_tok_bf16(l) for l in self.non_shared_sliding_layers)
        full_kv_bytes = global_full_bytes + sliding_bytes

        donor_bf16_bytes = seq_len * _per_tok_bf16(self.donor_layer)
        consumer_local_bytes = sum(s_local * _per_tok_bf16(l) for l in self.consumer_global_layers)

        lastkv_bf16_bytes = donor_bf16_bytes + consumer_local_bytes + sliding_bytes
        tq_ratio = self.lastkv_cfg.turboquant.compression_ratio_vs_bf16()
        lastkv_tq_bytes = (donor_bf16_bytes / tq_ratio) + consumer_local_bytes + sliding_bytes
        return {
            "seq_len": int(seq_len),
            "num_layers": self.num_layers,
            "num_global_layers": len(self.non_shared_global_layers),
            "num_sliding_layers": len(self.non_shared_sliding_layers),
            "num_kv_shared_layers": len(self.kv_shared_layers),
            "donor_layer": self.donor_layer,
            "full_kv_mb": round(full_kv_bytes / (1024**2), 3),
            "lastkv_bf16_mb": round(lastkv_bf16_bytes / (1024**2), 3),
            "lastkv_turboquant_mb": round(lastkv_tq_bytes / (1024**2), 3),
            "lastkv_compression_x": round(full_kv_bytes / max(lastkv_bf16_bytes, 1), 2),
            "triple_kv_compression_x": round(full_kv_bytes / max(lastkv_tq_bytes, 1), 2),
        }

    def export_lastkv_adapters(self, out_dir: str | Path) -> Path:
        from safetensors.torch import save_file

        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        tensors: dict[str, torch.Tensor] = {}
        for l_str, adapter in self.lastkv_adapters.items():
            tensors.update(adapter.export_state(prefix=f"layer_{l_str}"))
        alphas_path = out / "lastkv_alphas.safetensors"
        save_file(tensors, str(alphas_path))

        meta = {
            "donor_layer": self.donor_layer,
            "global_layers": self.global_layers,
            "sliding_layers": self.sliding_layers,
            "consumer_global_layers": self.consumer_global_layers,
            "num_q_heads": self.num_q_heads,
            "num_kv_heads": self.num_kv_heads,
            "head_dim": self.head_dim,
            **self.lastkv_cfg.to_dict(),
        }
        (out / "lastkv_config.json").write_text(json.dumps(meta, indent=2) + "\n")
        return alphas_path


def retrofit_emma_lastkv(base_model: nn.Module, lastkv_cfg: EmmaLastKVConfig | None = None) -> EmmaLastKVCausalLM:
    return EmmaLastKVCausalLM(base_model, lastkv_cfg or EmmaLastKVConfig())
