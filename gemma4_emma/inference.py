"""Incremental O(1)-Local + 1-Donor KV-Cached Inference Engine for Gemma 4 Emma.

Provides true autoregressive ``prefill`` + ``decode_step`` + ``generate`` using:
  - 1 full-horizon shared donor global KV buffer (with TurboQuant+ compression)
  - Constant-size O(1) circular ring buffers (``chunk_size``) + sink slots on
    global consumer layers
  - Constant-size O(1) circular ring buffers (``sliding_window``) on native
    sliding-window layers

Works identically on NVIDIA CUDA, Apple Silicon MPS, and CPU.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from .lastkv import (
    EmmaLastKVCausalLM,
    EmmaLastKVConfig,
    _compute_cos_sin_map,
    merge_lse_2way,
    sdpa_with_lse,
)
from .turboquant import TurboQuantConfig


class _RingBufferKV:
    """Fixed-capacity chronological circular KV buffer ``[B, H_kv, cap, D]``."""

    def __init__(self, batch_size: int, num_kv_heads: int, capacity: int, head_dim: int, device: torch.device, dtype: torch.dtype) -> None:
        self.capacity = int(capacity)
        self.k = torch.empty((batch_size, num_kv_heads, self.capacity, head_dim), device=device, dtype=dtype)
        self.v = torch.empty((batch_size, num_kv_heads, self.capacity, head_dim), device=device, dtype=dtype)
        self.total_written = 0

    def append(self, k_new: torch.Tensor, v_new: torch.Tensor) -> None:
        n = k_new.size(2)
        C = self.capacity
        if n >= C:
            tail_k, tail_v = k_new[:, :, -C:, :], v_new[:, :, -C:, :]
            first_pos = self.total_written + n - C
            slot = first_pos % C
            if slot == 0:
                self.k.copy_(tail_k)
                self.v.copy_(tail_v)
            else:
                first_part = C - slot
                self.k[:, :, slot:, :].copy_(tail_k[:, :, :first_part, :])
                self.k[:, :, :slot, :].copy_(tail_k[:, :, first_part:, :])
                self.v[:, :, slot:, :].copy_(tail_v[:, :, :first_part, :])
                self.v[:, :, :slot, :].copy_(tail_v[:, :, first_part:, :])
            self.total_written += n
            return

        slot = self.total_written % C
        end = slot + n
        if end <= C:
            self.k[:, :, slot:end, :].copy_(k_new)
            self.v[:, :, slot:end, :].copy_(v_new)
        else:
            first_part = C - slot
            self.k[:, :, slot:, :].copy_(k_new[:, :, :first_part, :])
            self.k[:, :, : n - first_part, :].copy_(k_new[:, :, first_part:, :])
            self.v[:, :, slot:, :].copy_(v_new[:, :, :first_part, :])
            self.v[:, :, : n - first_part, :].copy_(v_new[:, :, first_part:, :])
        self.total_written += n

    def get_ordered(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return chronological last ``min(total_written, capacity)`` tokens."""
        n = self.total_written
        if n == 0:
            return self.k[:, :, :0, :], self.v[:, :, :0, :]
        if n <= self.capacity:
            return self.k[:, :, :n, :], self.v[:, :, :n, :]
        head = n % self.capacity
        if head == 0:
            return self.k, self.v
        return (
            torch.cat([self.k[:, :, head:, :], self.k[:, :, :head, :]], dim=2),
            torch.cat([self.v[:, :, head:, :], self.v[:, :, :head, :]], dim=2),
        )

    def memory_bytes(self) -> int:
        return (self.k.numel() + self.v.numel()) * self.k.element_size()


class EmmaInferenceCache:
    """Allocated 1-donor + O(1)-ring KV cache for ``EmmaLastKVCausalLM``."""

    def __init__(
        self,
        model: EmmaLastKVCausalLM,
        batch_size: int,
        max_seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.batch_size = int(batch_size)
        self.max_seq_len = int(max_seq_len)
        self.chunk_size = int(model.lastkv_cfg.chunk_size)
        self.sink_tokens = int(model.lastkv_cfg.sink_tokens)
        self.sliding_window = int(model.sliding_window)
        self.donor_layer = int(model.donor_layer)
        self.seq_len = 0

        H_kv, D = model.layer_num_kv_heads[self.donor_layer], model.layer_head_dims[self.donor_layer]
        # 1 full-horizon donor buffer
        self.donor_k = torch.empty((batch_size, H_kv, max_seq_len, D), device=device, dtype=dtype)
        self.donor_v = torch.empty((batch_size, H_kv, max_seq_len, D), device=device, dtype=dtype)

        # Bounded O(1) ring buffers for consumer global layers & non-shared sliding layers
        self.consumer_rings: dict[int, _RingBufferKV] = {
            l: _RingBufferKV(batch_size, model.layer_num_kv_heads[l], self.chunk_size, model.layer_head_dims[l], device, dtype)
            for l in model.consumer_global_layers
        }
        self.consumer_sinks: dict[int, tuple[torch.Tensor, torch.Tensor] | None] = {
            l: None for l in model.consumer_global_layers
        }
        self.sliding_rings: dict[int, _RingBufferKV] = {
            l: _RingBufferKV(batch_size, model.layer_num_kv_heads[l], self.sliding_window, model.layer_head_dims[l], device, dtype)
            for l in model.non_shared_sliding_layers
        }

    def allocated_bytes(self) -> int:
        total = (self.donor_k.numel() + self.donor_v.numel()) * self.donor_k.element_size()
        for r in self.consumer_rings.values():
            total += r.memory_bytes()
        for r in self.sliding_rings.values():
            total += r.memory_bytes()
        return total


@dataclass
class GenerationResult:
    token_ids: torch.Tensor
    prompt_len: int
    generated_tokens: int
    prefill_ms: float
    decode_ms: float
    decode_tps: float
    cache_allocated_mb: float


class EmmaInferenceEngine:
    """Autoregressive inference runner for ``EmmaLastKVCausalLM``."""

    def __init__(self, model: EmmaLastKVCausalLM) -> None:
        self.model = model
        self.model.eval()

    @torch.no_grad()
    def _step_layers(
        self,
        input_ids: torch.Tensor,
        cache: EmmaInferenceCache,
    ) -> torch.Tensor:
        """Process ``[B, S_new]`` tokens incrementally and update ``cache`` in-place."""
        m = self.model
        B, S_new = input_ids.shape
        start_pos = cache.seq_len
        end_pos = start_pos + S_new
        if end_pos > cache.max_seq_len:
            raise ValueError(f"Sequence length {end_pos} exceeds cache.max_seq_len={cache.max_seq_len}")

        hidden = m.backbone.embed_tokens(input_ids)
        per_layer_inputs = m._compute_per_layer_inputs(input_ids, hidden)
        pos_ids = torch.arange(start_pos, end_pos, device=input_ids.device, dtype=torch.long).unsqueeze(0).expand(B, S_new)
        cos_sin_map = _compute_cos_sin_map(
            getattr(m.backbone, "rotary_emb", None), hidden, pos_ids, m.layer_types, m.layer_head_dims, m.rope_theta
        )

        C = cache.chunk_size
        sink = cache.sink_tokens
        q_abs = torch.arange(start_pos, end_pos, device=input_ids.device).unsqueeze(1)  # [S_new, 1]
        shared_sliding_win: tuple[torch.Tensor, torch.Tensor, int] | None = None

        for l_idx, layer in enumerate(m.backbone.layers):
            lt = m.layer_types[l_idx]
            cos, sin = cos_sin_map[lt]
            hd = m.layer_head_dims[l_idx]
            n_kv = m.layer_num_kv_heads[l_idx]
            scale = m.layer_softmax_scales[l_idx]

            norm_h = layer.input_layernorm(hidden)

            if m.layer_is_kv_shared[l_idx]:
                q = m._project_q(layer.self_attn, norm_h, cos, sin, hd)
                if l_idx in m.sliding_set:
                    k_win, v_win, s_prev = shared_sliding_win
                    k_pos = torch.arange(start_pos - s_prev, end_pos, device=q.device).unsqueeze(0)
                    mask = (k_pos <= q_abs) & ((q_abs - k_pos) < m.sliding_window)
                    attn_out, _ = sdpa_with_lse(
                        q, k_win, v_win, attn_mask=mask, is_causal=False, softmax_scale=scale, softcap=m.softcap
                    )
                else:
                    k_don = cache.donor_k[:, :, :end_pos, :]
                    v_don = cache.donor_v[:, :, :end_pos, :]
                    attn_out, _ = sdpa_with_lse(
                        q, k_don, v_don, is_causal=(S_new > 1), softmax_scale=scale, softcap=m.softcap
                    )
            else:
                q, k_curr, v_curr = m._project_qkv(layer.self_attn, norm_h, cos, sin, hd, n_kv)

                if l_idx == m.donor_layer:
                    # Attend against committed quantized donor history + current chunk/token
                    if start_pos > 0:
                        k_all = torch.cat([cache.donor_k[:, :, :start_pos, :], k_curr], dim=2)
                        v_all = torch.cat([cache.donor_v[:, :, :start_pos, :], v_curr], dim=2)
                    else:
                        k_all, v_all = k_curr, v_curr
                    attn_out, _ = sdpa_with_lse(
                        q, k_all, v_all, is_causal=(S_new > 1), softmax_scale=scale, softcap=m.softcap
                    )
                    # Commit TurboQuant-quantized donor K/V into the 1 shared buffer
                    kq, vq = m.donor_quantizer(k_curr, v_curr)
                    cache.donor_k[:, :, start_pos:end_pos, :].copy_(kq)
                    cache.donor_v[:, :, start_pos:end_pos, :].copy_(vq)

                elif l_idx in m.sliding_set:
                    ring = cache.sliding_rings[l_idx]
                    k_prev, v_prev = ring.get_ordered()
                    k_win = torch.cat([k_prev, k_curr], dim=2) if k_prev.size(2) > 0 else k_curr
                    v_win = torch.cat([v_prev, v_curr], dim=2) if v_prev.size(2) > 0 else v_curr
                    s_prev = k_prev.size(2)
                    k_pos = torch.arange(start_pos - s_prev, end_pos, device=q.device).unsqueeze(0)
                    mask = (k_pos <= q_abs) & ((q_abs - k_pos) < m.sliding_window)
                    attn_out, _ = sdpa_with_lse(
                        q, k_win, v_win, attn_mask=mask, is_causal=False, softmax_scale=scale, softcap=m.softcap
                    )
                    if m.layer_store_kv[l_idx]:
                        shared_sliding_win = (k_win, v_win, s_prev)
                    ring.append(k_curr, v_curr)

                else:
                    # Global consumer layer: bounded local ring + sink + 1-donor global history
                    ring = cache.consumer_rings[l_idx]
                    adapter = m.lastkv_adapters[str(l_idx)]
                    k_prev, v_prev = ring.get_ordered()
                    k_loc = torch.cat([k_prev, k_curr], dim=2) if k_prev.size(2) > 0 else k_curr
                    v_loc = torch.cat([v_prev, v_curr], dim=2) if v_prev.size(2) > 0 else v_curr
                    s_prev = k_prev.size(2)
                    loc_start = start_pos - s_prev
                    k_loc_pos = torch.arange(loc_start, end_pos, device=q.device).unsqueeze(0)
                    own_mask = (k_loc_pos <= q_abs) & ((q_abs - k_loc_pos) < C)

                    # Prepend pinned sink tokens once local window has moved past them
                    if sink > 0 and cache.consumer_sinks[l_idx] is not None and loc_start > 0:
                        sk, sv = cache.consumer_sinks[l_idx]
                        s_valid = min(sk.size(2), loc_start)
                        if s_valid > 0:
                            k_loc = torch.cat([sk[:, :, :s_valid, :], k_loc], dim=2)
                            v_loc = torch.cat([sv[:, :, :s_valid, :], v_loc], dim=2)
                            sink_m = torch.ones((S_new, s_valid), device=q.device, dtype=torch.bool)
                            own_mask = torch.cat([sink_m, own_mask], dim=1)

                    o_own, lse_own = sdpa_with_lse(
                        q, k_loc, v_loc, attn_mask=own_mask, is_causal=False,
                        softmax_scale=scale, softcap=m.softcap,
                    )

                    # Available donor tokens strictly older than C:
                    # If consumer < donor, donor only holds tokens up to start_pos; if consumer > donor, up to end_pos.
                    don_avail = end_pos if l_idx > m.donor_layer else start_pos
                    if don_avail > sink and (end_pos - 1) - C >= sink:
                        k_don = cache.donor_k[:, :, :don_avail, :]
                        v_don = cache.donor_v[:, :, :don_avail, :]
                        d_pos = torch.arange(don_avail, device=q.device).unsqueeze(0)
                        don_mask = (d_pos >= sink) & (d_pos <= q_abs - C)
                        if don_mask.any():
                            o_don, lse_don = sdpa_with_lse(
                                adapter.project_query(q), k_don, v_don, attn_mask=don_mask, is_causal=False,
                                softmax_scale=scale, softcap=m.softcap,
                            )
                            attn_out, _ = merge_lse_2way(adapter.project_donor_output(o_don), lse_don, o_own, lse_own)
                        else:
                            attn_out = o_own
                    else:
                        attn_out = o_own

                    # Record sink tokens from the very beginning of the sequence
                    if sink > 0 and start_pos < sink:
                        s_need = min(sink - start_pos, S_new)
                        sk_new, sv_new = k_curr[:, :, :s_need, :].clone(), v_curr[:, :, :s_need, :].clone()
                        if cache.consumer_sinks[l_idx] is None:
                            cache.consumer_sinks[l_idx] = (sk_new, sv_new)
                        else:
                            sk_old, sv_old = cache.consumer_sinks[l_idx]
                            cache.consumer_sinks[l_idx] = (torch.cat([sk_old, sk_new], dim=2), torch.cat([sv_old, sv_new], dim=2))
                    ring.append(k_curr, v_curr)

            pli = per_layer_inputs[:, :, l_idx, :] if per_layer_inputs is not None else None
            hidden = m._finish_decoder_layer(layer, hidden, attn_out, pli)

        cache.seq_len = end_pos
        hidden = m.backbone.norm(hidden)
        return m._apply_lm_head(hidden)

    @torch.no_grad()
    def prefill(self, input_ids: torch.Tensor, cache: EmmaInferenceCache) -> torch.Tensor:
        """Chunked prefill aligned to ``cache.chunk_size`` so donor KV populates causally."""
        C = cache.chunk_size
        S = input_ids.size(1)
        last_logits = None
        for s in range(0, S, C):
            e = min(s + C, S)
            last_logits = self._step_layers(input_ids[:, s:e], cache)
        return last_logits[:, -1:, :]

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        top_p: float = 0.95,
        eos_token_id: int | None = None,
    ) -> GenerationResult:
        """Run chunked prefill + O(1) incremental decode with 1-layer shared donor KV."""
        B, S = input_ids.shape
        device = input_ids.device
        dtype = next(self.model.base_model.parameters()).dtype
        cache = EmmaInferenceCache(self.model, B, S + max_new_tokens, device=device, dtype=dtype)

        t0 = time.perf_counter()
        logits = self.prefill(input_ids, cache)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elif device.type == "mps":
            torch.mps.synchronize()
        prefill_ms = (time.perf_counter() - t0) * 1000.0

        generated: list[torch.Tensor] = []
        t1 = time.perf_counter()
        for _ in range(max_new_tokens):
            next_tok = _sample_next_token(logits[:, -1, :], temperature=temperature, top_p=top_p)
            generated.append(next_tok)
            if eos_token_id is not None and B == 1 and int(next_tok.item()) == eos_token_id:
                break
            logits = self._step_layers(next_tok, cache)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elif device.type == "mps":
            torch.mps.synchronize()
        decode_ms = (time.perf_counter() - t1) * 1000.0

        n_gen = len(generated)
        all_ids = torch.cat([input_ids] + generated, dim=1) if generated else input_ids
        return GenerationResult(
            token_ids=all_ids,
            prompt_len=S,
            generated_tokens=n_gen,
            prefill_ms=round(prefill_ms, 2),
            decode_ms=round(decode_ms, 2),
            decode_tps=round(n_gen / max(decode_ms / 1000.0, 1e-6), 2),
            cache_allocated_mb=round(cache.allocated_bytes() / (1024**2), 3),
        )


def _sample_next_token(logits: torch.Tensor, temperature: float = 0.0, top_p: float = 0.95) -> torch.Tensor:
    if temperature <= 0.0:
        return logits.argmax(dim=-1, keepdim=True)
    probs = F.softmax(logits.float() / temperature, dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
        cdf = torch.cumsum(sorted_probs, dim=-1)
        mask = (cdf - sorted_probs) > top_p
        sorted_probs = sorted_probs.masked_fill(mask, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        sampled = torch.multinomial(sorted_probs, num_samples=1)
        return sorted_idx.gather(-1, sampled)
    return torch.multinomial(probs, num_samples=1)


def load_emma_bundle(
    bundle_dir: str | Path,
    base_model: torch.nn.Module | None = None,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> EmmaLastKVCausalLM:
    """Reload an exported ``gemma4-emma`` edge bundle (backbone + ``lastkv_alphas.safetensors``)."""
    bundle = Path(bundle_dir)
    meta = json.loads((bundle / "lastkv_config.json").read_text())
    tq_raw = meta.get("turboquant", {})
    lkv_cfg = EmmaLastKVConfig(
        enabled=True,
        chunk_size=int(meta["chunk_size"]),
        sink_tokens=int(meta.get("sink_tokens", 4)),
        donor_layer_idx=int(meta["donor_layer"]),
        cross_head=bool(meta.get("cross_head", False)),
        turboquant=TurboQuantConfig(
            enabled=bool(tq_raw.get("enabled", True)),
            k_bits=int(tq_raw.get("k_bits", 4)),
            v_bits=int(tq_raw.get("v_bits", 3)),
            use_hadamard=bool(tq_raw.get("use_hadamard", True)),
        ),
    )
    if base_model is None:
        from transformers import AutoModelForCausalLM

        base_model = AutoModelForCausalLM.from_pretrained(str(bundle), torch_dtype=dtype).to(device)
    else:
        pt_path = bundle / "model.pt"
        if pt_path.exists():
            base_model.load_state_dict(torch.load(pt_path, map_location=device, weights_only=True))
        base_model = base_model.to(device)

    model = EmmaLastKVCausalLM(base_model, lkv_cfg)
    alphas = load_file(str(bundle / "lastkv_alphas.safetensors"))
    with torch.no_grad():
        for l_str, adapter in model.lastkv_adapters.items():
            adapter.m_k.copy_(alphas[f"layer_{l_str}.m_k"].to(device=adapter.m_k.device, dtype=adapter.m_k.dtype))
            adapter.m_v.copy_(alphas[f"layer_{l_str}.m_v"].to(device=adapter.m_v.device, dtype=adapter.m_v.dtype))
    return model
