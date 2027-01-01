"""Real Apple Silicon MLX Runtime for Gemma 4 Emma (Packed Donor KV + DualSubspaceAdapter).

Executes the full Gemma 4 Emma memory-compression stack natively in Apple Metal (MLX):
  1. ``mlx_fwht_last_dim`` / ``mlx_fwht_fast``: Orthonormal Fast Walsh-Hadamard
     rotation in MLX (with cached Hadamard matrix matmul for fast power-of-2 dims).
  2. ``EmmaMLXPackedDonorCache``: Physically stores the 1 shared donor layer's
     K/V as **packed 4-bit / 3-bit MLX quantized uint32 tensors** (``mx.quantize``
     after WHT rotation) in pre-allocated contiguous growing Metal slabs.
  3. ``EmmaMLXLocalRingCache``: Pre-allocated in-place circular local window
     (``chunk_size``) + pinned ``sink_tokens`` for global consumer layers with
     zero per-token ``mx.concatenate`` allocations during decode.
  4. Q-side / O-side Orthonormal WHT Folding + ``mx.quantized_matmul``:
     Rotates only the query (or pre-folds WHT into ``MLXDualSubspaceAdapter``)
     and computes scores and value sums directly against packed quantized donor
     ``K_rot`` / ``V_rot`` without ever dequantizing or un-rotating the donor history.
  5. ``patch_mlx_gemma4_emma``: Hooks the donor layer, consumer global layers,
     and KV-shared upper global layers of an ``mlx_lm``-loaded Gemma 4 model so
     ``generate_emma_mlx`` runs fast Emma attention and reports real Metal KV
     bytes and peak memory.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

_HADAMARD_CACHE: dict[tuple[int, Any], Any] = {}
_COMPILED_HELPERS: dict[str, Any] = {}


def _require_mlx():
    try:
        import mlx.core as mx
        import mlx.nn as nn
    except ImportError as exc:
        raise RuntimeError(
            "Apple Silicon MLX backend requires `mlx` and `mlx-lm` on macOS Apple Silicon: "
            "pip install mlx mlx-lm"
        ) from exc
    return mx, nn


# =============================================================================
# 1. Native MLX Walsh-Hadamard Rotation & Exact 2-Way LSE Attention Merge
# =============================================================================


def mlx_fwht_last_dim(x):
    """Orthonormal Fast Walsh-Hadamard Transform along the last dimension in MLX."""
    mx, _ = _require_mlx()
    orig_dim = int(x.shape[-1])
    pad_dim = 1 if orig_dim <= 1 else (1 << (orig_dim - 1).bit_length())
    if pad_dim != orig_dim:
        pad_width = [(0, 0)] * (x.ndim - 1) + [(0, pad_dim - orig_dim)]
        x = mx.pad(x, pad_width)

    orig_shape = x.shape
    h = x.reshape(-1, pad_dim)
    step = 1
    while step < pad_dim:
        h = h.reshape(-1, pad_dim // (2 * step), 2, step)
        a = h[:, :, 0, :]
        b = h[:, :, 1, :]
        h = mx.stack([a + b, a - b], axis=2).reshape(-1, pad_dim)
        step *= 2

    h = (h * (1.0 / math.sqrt(pad_dim))).reshape(orig_shape)
    return h[..., :orig_dim] if pad_dim != orig_dim else h


def _get_hadamard_matrix(dim: int, dtype=None):
    """Return cached orthonormal ``[dim, dim]`` Walsh-Hadamard matrix in ``dtype``."""
    mx, _ = _require_mlx()
    dt = mx.float32 if dtype is None else dtype
    key = (dim, dt)
    mat = _HADAMARD_CACHE.get(key)
    if mat is None:
        base_key = (dim, mx.float32)
        base = _HADAMARD_CACHE.get(base_key)
        if base is None:
            base = mlx_fwht_last_dim(mx.eye(dim, dtype=mx.float32))
            mx.eval(base)
            _HADAMARD_CACHE[base_key] = base
        mat = base if dt == mx.float32 else base.astype(dt)
        if dt != mx.float32:
            mx.eval(mat)
        _HADAMARD_CACHE[key] = mat
    return mat


def mlx_fwht_fast(x):
    """Fast orthonormal WHT along the last dimension.

    For power-of-2 dimensions ``<= 1024`` (e.g. Gemma 4 ``head_dim=512``),
    multiplies by the cached orthonormal Hadamard matrix in a single Metal op
    instead of ``log2(D)`` reshape/stack kernel launches.
    """
    mx, _ = _require_mlx()
    dim = int(x.shape[-1])
    if dim > 1 and (dim & (dim - 1)) == 0 and dim <= 1024:
        h_mat = _get_hadamard_matrix(dim, x.dtype)
        return mx.matmul(x, h_mat)
    return mlx_fwht_last_dim(x)


def _get_compiled_helpers():
    """Lazily build ``@mx.compile`` hot helpers for LSE-SDPA and 2-way LSE merge."""
    if _COMPILED_HELPERS:
        return _COMPILED_HELPERS
    mx, _ = _require_mlx()

    @mx.compile
    def _lse_probs_nomask(scores_f32):
        lse = mx.logsumexp(scores_f32, axis=-1)
        probs = mx.exp(scores_f32 - mx.expand_dims(lse, axis=-1))
        return probs, lse

    @mx.compile
    def _lse_probs_masked(scores_f32, mask_bool):
        masked = mx.where(mask_bool, scores_f32, mx.array(-float("inf"), dtype=mx.float32))
        lse = mx.logsumexp(masked, axis=-1)
        valid = mx.isfinite(lse)
        safe_lse = mx.where(valid, lse, mx.zeros_like(lse))
        probs = mx.where(
            mx.expand_dims(valid, axis=-1),
            mx.exp(masked - mx.expand_dims(safe_lse, axis=-1)),
            mx.zeros_like(masked),
        )
        return probs, lse

    @mx.compile
    def _merge_lse_2way_f32(o1, lse1, o2, lse2):
        l1 = lse1.astype(mx.float32)
        l2 = lse2.astype(mx.float32)
        m = mx.maximum(l1, l2)
        safe_m = mx.where(mx.isfinite(m), m, mx.zeros_like(m))
        f1 = mx.isfinite(l1)
        f2 = mx.isfinite(l2)
        w1 = mx.where(f1, mx.exp(mx.where(f1, l1 - safe_m, mx.zeros_like(l1))), mx.zeros_like(l1))
        w2 = mx.where(f2, mx.exp(mx.where(f2, l2 - safe_m, mx.zeros_like(l2))), mx.zeros_like(l2))
        denom = w1 + w2
        safe_denom = mx.where(denom > 0, denom, mx.ones_like(denom))
        a1 = mx.expand_dims(w1 / safe_denom, axis=-1)
        a2 = mx.expand_dims(w2 / safe_denom, axis=-1)
        lse_out = mx.where(
            denom > 0,
            safe_m + mx.log(safe_denom),
            mx.full(safe_m.shape, -float("inf"), dtype=mx.float32),
        )
        c1 = mx.where(mx.expand_dims(w1 > 0, axis=-1), a1 * o1.astype(mx.float32), mx.zeros_like(o1, dtype=mx.float32))
        c2 = mx.where(mx.expand_dims(w2 > 0, axis=-1), a2 * o2.astype(mx.float32), mx.zeros_like(o2, dtype=mx.float32))
        return c1 + c2, lse_out

    _COMPILED_HELPERS["lse_probs_nomask"] = _lse_probs_nomask
    _COMPILED_HELPERS["lse_probs_masked"] = _lse_probs_masked
    _COMPILED_HELPERS["merge_lse_2way_f32"] = _merge_lse_2way_f32
    return _COMPILED_HELPERS


def mlx_sdpa_with_lse(q_bhsd, k_bhsd, v_bhsd, *, mask=None, scale: float | None = None):
    """Exact SDPA in MLX returning ``(out [B, H, Sq, D], lse [B, H, Sq] fp32)``.

    Avoids ``mx.repeat`` KV duplication for GQA/MQA by folding ``(n_rep, Sq)``
    into the query sequence axis when ``H_q != H_kv``. Keeps Q/K/V matmuls in
    native input dtype while computing softmax and LSE in fp32.
    """
    mx, _ = _require_mlx()
    helpers = _get_compiled_helpers()
    B, H_q, Sq, D = q_bhsd.shape
    H_kv = int(k_bhsd.shape[1])
    Sk = int(k_bhsd.shape[2])
    s = (1.0 / math.sqrt(D)) if scale is None else float(scale)

    dtype = q_bhsd.dtype
    q_in = (q_bhsd * s).astype(dtype) if s != 1.0 else q_bhsd
    k_in = k_bhsd.astype(dtype) if k_bhsd.dtype != dtype else k_bhsd
    v_in = v_bhsd.astype(dtype) if v_bhsd.dtype != dtype else v_bhsd

    if H_kv != H_q:
        n_rep = H_q // H_kv
        q_m = q_in.reshape(B, H_kv, n_rep * Sq, D)
        scores = mx.matmul(q_m, k_in.transpose(0, 1, 3, 2)).reshape(B, H_q, Sq, Sk)
    else:
        scores = mx.matmul(q_in, k_in.transpose(0, 1, 3, 2))

    scores_f32 = scores.astype(mx.float32)
    if mask is None:
        probs, lse = helpers["lse_probs_nomask"](scores_f32)
    else:
        m = mask
        while m.ndim < 4:
            m = mx.expand_dims(m, axis=0)
        probs, lse = helpers["lse_probs_masked"](scores_f32, m)

    probs_in = probs.astype(dtype)
    if H_kv != H_q:
        n_rep = H_q // H_kv
        probs_m = probs_in.reshape(B, H_kv, n_rep * Sq, Sk)
        out = mx.matmul(probs_m, v_in).reshape(B, H_q, Sq, D)
    else:
        out = mx.matmul(probs_in, v_in)
    return out, lse


def mlx_merge_lse_2way(o1, lse1, o2, lse2):
    """Exact 2-way online-softmax LSE merge in MLX (``[B, H, Sq, D]`` + ``[B, H, Sq]``)."""
    helpers = _get_compiled_helpers()
    orig_dtype = o1.dtype
    merged_f32, lse_out = helpers["merge_lse_2way_f32"](o1, lse1, o2, lse2)
    return merged_f32.astype(orig_dtype), lse_out


# =============================================================================
# 2. Physically Packed MLX Donor KV Cache & Bounded Consumer Ring Cache
# =============================================================================


class EmmaMLXPackedDonorCache:
    """Single shared donor KV cache physically packed in MLX Metal memory.

    Applies orthonormal Walsh-Hadamard rotation + ``mx.quantize`` (4-bit K / 3-bit V
    or 4-bit K / 4-bit V with ``group_size=64``) and stores packed tensors in
    pre-allocated contiguous growing slabs (``step_size=1024``) so single-token
    decode performs an in-place slice write with zero per-token concatenation.
    """

    def __init__(
        self,
        k_bits: int = 4,
        v_bits: int = 3,
        group_size: int = 64,
        use_hadamard: bool = True,
        step_size: int = 1024,
    ) -> None:
        self.k_bits = int(k_bits)
        self.v_bits = int(v_bits)
        self.group_size = int(group_size)
        self.use_hadamard = bool(use_hadamard)
        self.step_size = int(step_size)

        self._k_w = None
        self._k_scales = None
        self._k_biases = None
        self._v_w = None
        self._v_scales = None
        self._v_biases = None
        self._capacity: int = 0
        self.seq_len: int = 0
        self._dtype = None

    def reset(self) -> None:
        self._k_w = self._k_scales = self._k_biases = None
        self._v_w = self._v_scales = self._v_biases = None
        self._capacity = 0
        self.seq_len = 0

    @property
    def k_quantized(self) -> bool:
        return self.k_bits in (2, 3, 4, 8)

    @property
    def v_quantized(self) -> bool:
        return self.v_bits in (2, 3, 4, 8)

    def _pack(self, x, bits: int):
        mx, _ = _require_mlx()
        self._dtype = x.dtype
        if bits in (2, 3, 4, 8):
            rot = mlx_fwht_fast(x.astype(mx.float32)) if self.use_hadamard else x.astype(mx.float32)
            return mx.quantize(rot, group_size=self.group_size, bits=bits)
        return (x, None, None)

    def _grow_slab(self, old_arr, new_chunk, new_cap: int):
        mx, _ = _require_mlx()
        B, H, _, last_dim = new_chunk.shape
        buf = mx.zeros((B, H, new_cap, last_dim), dtype=new_chunk.dtype)
        if old_arr is not None and self.seq_len > 0:
            buf[:, :, : self.seq_len, :] = old_arr[:, :, : self.seq_len, :]
        return buf

    def append(self, k_bhsd, v_bhsd) -> None:
        n_new = int(k_bhsd.shape[2])
        if n_new == 0:
            return
        kw, ks, kb = self._pack(k_bhsd, self.k_bits)
        vw, vs, vb = self._pack(v_bhsd, self.v_bits)

        start = self.seq_len
        end = start + n_new
        if end > self._capacity:
            new_cap = ((end + self.step_size - 1) // self.step_size) * self.step_size
            self._k_w = self._grow_slab(self._k_w, kw, new_cap)
            if ks is not None:
                self._k_scales = self._grow_slab(self._k_scales, ks, new_cap)
                self._k_biases = self._grow_slab(self._k_biases, kb, new_cap)
            self._v_w = self._grow_slab(self._v_w, vw, new_cap)
            if vs is not None:
                self._v_scales = self._grow_slab(self._v_scales, vs, new_cap)
                self._v_biases = self._grow_slab(self._v_biases, vb, new_cap)
            self._capacity = new_cap

        self._k_w[:, :, start:end, :] = kw
        if ks is not None:
            self._k_scales[:, :, start:end, :] = ks
            self._k_biases[:, :, start:end, :] = kb
        self._v_w[:, :, start:end, :] = vw
        if vs is not None:
            self._v_scales[:, :, start:end, :] = vs
            self._v_biases[:, :, start:end, :] = vb
        self.seq_len = end

    def get_packed(self, start_pos: int = 0, end_pos: int | None = None):
        """Return zero-copy packed views ``((kw, ks, kb), (vw, vs, vb))`` for ``[start_pos:end_pos]``."""
        if self._k_w is None or self.seq_len == 0:
            return None, None
        end = self.seq_len if end_pos is None else min(int(end_pos), self.seq_len)
        start = max(0, int(start_pos))
        if end <= start:
            return None, None
        sl = slice(start, end)
        k_pack = (
            self._k_w[:, :, sl, :],
            self._k_scales[:, :, sl, :] if self._k_scales is not None else None,
            self._k_biases[:, :, sl, :] if self._k_biases is not None else None,
        )
        v_pack = (
            self._v_w[:, :, sl, :],
            self._v_scales[:, :, sl, :] if self._v_scales is not None else None,
            self._v_biases[:, :, sl, :] if self._v_biases is not None else None,
        )
        return k_pack, v_pack

    def get_dequantized(self, end_pos: int | None = None):
        """Return dequantized ``(K, V)`` up to ``end_pos`` (primarily for parity tests)."""
        mx, _ = _require_mlx()
        k_pack, v_pack = self.get_packed(0, end_pos)
        if k_pack is None:
            return None, None

        def _unpack(pack, bits: int):
            w, s, b = pack
            if s is None:
                return w
            rot = mx.dequantize(w, s, b, group_size=self.group_size, bits=bits)
            out = mlx_fwht_fast(rot) if self.use_hadamard else rot
            return out.astype(self._dtype or mx.bfloat16)

        return _unpack(k_pack, self.k_bits), _unpack(v_pack, self.v_bits)

    def nbytes(self) -> int:
        if self._k_w is None or self.seq_len == 0:
            return 0
        # Exact live bytes occupied by the active packed donor prefix [0:seq_len]
        total = 0
        sl = slice(0, self.seq_len)
        for arr in (self._k_w, self._k_scales, self._k_biases, self._v_w, self._v_scales, self._v_biases):
            if arr is not None:
                total += int(arr[:, :, sl, :].nbytes)
        return total


def mlx_quantized_donor_sdpa_with_lse(
    q_bhsd,
    donor_cache: EmmaMLXPackedDonorCache,
    *,
    start_pos: int = 0,
    end_pos: int | None = None,
    mask=None,
    scale: float | None = None,
    q_already_rotated: bool = False,
    return_rotated_out: bool = False,
    need_lse: bool = True,
):
    """Exact Q-side / O-side WHT-folded quantized SDPA against ``EmmaMLXPackedDonorCache``.

    Never un-rotates the stored donor K/V history:
      - Rotates only ``q`` (or accepts pre-rotated ``q`` from ``MLXDualSubspaceAdapter``).
      - During decode (``Sq == 1``): computes scores and value sums directly against
        packed quantized ``K_rot`` / ``V_rot`` via ``mx.quantized_matmul`` (zero dequantization!).
      - During multi-token prefill (``Sq > 1``): dequantizes ``K_rot`` / ``V_rot`` in rotated
        space (still zero WHT on K/V!) and uses fused ``mx.fast.scaled_dot_product_attention``
        (when ``need_lse=False``) or ``mlx_sdpa_with_lse`` (when ``need_lse=True``) for 5x faster
        compute-bound prefill.
      - Applies ONE inverse WHT to the output vector (unless ``return_rotated_out=True``).
    """
    mx, _ = _require_mlx()
    helpers = _get_compiled_helpers()
    k_pack, v_pack = donor_cache.get_packed(start_pos=start_pos, end_pos=end_pos)
    if k_pack is None:
        return None, None

    if not donor_cache.k_quantized or not donor_cache.v_quantized:
        k_deq, v_deq = donor_cache.get_dequantized(end_pos=end_pos)
        if start_pos > 0:
            k_deq = k_deq[:, :, start_pos:, :]
            v_deq = v_deq[:, :, start_pos:, :]
        if not need_lse:
            out = mx.fast.scaled_dot_product_attention(q_bhsd, k_deq, v_deq, scale=scale or (1.0 / math.sqrt(q_bhsd.shape[-1])), mask=mask)
            return out, None
        return mlx_sdpa_with_lse(q_bhsd, k_deq, v_deq, mask=mask, scale=scale)

    B, H_q, Sq, D = q_bhsd.shape
    H_kv = int(k_pack[0].shape[1])
    Sk = int(k_pack[0].shape[2])
    s = (1.0 / math.sqrt(D)) if scale is None else float(scale)
    gs = donor_cache.group_size

    # Fast compute-bound prefill path (Sq > 1): stay in WHT-rotated space (zero WHT on K/V!)
    # and use Metal fused SDPA / matmul instead of large-M quantized_matmul(transpose=False).
    if Sq > 1:
        dt = q_bhsd.dtype
        q_rot = mlx_fwht_fast(q_bhsd) if (donor_cache.use_hadamard and not q_already_rotated) else q_bhsd
        k_rot = mx.dequantize(*k_pack, group_size=gs, bits=donor_cache.k_bits).astype(dt)
        v_rot = mx.dequantize(*v_pack, group_size=gs, bits=donor_cache.v_bits).astype(dt)
        if not need_lse:
            o_rot = mx.fast.scaled_dot_product_attention(q_rot, k_rot, v_rot, scale=s, mask=mask)
            lse = None
        else:
            o_rot, lse = mlx_sdpa_with_lse(q_rot, k_rot, v_rot, mask=mask, scale=s)
        out = mlx_fwht_fast(o_rot).astype(dt) if (donor_cache.use_hadamard and not return_rotated_out) else o_rot.astype(dt)
        return out, lse

    # Fast memory-bandwidth-bound decode path (Sq == 1): zero dequantization via quantized_matmul!
    q_f32 = q_bhsd.astype(mx.float32)
    if donor_cache.use_hadamard and not q_already_rotated:
        q_rot = mlx_fwht_fast(q_f32)
    else:
        q_rot = q_f32
    if s != 1.0:
        q_rot = q_rot * s

    n_rep = H_q // H_kv
    # Empirical Apple Silicon MLX heuristic:
    # - For Sk <= 4096, merging (n_rep, Sq) into M shares one read of k_pack/v_pack (~1.65x faster).
    # - For Sk > 4096 with Sq == 1, batched qmv across heads parallelizes better (~1.45x faster at 16K).
    use_batched_qmv = n_rep > 1 and Sk > 4096

    if n_rep == 1:
        scores = mx.quantized_matmul(
            q_rot, *k_pack, transpose=True, group_size=gs, bits=donor_cache.k_bits
        )
    elif use_batched_qmv:
        q_g = q_rot.reshape(B, H_kv, n_rep, 1, D)
        kp_g = (
            mx.expand_dims(k_pack[0], axis=-3),
            mx.expand_dims(k_pack[1], axis=-3),
            mx.expand_dims(k_pack[2], axis=-3),
        )
        scores = mx.quantized_matmul(
            q_g, *kp_g, transpose=True, group_size=gs, bits=donor_cache.k_bits
        ).reshape(B, H_q, Sq, Sk)
    else:
        q_m = q_rot.reshape(B, H_kv, n_rep * Sq, D)
        scores = mx.quantized_matmul(
            q_m, *k_pack, transpose=True, group_size=gs, bits=donor_cache.k_bits
        ).reshape(B, H_q, Sq, Sk)

    scores_f32 = scores.astype(mx.float32)
    if not need_lse and mask is None:
        probs = mx.softmax(scores_f32, axis=-1, precise=True)
        lse = None
    elif mask is None:
        probs, lse = helpers["lse_probs_nomask"](scores_f32)
    else:
        m = mask
        while m.ndim < 4:
            m = mx.expand_dims(m, axis=0)
        probs, lse = helpers["lse_probs_masked"](scores_f32, m)

    if n_rep == 1:
        o_rot = mx.quantized_matmul(
            probs, *v_pack, transpose=False, group_size=gs, bits=donor_cache.v_bits
        )
    elif use_batched_qmv:
        p_g = probs.reshape(B, H_kv, n_rep, 1, Sk)
        vp_g = (
            mx.expand_dims(v_pack[0], axis=-3),
            mx.expand_dims(v_pack[1], axis=-3),
            mx.expand_dims(v_pack[2], axis=-3),
        )
        o_rot = mx.quantized_matmul(
            p_g, *vp_g, transpose=False, group_size=gs, bits=donor_cache.v_bits
        ).reshape(B, H_q, Sq, D)
    else:
        p_m = probs.reshape(B, H_kv, n_rep * Sq, Sk)
        o_rot = mx.quantized_matmul(
            p_m, *v_pack, transpose=False, group_size=gs, bits=donor_cache.v_bits
        ).reshape(B, H_q, Sq, D)

    if donor_cache.use_hadamard and not return_rotated_out:
        out = mlx_fwht_fast(o_rot.astype(mx.float32)).astype(q_bhsd.dtype)
    else:
        out = o_rot.astype(q_bhsd.dtype)
    return out, lse


class EmmaMLXLocalRingCache:
    """Pre-allocated in-place circular local window (``chunk_size``) + pinned ``sink_tokens`` in MLX.

    Buffer layout is a single contiguous ``[B, H_kv, sink_tokens + chunk_size, D]`` array:
      - ``[0 : sink_tokens]`` holds the pinned sink tokens from sequence start.
      - ``[sink_tokens : sink_tokens + chunk_size]`` holds the circular ring buffer
        where absolute position ``pos`` maps to ``sink_tokens + (pos % chunk_size)``.

    During single-token decode (``Sq == 1``), updating the cache overwrites a single
    slot in-place with **zero** ``mx.concatenate`` allocations.
    """

    def __init__(self, chunk_size: int = 256, sink_tokens: int = 4) -> None:
        self.chunk_size = int(chunk_size)
        self.sink_tokens = int(sink_tokens)
        self._k_buf = None
        self._v_buf = None
        self.total_written: int = 0

    def reset(self) -> None:
        self._k_buf = None
        self._v_buf = None
        self.total_written = 0

    def _ensure_alloc(self, k_new) -> None:
        if self._k_buf is not None:
            return
        mx, _ = _require_mlx()
        B, H_kv, _, D = k_new.shape
        cap = self.sink_tokens + self.chunk_size
        self._k_buf = mx.zeros((B, H_kv, cap, D), dtype=k_new.dtype)
        self._v_buf = mx.zeros((B, H_kv, cap, D), dtype=k_new.dtype)

    def _write_ring_range(self, k_new, v_new, start_pos: int) -> None:
        n_new = int(k_new.shape[2])
        if n_new == 0:
            return
        # Capture pinned sink tokens
        if self.sink_tokens > 0 and start_pos < self.sink_tokens:
            need = min(self.sink_tokens - start_pos, n_new)
            self._k_buf[:, :, start_pos : start_pos + need, :] = k_new[:, :, :need, :]
            self._v_buf[:, :, start_pos : start_pos + need, :] = v_new[:, :, :need, :]

        # Only the newest min(n_new, chunk_size) tokens survive in the circular ring
        if n_new > self.chunk_size:
            drop = n_new - self.chunk_size
            k_ring_in = k_new[:, :, drop:, :]
            v_ring_in = v_new[:, :, drop:, :]
            ring_start = start_pos + drop
            ring_n = self.chunk_size
        else:
            k_ring_in = k_new
            v_ring_in = v_new
            ring_start = start_pos
            ring_n = n_new

        slot0 = ring_start % self.chunk_size
        first_len = min(ring_n, self.chunk_size - slot0)
        s0 = self.sink_tokens + slot0
        self._k_buf[:, :, s0 : s0 + first_len, :] = k_ring_in[:, :, :first_len, :]
        self._v_buf[:, :, s0 : s0 + first_len, :] = v_ring_in[:, :, :first_len, :]
        rem = ring_n - first_len
        if rem > 0:
            self._k_buf[:, :, self.sink_tokens : self.sink_tokens + rem, :] = k_ring_in[:, :, first_len:, :]
            self._v_buf[:, :, self.sink_tokens : self.sink_tokens + rem, :] = v_ring_in[:, :, first_len:, :]

    def _ordered_ring_view(self):
        """Return chronologically ordered ring tensors (used only for multi-token prefill)."""
        mx, _ = _require_mlx()
        n = min(self.total_written, self.chunk_size)
        if n == 0:
            return None, None
        base = self.sink_tokens
        if self.total_written <= self.chunk_size:
            return self._k_buf[:, :, base : base + n, :], self._v_buf[:, :, base : base + n, :]
        oldest_slot = self.total_written % self.chunk_size
        if oldest_slot == 0:
            return self._k_buf[:, :, base : base + self.chunk_size, :], self._v_buf[:, :, base : base + self.chunk_size, :]
        k_ord = mx.concatenate(
            [
                self._k_buf[:, :, base + oldest_slot : base + self.chunk_size, :],
                self._k_buf[:, :, base : base + oldest_slot, :],
            ],
            axis=2,
        )
        v_ord = mx.concatenate(
            [
                self._v_buf[:, :, base + oldest_slot : base + self.chunk_size, :],
                self._v_buf[:, :, base : base + oldest_slot, :],
            ],
            axis=2,
        )
        return k_ord, v_ord

    def append_decode_1(self, k_new, v_new):
        """Fast O(1) in-place 1-token decode update returning ``(k_view, v_view)`` with zero concat."""
        mx, _ = _require_mlx()
        self._ensure_alloc(k_new)
        pos = self.total_written
        if self.sink_tokens > 0 and pos < self.sink_tokens:
            self._k_buf[:, :, pos : pos + 1, :] = k_new
            self._v_buf[:, :, pos : pos + 1, :] = v_new
        slot = self.sink_tokens + (pos % self.chunk_size)
        self._k_buf[:, :, slot : slot + 1, :] = k_new
        self._v_buf[:, :, slot : slot + 1, :] = v_new
        end_pos = pos + 1
        self.total_written = end_pos

        if end_pos <= self.chunk_size:
            # Contiguous prefix [0..end_pos) sits directly in ring slots [sink_tokens : sink_tokens + end_pos]
            b = self.sink_tokens
            return self._k_buf[:, :, b : b + end_pos, :], self._v_buf[:, :, b : b + end_pos, :]

        loc_start = end_pos - self.chunk_size
        if self.sink_tokens == 0 or loc_start >= self.sink_tokens:
            # Fast steady-state: sink [0:sink_tokens] and ring [sink_tokens:sink_tokens+chunk_size]
            # are completely disjoint and full — return the single pre-allocated buffer directly!
            if self.sink_tokens == 0:
                return self._k_buf, self._v_buf
            return self._k_buf, self._v_buf

        # Tiny transition window (chunk_size < end_pos < chunk_size + sink_tokens):
        # only `loc_start` sink tokens are disjoint from the ring.
        s_valid = loc_start
        b = self.sink_tokens
        k_view = mx.concatenate([self._k_buf[:, :, :s_valid, :], self._k_buf[:, :, b : b + self.chunk_size, :]], axis=2)
        v_view = mx.concatenate([self._v_buf[:, :, :s_valid, :], self._v_buf[:, :, b : b + self.chunk_size, :]], axis=2)
        return k_view, v_view

    def append_and_view(self, k_new, v_new):
        """Multi-token prefill/general update returning chronologically ordered ``(k_cat, v_cat, start_pos)``."""
        mx, _ = _require_mlx()
        self._ensure_alloc(k_new)
        start_pos = self.total_written
        n_new = int(k_new.shape[2])

        if start_pos == 0:
            self._write_ring_range(k_new, v_new, 0)
            self.total_written = n_new
            return k_new, v_new, 0

        k_prev, v_prev = self._ordered_ring_view()
        self._write_ring_range(k_new, v_new, start_pos)
        self.total_written = start_pos + n_new
        k_cat = mx.concatenate([k_prev, k_new], axis=2)
        v_cat = mx.concatenate([v_prev, v_new], axis=2)
        return k_cat, v_cat, start_pos

    def get_sinks(self, max_valid: int):
        if self._k_buf is None or self.sink_tokens <= 0 or max_valid <= 0:
            return None, None
        s_valid = min(self.sink_tokens, self.total_written, int(max_valid))
        if s_valid <= 0:
            return None, None
        return self._k_buf[:, :, :s_valid, :], self._v_buf[:, :, :s_valid, :]

    def nbytes(self) -> int:
        if self._k_buf is None or self.total_written == 0:
            return 0
        # Exact live bytes: active ring tokens + active sink tokens
        ring_n = min(self.total_written, self.chunk_size)
        sink_n = min(self.total_written, self.sink_tokens)
        active = ring_n + sink_n
        return int(self._k_buf[:, :, :active, :].nbytes + self._v_buf[:, :, :active, :].nbytes)


# =============================================================================
# 3. MLX DualSubspaceAdapter & Gemma 4 Attention Patch
# =============================================================================


class MLXDualSubspaceAdapter:
    """Zero-KV-overhead ``(M_k, M_v)`` adapter in Apple Silicon MLX.

    Pre-folds the orthonormal Walsh-Hadamard matrix ``H`` into ``M_k^T @ H`` and
    ``H @ M_v`` so consumer layers perform projection + WHT rotation in a single
    matrix multiply (zero separate FWHT calls on consumer Q and O!).
    """

    def __init__(self, m_k, m_v, num_q_heads: int, num_kv_heads: int, head_dim: int, cross_head: bool = False) -> None:
        self.m_k = m_k
        self.m_v = m_v
        self.num_q_heads = int(num_q_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.num_groups = self.num_q_heads // self.num_kv_heads
        self.head_dim = int(head_dim)
        self.cross_head = bool(cross_head)
        self._mk_t_rot = None
        self._mv_rot = None
        self._mk_t_f32 = None
        self._mv_f32 = None

    def _ensure_rotated_mats(self, use_hadamard: bool):
        mx, _ = _require_mlx()
        if self._mk_t_f32 is None:
            if self.cross_head:
                self._mk_t_f32 = self.m_k.astype(mx.float32).T
                self._mv_f32 = self.m_v.astype(mx.float32)
            else:
                self._mk_t_f32 = self.m_k.astype(mx.float32).transpose(0, 2, 1)
                self._mv_f32 = self.m_v.astype(mx.float32)
            mx.eval(self._mk_t_f32, self._mv_f32)
        if use_hadamard and not self.cross_head and self._mk_t_rot is None:
            if self.head_dim > 1 and (self.head_dim & (self.head_dim - 1)) == 0 and self.head_dim <= 1024:
                H = _get_hadamard_matrix(self.head_dim)
                self._mk_t_rot = mx.matmul(self._mk_t_f32, H)
                self._mv_rot = mx.matmul(H, self._mv_f32)
                mx.eval(self._mk_t_rot, self._mv_rot)

    def project_query(self, q_bhsd):
        mx, _ = _require_mlx()
        B, H_q, Sq, D = q_bhsd.shape
        dtype = q_bhsd.dtype
        if self.cross_head:
            q_flat = (
                q_bhsd.reshape(B, self.num_kv_heads, self.num_groups, Sq, D)
                .transpose(0, 2, 3, 1, 4)
                .reshape(B * self.num_groups * Sq, self.num_kv_heads * D)
            )
            return (
                mx.matmul(q_flat, self.m_k.astype(dtype).T)
                .reshape(B, self.num_groups, Sq, self.num_kv_heads, D)
                .transpose(0, 3, 1, 2, 4)
                .reshape(B, H_q, Sq, D)
            )
        q_h = (
            q_bhsd.reshape(B, self.num_kv_heads, self.num_groups, Sq, D)
            .transpose(1, 0, 2, 3, 4)
            .reshape(self.num_kv_heads, B * self.num_groups * Sq, D)
        )
        mk_t = self.m_k.astype(dtype).transpose(0, 2, 1)
        return (
            mx.matmul(q_h, mk_t)
            .reshape(self.num_kv_heads, B, self.num_groups, Sq, D)
            .transpose(1, 0, 2, 3, 4)
            .reshape(B, H_q, Sq, D)
        )

    def project_query_rotated(self, q_bhsd, *, use_hadamard: bool = True):
        """Fused ``WHT(Q @ M_k^T) = Q @ (M_k^T @ H)`` returning fp32 rotated query."""
        mx, _ = _require_mlx()
        self._ensure_rotated_mats(use_hadamard)
        B, H_q, Sq, D = q_bhsd.shape
        q_f32 = q_bhsd.astype(mx.float32)
        if not self.cross_head and self._mk_t_rot is not None and use_hadamard:
            if self.num_kv_heads == 1:
                return mx.matmul(q_f32, self._mk_t_rot[0])
            q_h = (
                q_f32.reshape(B, self.num_kv_heads, self.num_groups, Sq, D)
                .transpose(1, 0, 2, 3, 4)
                .reshape(self.num_kv_heads, B * self.num_groups * Sq, D)
            )
            return (
                mx.matmul(q_h, self._mk_t_rot)
                .reshape(self.num_kv_heads, B, self.num_groups, Sq, D)
                .transpose(1, 0, 2, 3, 4)
                .reshape(B, H_q, Sq, D)
            )
        q_proj = self.project_query(q_f32)
        return mlx_fwht_fast(q_proj) if use_hadamard else q_proj

    def project_donor_output(self, o_donor_bhsd):
        mx, _ = _require_mlx()
        B, H_q, Sq, D = o_donor_bhsd.shape
        dtype = o_donor_bhsd.dtype
        if self.cross_head:
            o_flat = (
                o_donor_bhsd.reshape(B, self.num_kv_heads, self.num_groups, Sq, D)
                .transpose(0, 2, 3, 1, 4)
                .reshape(B * self.num_groups * Sq, self.num_kv_heads * D)
            )
            return (
                mx.matmul(o_flat, self.m_v.astype(dtype))
                .reshape(B, self.num_groups, Sq, self.num_kv_heads, D)
                .transpose(0, 3, 1, 2, 4)
                .reshape(B, H_q, Sq, D)
            )
        o_h = (
            o_donor_bhsd.reshape(B, self.num_kv_heads, self.num_groups, Sq, D)
            .transpose(1, 0, 2, 3, 4)
            .reshape(self.num_kv_heads, B * self.num_groups * Sq, D)
        )
        return (
            mx.matmul(o_h, self.m_v.astype(dtype))
            .reshape(self.num_kv_heads, B, self.num_groups, Sq, D)
            .transpose(1, 0, 2, 3, 4)
            .reshape(B, H_q, Sq, D)
        )

    def project_donor_output_rotated(self, o_rot_bhsd, *, use_hadamard: bool = True):
        """Fused ``WHT(O_rot) @ M_v = O_rot @ (H @ M_v)``."""
        mx, _ = _require_mlx()
        self._ensure_rotated_mats(use_hadamard)
        B, H_q, Sq, D = o_rot_bhsd.shape
        dtype = o_rot_bhsd.dtype
        o_f32 = o_rot_bhsd.astype(mx.float32)
        if not self.cross_head and self._mv_rot is not None and use_hadamard:
            if self.num_kv_heads == 1:
                return mx.matmul(o_f32, self._mv_rot[0]).astype(dtype)
            o_h = (
                o_f32.reshape(B, self.num_kv_heads, self.num_groups, Sq, D)
                .transpose(1, 0, 2, 3, 4)
                .reshape(self.num_kv_heads, B * self.num_groups * Sq, D)
            )
            return (
                mx.matmul(o_h, self._mv_rot)
                .reshape(self.num_kv_heads, B, self.num_groups, Sq, D)
                .transpose(1, 0, 2, 3, 4)
                .reshape(B, H_q, Sq, D)
                .astype(dtype)
            )
        o_unrot = mlx_fwht_fast(o_f32) if use_hadamard else o_f32
        return self.project_donor_output(o_unrot).astype(dtype)


class EmmaMLXState:
    """Shared runtime state holding the 1 packed donor cache + consumer ring caches."""

    def __init__(self, meta: dict[str, Any], adapters: dict[int, MLXDualSubspaceAdapter]) -> None:
        tq = meta.get("turboquant", {})
        self.meta = meta
        self.donor_layer = int(meta["donor_layer"])
        self.consumer_layers = set(int(i) for i in meta["consumer_global_layers"])
        self.chunk_size = int(meta.get("chunk_size", 256))
        self.sink_tokens = int(meta.get("sink_tokens", 4))
        self.adapters = adapters
        self.donor_cache = EmmaMLXPackedDonorCache(
            k_bits=int(tq.get("k_bits", 4)) if tq.get("enabled", True) else 16,
            v_bits=int(tq.get("v_bits", 3)) if tq.get("enabled", True) else 16,
            use_hadamard=bool(tq.get("use_hadamard", True)),
        )
        self.consumer_rings = {
            l_idx: EmmaMLXLocalRingCache(self.chunk_size, self.sink_tokens)
            for l_idx in self.consumer_layers
        }
        # Pre-warm fused rotated adapter matrices once at init
        for adapter in self.adapters.values():
            adapter._ensure_rotated_mats(self.donor_cache.use_hadamard)

    def reset(self) -> None:
        self.donor_cache.reset()
        for r in self.consumer_rings.values():
            r.reset()

    def kv_memory_mb(self) -> dict[str, float]:
        donor_b = self.donor_cache.nbytes()
        rings_b = sum(r.nbytes() for r in self.consumer_rings.values())
        return {
            "donor_packed_mb": round(donor_b / (1024**2), 4),
            "consumer_rings_mb": round(rings_b / (1024**2), 4),
            "total_global_kv_mb": round((donor_b + rings_b) / (1024**2), 4),
        }


def _find_mlx_model_and_layers(model):
    for attr in ("language_model", "model"):
        sub = getattr(model, attr, None)
        if sub is not None:
            if hasattr(sub, "layers"):
                return sub, sub.layers
            inner = getattr(sub, "model", None)
            if inner is not None and hasattr(inner, "layers"):
                return inner, inner.layers
    return model, getattr(model, "layers", None)


def _find_mlx_layers(model):
    _, layers = _find_mlx_model_and_layers(model)
    return layers


def _project_qkv_mlx(attn, x, offset: int):
    B, L, _ = x.shape
    head_dim = int(getattr(attn, "head_dim", None) or (attn.q_proj.weight.shape[0] // attn.n_heads))
    q = attn.q_proj(x).reshape(B, L, attn.n_heads, head_dim)
    k = attn.k_proj(x).reshape(B, L, attn.n_kv_heads, head_dim)
    if getattr(attn, "use_k_eq_v", False) or not hasattr(attn, "v_proj") or attn.v_proj is None:
        v = k
    else:
        v = attn.v_proj(x).reshape(B, L, attn.n_kv_heads, head_dim)
    if hasattr(attn, "q_norm") and attn.q_norm is not None:
        q = attn.q_norm(q)
    if hasattr(attn, "k_norm") and attn.k_norm is not None:
        k = attn.k_norm(k)
    if hasattr(attn, "v_norm") and attn.v_norm is not None:
        v = attn.v_norm(v)
    q = q.transpose(0, 2, 1, 3)
    k = k.transpose(0, 2, 1, 3)
    v = v.transpose(0, 2, 1, 3)
    if hasattr(attn, "rope") and attn.rope is not None:
        q = attn.rope(q, offset=offset)
        k = attn.rope(k, offset=offset)
    return q, k, v


def _project_q_only_mlx(attn, x, offset):
    B, L, _ = x.shape
    head_dim = int(getattr(attn, "head_dim", None) or (attn.q_proj.weight.shape[0] // attn.n_heads))
    q = attn.q_proj(x).reshape(B, L, attn.n_heads, head_dim)
    if hasattr(attn, "q_norm") and attn.q_norm is not None:
        q = attn.q_norm(q)
    q = q.transpose(0, 2, 1, 3)
    if hasattr(attn, "rope") and attn.rope is not None:
        q = attn.rope(q, offset=offset)
    return q


def _make_donor_attention_wrapper(orig_attn, state: EmmaMLXState, has_shared_consumers: bool = False):
    mx, nn = _require_mlx()

    class _EmmaMLXDonorAttention(nn.Module):
        def __init__(self, inner, emma_state: EmmaMLXState, shared_wrapped: bool) -> None:
            super().__init__()
            self.inner = inner
            self._emma_state = emma_state
            self._returns_tuple = hasattr(inner, "has_kv") or hasattr(inner, "use_k_eq_v")
            self._shared_wrapped = shared_wrapped

        def __call__(self, x, mask=None, cache=None, shared_kv=None, offset=None):
            del mask, shared_kv, offset
            attn = self.inner
            st = self._emma_state
            cur_offset = st.donor_cache.seq_len
            q, k, v = _project_qkv_mlx(attn, x, offset=cur_offset)
            scale = float(getattr(attn, "scale", 1.0))
            Sq = int(q.shape[2])

            if cur_offset == 0:
                # First prefill chunk: use fused Metal SDPA directly, then pack into donor cache
                out = mx.fast.scaled_dot_product_attention(
                    q, k, v, scale=scale, mask="causal" if Sq > 1 else None
                )
                st.donor_cache.append(k, v)
            else:
                # Append new tokens into packed slab first, then run folded quantized SDPA
                # directly against packed K_rot / V_rot (zero dequantization, zero concat!)
                st.donor_cache.append(k, v)
                Sk = st.donor_cache.seq_len
                c_mask = None if Sq == 1 else "causal"
                out, _ = mlx_quantized_donor_sdpa_with_lse(
                    q, st.donor_cache, start_pos=0, end_pos=Sk, mask=c_mask, scale=scale, need_lse=False
                )

            if cache is not None and hasattr(cache, "offset"):
                cache.offset = cur_offset + Sq
            B, H, L, D = out.shape
            proj = attn.o_proj(out.transpose(0, 2, 1, 3).reshape(B, L, H * D))
            if self._returns_tuple:
                if self._shared_wrapped:
                    # Upper KV-shared global layers read directly from packed donor_cache!
                    return proj, None, cur_offset
                k_shared, v_shared = st.donor_cache.get_dequantized()
                return proj, (k_shared, v_shared), mx.array(cur_offset)
            return proj

    return _EmmaMLXDonorAttention(orig_attn, state, has_shared_consumers)


def _make_shared_donor_attention_wrapper(orig_attn, state: EmmaMLXState):
    """Wraps KV-shared upper global layers (e.g. layers 19, 24, 29, 34 in Gemma 4 E2B)
    so they attend directly to the packed quantized WHT donor cache without ever
    dequantizing or un-rotating the donor KV history.
    """
    mx, nn = _require_mlx()

    class _EmmaMLXSharedDonorAttention(nn.Module):
        def __init__(self, inner, emma_state: EmmaMLXState) -> None:
            super().__init__()
            self.inner = inner
            self._emma_state = emma_state

        def __call__(self, x, mask=None, cache=None, shared_kv=None, offset=None):
            del mask, cache, shared_kv
            attn = self.inner
            st = self._emma_state
            Sq = int(x.shape[1])
            Sk = st.donor_cache.seq_len
            cur_offset = (Sk - Sq) if offset is None else int(offset)
            q = _project_q_only_mlx(attn, x, offset=cur_offset)
            scale = float(getattr(attn, "scale", 1.0))

            c_mask = None if Sq == 1 else "causal"

            out, _ = mlx_quantized_donor_sdpa_with_lse(
                q, st.donor_cache, start_pos=0, end_pos=Sk, mask=c_mask, scale=scale, need_lse=False
            )
            B, H, L, D = out.shape
            proj = attn.o_proj(out.transpose(0, 2, 1, 3).reshape(B, L, H * D))
            return proj, None, cur_offset

    return _EmmaMLXSharedDonorAttention(orig_attn, state)


def _make_consumer_attention_wrapper(orig_attn, layer_idx: int, state: EmmaMLXState):
    mx, nn = _require_mlx()

    class _EmmaMLXConsumerAttention(nn.Module):
        def __init__(self, inner, l_idx: int, emma_state: EmmaMLXState) -> None:
            super().__init__()
            self.inner = inner
            self._layer_idx = int(l_idx)
            self._emma_state = emma_state
            self._returns_tuple = hasattr(inner, "has_kv") or hasattr(inner, "use_k_eq_v")

        def __call__(self, x, mask=None, cache=None, shared_kv=None, offset=None):
            del mask, shared_kv, offset
            attn = self.inner
            st = self._emma_state
            ring = st.consumer_rings[self._layer_idx]
            adapter = st.adapters[self._layer_idx]
            cur_offset = ring.total_written
            q, k_curr, v_curr = _project_qkv_mlx(attn, x, offset=cur_offset)
            scale = float(getattr(attn, "scale", 1.0))
            Sq = int(q.shape[2])
            end_pos = cur_offset + Sq
            don_avail = end_pos if self._layer_idx > st.donor_layer else cur_offset
            don_active = don_avail > st.sink_tokens and (end_pos - 1) - st.chunk_size >= st.sink_tokens

            if Sq == 1:
                # Fast single-token decode path: zero-concat in-place ring update, no mask!
                k_loc, v_loc = ring.append_decode_1(k_curr, v_curr)
                if not don_active:
                    # Short prompt / within local window: fused Metal SDPA directly!
                    out = mx.fast.scaled_dot_product_attention(q, k_loc, v_loc, scale=scale)
                else:
                    don_start = st.sink_tokens
                    don_end = min(don_avail, cur_offset - st.chunk_size + 1)
                    if don_end > don_start and st.donor_cache.seq_len >= don_end:
                        o_own, lse_own = mlx_sdpa_with_lse(q, k_loc, v_loc, mask=None, scale=scale)
                        use_h = st.donor_cache.use_hadamard
                        q_don_rot = adapter.project_query_rotated(q, use_hadamard=use_h)
                        o_don_rot, lse_don = mlx_quantized_donor_sdpa_with_lse(
                            q_don_rot,
                            st.donor_cache,
                            start_pos=don_start,
                            end_pos=don_end,
                            mask=None,
                            scale=scale,
                            q_already_rotated=True,
                            return_rotated_out=True,
                        )
                        o_don_proj = adapter.project_donor_output_rotated(o_don_rot, use_hadamard=use_h)
                        out, _ = mlx_merge_lse_2way(o_don_proj, lse_don, o_own, lse_own)
                    else:
                        out = mx.fast.scaled_dot_product_attention(q, k_loc, v_loc, scale=scale)
            else:
                # Multi-token prefill path
                k_loc, v_loc, _ = ring.append_and_view(k_curr, v_curr)
                loc_len = int(k_loc.shape[2])
                loc_start = end_pos - loc_len

                if not don_active and loc_start == 0:
                    # Entire prefill chunk fits in local window -> fused Metal causal SDPA!
                    out = mx.fast.scaled_dot_product_attention(q, k_loc, v_loc, scale=scale, mask="causal")
                else:
                    q_abs = mx.expand_dims(mx.arange(cur_offset, end_pos), axis=1)
                    k_loc_pos = mx.expand_dims(mx.arange(loc_start, end_pos), axis=0)
                    own_mask = (k_loc_pos <= q_abs) & ((q_abs - k_loc_pos) < st.chunk_size)

                    # Prepend pinned sink tokens once local window moves past them
                    if st.sink_tokens > 0 and loc_start > 0:
                        k_s, v_s = ring.get_sinks(loc_start)
                        if k_s is not None:
                            s_valid = int(k_s.shape[2])
                            k_loc = mx.concatenate([k_s, k_loc], axis=2)
                            v_loc = mx.concatenate([v_s, v_loc], axis=2)
                            own_mask = mx.concatenate([mx.ones((Sq, s_valid), dtype=mx.bool_), own_mask], axis=1)

                    if not don_active:
                        out = mx.fast.scaled_dot_product_attention(q, k_loc, v_loc, scale=scale, mask=own_mask)
                    else:
                        o_own, lse_own = mlx_sdpa_with_lse(q, k_loc, v_loc, mask=own_mask, scale=scale)
                        don_start = st.sink_tokens
                        don_end = min(don_avail, st.donor_cache.seq_len, (end_pos - 1) - st.chunk_size + 1)
                        if don_end > don_start:
                            d_pos = mx.expand_dims(mx.arange(don_start, don_end), axis=0)
                            don_mask = d_pos <= (q_abs - st.chunk_size)
                            use_h = st.donor_cache.use_hadamard
                            q_don_rot = adapter.project_query_rotated(q, use_hadamard=use_h)
                            o_don_rot, lse_don = mlx_quantized_donor_sdpa_with_lse(
                                q_don_rot,
                                st.donor_cache,
                                start_pos=don_start,
                                end_pos=don_end,
                                mask=don_mask,
                                scale=scale,
                                q_already_rotated=True,
                                return_rotated_out=True,
                            )
                            o_don_proj = adapter.project_donor_output_rotated(o_don_rot, use_hadamard=use_h)
                            out, _ = mlx_merge_lse_2way(o_don_proj, lse_don, o_own, lse_own)
                        else:
                            out = o_own

            if cache is not None and hasattr(cache, "offset"):
                cache.offset = end_pos
            B, H, L, D = out.shape
            proj = attn.o_proj(out.transpose(0, 2, 1, 3).reshape(B, L, H * D))
            if self._returns_tuple:
                return proj, (k_curr, v_curr), cur_offset
            return proj

    return _EmmaMLXConsumerAttention(orig_attn, layer_idx, state)


def patch_mlx_gemma4_emma(model, meta: dict[str, Any], adapters: dict[int, MLXDualSubspaceAdapter]) -> EmmaMLXState:
    """Patch an ``mlx_lm``-loaded Gemma 4 model to execute fast Emma packed donor KV + DualSubspaceAdapter.

    Replaces ``self_attn`` on:
      - the donor layer (packs into ``EmmaMLXPackedDonorCache`` and attends via folded quantized SDPA),
      - consumer global layers (2-zone LSE-merged attention with pre-folded ``MLXDualSubspaceAdapter``),
      - KV-shared upper global layers pointing to the donor layer (direct folded quantized SDPA,
        eliminating all donor KV dequantization).
    Returns the ``EmmaMLXState`` for memory inspection.
    """
    inner_model, layers = _find_mlx_model_and_layers(model)
    if layers is None:
        raise RuntimeError("Could not locate decoder layers on MLX model.")

    state = EmmaMLXState(meta, adapters)
    model.emma_mlx_state = state

    # Detect KV-shared upper global layers (e.g. layers 19, 24, 29, 34 in Gemma 4 E2B)
    # whose previous_kvs points to the donor layer.
    prev_kvs = getattr(inner_model, "previous_kvs", None)
    shared_donor_layers: list[int] = []
    if prev_kvs is not None:
        for idx, prev_idx in enumerate(prev_kvs):
            if (
                idx != state.donor_layer
                and int(prev_idx) == state.donor_layer
                and not bool(getattr(layers[idx].self_attn, "has_kv", True))
            ):
                shared_donor_layers.append(idx)

    layers[state.donor_layer].self_attn = _make_donor_attention_wrapper(
        layers[state.donor_layer].self_attn,
        state,
        has_shared_consumers=bool(shared_donor_layers),
    )
    for l_idx in sorted(state.consumer_layers):
        layers[l_idx].self_attn = _make_consumer_attention_wrapper(layers[l_idx].self_attn, l_idx, state)
    for l_idx in shared_donor_layers:
        layers[l_idx].self_attn = _make_shared_donor_attention_wrapper(layers[l_idx].self_attn, state)

    return state


def _measure_mlx_prompt_cache_mb(prompt_cache, layers) -> dict[str, float]:
    global_b = 0
    sliding_b = 0
    for idx, c in enumerate(prompt_cache or []):
        if c is None:
            continue
        k = getattr(c, "keys", None)
        v = getattr(c, "values", None)
        b = (int(k.nbytes) if k is not None else 0) + (int(v.nbytes) if v is not None else 0)
        is_sliding = (
            type(c).__name__ == "RotatingKVCache"
            or (
                layers is not None
                and idx < len(layers)
                and (
                    bool(getattr(layers[idx], "is_sliding", False))
                    or bool(getattr(getattr(layers[idx], "self_attn", None), "is_sliding", False))
                )
            )
        )
        if is_sliding:
            sliding_b += b
        else:
            global_b += b
    return {
        "stock_global_kv_mb": round(global_b / (1024**2), 4),
        "sliding_kv_mb": round(sliding_b / (1024**2), 4),
        "stock_total_kv_mb": round((global_b + sliding_b) / (1024**2), 4),
    }


def load_emma_mlx_adapters(bundle_dir: str | Path) -> tuple[dict[str, Any], dict[int, MLXDualSubspaceAdapter]]:
    """Load ``lastkv_config.json`` and ``lastkv_alphas.safetensors`` into MLX adapters."""
    mx, _ = _require_mlx()
    bundle = Path(bundle_dir)
    meta = json.loads((bundle / "lastkv_config.json").read_text())
    weights = mx.load(str(bundle / "lastkv_alphas.safetensors"))

    adapters: dict[int, MLXDualSubspaceAdapter] = {}
    for l_idx in meta["consumer_global_layers"]:
        adapters[int(l_idx)] = MLXDualSubspaceAdapter(
            m_k=weights[f"layer_{l_idx}.m_k"],
            m_v=weights[f"layer_{l_idx}.m_v"],
            num_q_heads=meta["num_q_heads"],
            num_kv_heads=meta["num_kv_heads"],
            head_dim=meta["head_dim"],
            cross_head=bool(meta.get("cross_head", False)),
        )
    return meta, adapters


def generate_emma_mlx(
    mlx_model_dir: str | Path,
    bundle_dir: str | Path,
    prompt: str,
    *,
    max_tokens: int = 128,
    temp: float = 0.0,
    patch_attention: bool = True,
) -> dict[str, Any]:
    """Load MLX model + Emma packed donor KV + DualSubspaceAdapters on Apple Silicon and generate."""
    mx, _ = _require_mlx()
    import mlx_lm
    from mlx_lm.sample_utils import make_sampler

    meta, adapters = load_emma_mlx_adapters(bundle_dir)
    model, tokenizer = mlx_lm.load(str(mlx_model_dir))
    layers = _find_mlx_layers(model)
    state = patch_mlx_gemma4_emma(model, meta, adapters) if patch_attention else None
    if state is not None:
        state.reset()

    prompt_cache = model.make_cache() if hasattr(model, "make_cache") else None
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    sampler = make_sampler(temp=temp)

    gen_kwargs: dict[str, Any] = {"max_tokens": max_tokens, "sampler": sampler}
    if prompt_cache is not None:
        gen_kwargs["prompt_cache"] = prompt_cache
    if state is not None:
        gen_kwargs["prefill_step_size"] = state.chunk_size

    parts: list[str] = []
    last_resp = None
    for resp in mlx_lm.stream_generate(model, tokenizer, prompt=prompt, **gen_kwargs):
        parts.append(resp.text)
        last_resp = resp
    text = "".join(parts)
    elapsed_s = time.perf_counter() - t0
    peak_mb = round(mx.get_peak_memory() / (1024**2), 2)

    cache_mb = _measure_mlx_prompt_cache_mb(prompt_cache, layers)
    kv_mem = state.kv_memory_mb() if state is not None else {}
    kv_mem.update(cache_mb)
    if state is not None:
        kv_mem["total_emma_kv_mb"] = round(kv_mem["total_global_kv_mb"] + cache_mb["sliding_kv_mb"], 4)

    return {
        "text": text,
        "donor_layer": meta["donor_layer"],
        "num_adapters": len(adapters),
        "turboquant": meta.get("turboquant", {}),
        "patched_attention": patch_attention,
        "prompt_tokens": int(getattr(last_resp, "prompt_tokens", 0)),
        "prompt_tps": round(float(getattr(last_resp, "prompt_tps", 0.0)), 2),
        "generation_tokens": int(getattr(last_resp, "generation_tokens", 0)),
        "decode_tps": round(float(getattr(last_resp, "generation_tps", 0.0)), 2),
        "elapsed_s": round(elapsed_s, 3),
        "peak_metal_mb": peak_mb,
        "kv_memory_mb": kv_mem,
    }
