"""Apple Silicon MLX runtime unit tests: WHT folding, quantized_matmul parity, and ring cache."""

from __future__ import annotations

import math

import pytest

mx = pytest.importorskip("mlx.core")

from gemma4_emma.mlx_runtime import (  # noqa: E402
    EmmaMLXLocalRingCache,
    EmmaMLXPackedDonorCache,
    MLXDualSubspaceAdapter,
    mlx_fwht_fast,
    mlx_fwht_last_dim,
    mlx_merge_lse_2way,
    mlx_quantized_donor_sdpa_with_lse,
    mlx_sdpa_with_lse,
)


def test_mlx_fwht_fast_matches_reference() -> None:
    mx.random.seed(0)
    x = mx.random.normal((1, 8, 4, 512)).astype(mx.float32)
    y_ref = mlx_fwht_last_dim(x)
    y_fast = mlx_fwht_fast(x)
    mx.eval(y_ref, y_fast)
    assert float(mx.abs(y_ref - y_fast).max()) < 1e-5
    # Involution check: WHT(WHT(x)) == x
    x_rt = mlx_fwht_fast(y_fast)
    mx.eval(x_rt)
    assert float(mx.abs(x - x_rt).max()) < 1e-5


@pytest.mark.parametrize("sk", [1500, 5000])
def test_mlx_folded_quantized_donor_sdpa_parity(sk: int) -> None:
    mx.random.seed(42 + sk)
    B, Hq, Hkv, Sq, D = 1, 8, 1, 1, 512
    cache = EmmaMLXPackedDonorCache(k_bits=4, v_bits=3, group_size=64, use_hadamard=True, step_size=1024)
    k_full = mx.random.normal((B, Hkv, sk, D)).astype(mx.bfloat16)
    v_full = mx.random.normal((B, Hkv, sk, D)).astype(mx.bfloat16)

    for off in range(0, sk - 3, 256):
        end = min(off + 256, sk - 3)
        cache.append(k_full[:, :, off:end, :], v_full[:, :, off:end, :])
    for off in range(sk - 3, sk):
        cache.append(k_full[:, :, off : off + 1, :], v_full[:, :, off : off + 1, :])
    assert cache.seq_len == sk
    assert cache.nbytes() > 0

    q = mx.random.normal((B, Hq, Sq, D)).astype(mx.float32)
    scale = 1.0 / math.sqrt(D)
    start_pos, end_pos = 4, sk - 256

    k_pack, v_pack = cache.get_packed(start_pos=start_pos, end_pos=end_pos)
    k_deq = mlx_fwht_last_dim(mx.dequantize(*k_pack, group_size=64, bits=4).astype(mx.float32))
    v_deq = mlx_fwht_last_dim(mx.dequantize(*v_pack, group_size=64, bits=3).astype(mx.float32))
    out_ref, lse_ref = mlx_sdpa_with_lse(q, k_deq, v_deq, scale=scale)

    out_fast, lse_fast = mlx_quantized_donor_sdpa_with_lse(
        q, cache, start_pos=start_pos, end_pos=end_pos, scale=scale
    )
    mx.eval(out_ref, lse_ref, out_fast, lse_fast)
    assert float(mx.abs(out_ref - out_fast).max()) < 1e-3
    assert float(mx.abs(lse_ref - lse_fast).max()) < 1e-3

    # Pre-folded DualSubspaceAdapter parity
    mk = mx.random.normal((Hkv, D, D)).astype(mx.float32) * (1.0 / math.sqrt(D))
    mv = mx.random.normal((Hkv, D, D)).astype(mx.float32) * (1.0 / math.sqrt(D))
    adapter = MLXDualSubspaceAdapter(mk, mv, Hq, Hkv, D, cross_head=False)

    o_ref_a, lse_ref_a = mlx_sdpa_with_lse(adapter.project_query(q), k_deq, v_deq, scale=scale)
    o_ref_a = adapter.project_donor_output(o_ref_a)

    q_rot_a = adapter.project_query_rotated(q, use_hadamard=True)
    o_rot_a, lse_fast_a = mlx_quantized_donor_sdpa_with_lse(
        q_rot_a,
        cache,
        start_pos=start_pos,
        end_pos=end_pos,
        scale=scale,
        q_already_rotated=True,
        return_rotated_out=True,
    )
    o_fast_a = adapter.project_donor_output_rotated(o_rot_a, use_hadamard=True)
    mx.eval(o_ref_a, lse_ref_a, o_fast_a, lse_fast_a)
    assert float(mx.abs(o_ref_a - o_fast_a).max()) < 1e-3
    assert float(mx.abs(lse_ref_a - lse_fast_a).max()) < 1e-3


def test_mlx_local_ring_cache_inplace_decode_parity() -> None:
    mx.random.seed(7)
    chunk, sink = 16, 4
    ring = EmmaMLXLocalRingCache(chunk_size=chunk, sink_tokens=sink)
    B, Hq, Hkv, D = 1, 8, 1, 32
    k_seq = mx.random.normal((B, Hkv, 40, D)).astype(mx.float32)
    v_seq = mx.random.normal((B, Hkv, 40, D)).astype(mx.float32)

    ring.append_and_view(k_seq[:, :, :12, :], v_seq[:, :, :12, :])
    for pos in range(12, 40):
        q = mx.random.normal((B, Hq, 1, D)).astype(mx.float32)
        k_v, v_v = ring.append_decode_1(k_seq[:, :, pos : pos + 1, :], v_seq[:, :, pos : pos + 1, :])
        o_ring, lse_ring = mlx_sdpa_with_lse(q, k_v, v_v)

        end_pos = pos + 1
        loc_start = max(0, end_pos - chunk)
        s_valid = min(sink, loc_start)
        if s_valid > 0:
            k_ref = mx.concatenate([k_seq[:, :, :s_valid, :], k_seq[:, :, loc_start:end_pos, :]], axis=2)
            v_ref = mx.concatenate([v_seq[:, :, :s_valid, :], v_seq[:, :, loc_start:end_pos, :]], axis=2)
        else:
            k_ref = k_seq[:, :, loc_start:end_pos, :]
            v_ref = v_seq[:, :, loc_start:end_pos, :]
        o_ref, lse_ref = mlx_sdpa_with_lse(q, k_ref, v_ref)
        mx.eval(o_ring, lse_ring, o_ref, lse_ref)
        assert float(mx.abs(o_ring - o_ref).max()) < 1e-5
        assert float(mx.abs(lse_ring - lse_ref).max()) < 1e-5

    # 2-way merge sanity check
    o_m, lse_m = mlx_merge_lse_2way(o_ring, lse_ring, o_ref, lse_ref)
    mx.eval(o_m, lse_m)
    assert float(mx.abs(o_m - o_ref).max()) < 1e-5
