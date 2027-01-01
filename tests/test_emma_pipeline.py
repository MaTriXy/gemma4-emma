"""End-to-end CPU verification for Gemma 4 Emma (Prune + LastKV + TurboQuant+ QAT + Export)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
from safetensors.torch import load_file
from torch.utils.data import DataLoader

from gemma4_emma.eval import compare_fullkv_vs_lastkv
from gemma4_emma.export import export_edge_bundle
from gemma4_emma.inference import EmmaInferenceCache, EmmaInferenceEngine, load_emma_bundle
from gemma4_emma.lastkv import (
    DualSubspaceAdapter,
    EmmaLastKVConfig,
    detect_global_attention_layers,
    merge_lse_2way,
    retrofit_emma_lastkv,
    sdpa_with_lse,
)
from gemma4_emma.pruning import collect_mlp_activation_norms, prune_decoder_mlps
from gemma4_emma.train import TrainConfig, train_emma_distill
from gemma4_emma.turboquant import TurboQuantConfig, TurboQuantDonorQuantizer, fwht_last_dim


class _TinyGemmaAttention(nn.Module):
    def __init__(self, hidden: int, num_q_heads: int, num_kv_heads: int, head_dim: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(hidden, num_q_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_q_heads * head_dim, hidden, bias=False)
        self.q_norm = nn.RMSNorm(head_dim, eps=1e-6)
        self.k_norm = nn.RMSNorm(head_dim, eps=1e-6)


class _TinyGemmaMLP(nn.Module):
    def __init__(self, hidden: int, intermediate: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class _TinyGemmaLayer(nn.Module):
    def __init__(self, hidden: int, intermediate: int, num_q_heads: int, num_kv_heads: int, head_dim: int) -> None:
        super().__init__()
        self.input_layernorm = nn.RMSNorm(hidden, eps=1e-6)
        self.self_attn = _TinyGemmaAttention(hidden, num_q_heads, num_kv_heads, head_dim)
        self.post_attention_layernorm = nn.RMSNorm(hidden, eps=1e-6)
        self.pre_feedforward_layernorm = nn.RMSNorm(hidden, eps=1e-6)
        self.mlp = _TinyGemmaMLP(hidden, intermediate)
        self.post_feedforward_layernorm = nn.RMSNorm(hidden, eps=1e-6)


class _TinyGemma4ForCausalLM(nn.Module):
    def __init__(self, vocab: int = 128, hidden: int = 64, intermediate: int = 128) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            vocab_size=vocab,
            hidden_size=hidden,
            intermediate_size=intermediate,
            num_hidden_layers=6,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            rope_theta=10000.0,
            sliding_window=8,
            attn_logit_softcapping=30.0,
            layer_types=[
                "sliding_attention",
                "sliding_attention",
                "full_attention",
                "sliding_attention",
                "sliding_attention",
                "full_attention",
            ],
        )
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, hidden)
        self.model.layers = nn.ModuleList([_TinyGemmaLayer(hidden, intermediate, 4, 2, 16) for _ in range(6)])
        self.model.norm = nn.RMSNorm(hidden, eps=1e-6)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None):
        del attention_mask
        h = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            h = h + layer.post_feedforward_layernorm(layer.mlp(layer.pre_feedforward_layernorm(h)))
        return SimpleNamespace(logits=self.lm_head(self.model.norm(h)))


def test_fwht_and_turboquant_ste() -> None:
    torch.manual_seed(0)
    x = torch.randn(2, 2, 12, 16, requires_grad=True)
    assert (x - fwht_last_dim(fwht_last_dim(x))).abs().max().item() < 1e-5

    tq = TurboQuantDonorQuantizer(TurboQuantConfig(enabled=True, k_bits=4, v_bits=3, use_hadamard=True))
    k = torch.randn(2, 2, 12, 16, requires_grad=True)
    v = torch.randn(2, 2, 12, 16, requires_grad=True)
    kq, vq = tq(k, v)
    assert torch.nn.functional.cosine_similarity(k.flatten(), kq.flatten(), dim=0).item() > 0.98
    assert torch.nn.functional.cosine_similarity(v.flatten(), vq.flatten(), dim=0).item() > 0.95
    (kq.sum() + vq.sum()).backward()
    assert k.grad is not None and k.grad.abs().sum() > 0
    assert v.grad is not None and v.grad.abs().sum() > 0


def test_dual_subspace_and_lse_merge_parity() -> None:
    torch.manual_seed(1)
    B, Hq, Hkv, Sq, S_don, S_own, D = 2, 4, 2, 6, 10, 6, 16
    q = torch.randn(B, Hq, Sq, D)
    k_don, v_don = torch.randn(B, Hkv, S_don, D), torch.randn(B, Hkv, S_don, D)
    k_own, v_own = torch.randn(B, Hkv, S_own, D), torch.randn(B, Hkv, S_own, D)

    adapter = DualSubspaceAdapter(num_kv_heads=Hkv, num_q_heads=Hq, head_dim=D)
    with torch.no_grad():
        adapter.m_k.normal_(0.0, 0.3)
        adapter.m_v.normal_(0.0, 0.3)

    o_own, lse_own = sdpa_with_lse(q, k_own, v_own)
    o_don, lse_don = sdpa_with_lse(adapter.project_query(q), k_don, v_don)
    out_dual, _ = merge_lse_2way(adapter.project_donor_output(o_don), lse_don, o_own, lse_own)

    groups = Hq // Hkv
    k_all = torch.cat([torch.einsum("bhsd,hde->bhse", k_don, adapter.m_k).repeat_interleave(groups, dim=1), k_own.repeat_interleave(groups, dim=1)], dim=2)
    v_all = torch.cat([torch.einsum("bhsd,hde->bhse", v_don, adapter.m_v).repeat_interleave(groups, dim=1), v_own.repeat_interleave(groups, dim=1)], dim=2)
    out_ref = torch.matmul(torch.softmax(torch.matmul(q, k_all.transpose(-2, -1)) / math.sqrt(D), dim=-1), v_all)
    assert (out_dual - out_ref).abs().max().item() < 1e-5


def test_full_emma_pipeline_and_export(tmp_path: Path) -> None:
    torch.manual_seed(42)
    base = _TinyGemma4ForCausalLM()
    gl, sl = detect_global_attention_layers(base.config, 6)
    assert gl == [2, 5] and sl == [0, 1, 3, 4]

    # 1. Prune 20%
    ids = torch.randint(0, 128, (2, 24))
    loader = DataLoader([{"input_ids": ids[i], "attention_mask": torch.ones(24, dtype=torch.long), "labels": ids[i]} for i in range(2)], batch_size=2)
    norms = collect_mlp_activation_norms(base, loader, torch.device("cpu"), max_batches=1)
    stats = prune_decoder_mlps(base, norms, keep_ratio=0.80)
    assert len(stats) == 6 and all(s.dim_after < s.dim_before for s in stats)

    # 2. LastKV + TurboQuant+ retrofit
    model = retrofit_emma_lastkv(
        base,
        EmmaLastKVConfig(
            enabled=True,
            chunk_size=8,
            sink_tokens=2,
            turboquant=TurboQuantConfig(enabled=True, k_bits=4, v_bits=3, use_hadamard=True),
        ),
    )
    assert model.donor_layer == 5 and model.consumer_global_layers == [2]
    rep = model.kv_memory_report(32768)
    assert rep["triple_kv_compression_x"] > 5.0

    # 3. Run 2 steps of same-weight DeepChunk KL recovery distillation
    logs = train_emma_distill(
        model,
        loader,
        TrainConfig(max_steps=2, warmup_steps=1, log_every=1, save_every=2, bf16=False, chunk_size=8),
        tmp_path / "run",
    )
    assert len(logs) == 2 and all(math.isfinite(l["loss"]) for l in logs)

    # 4. Eval parity + edge export
    cmp = compare_fullkv_vs_lastkv(model, loader, torch.device("cpu"))
    assert math.isfinite(cmp["full_kv_ppl"]) and math.isfinite(cmp["lastkv_ppl"])

    manifest_path = export_edge_bundle(model, tmp_path / "edge_bundle")
    assert manifest_path.exists()
    alphas = load_file(str(tmp_path / "edge_bundle" / "lastkv_alphas.safetensors"))
    assert "layer_2.m_k" in alphas and "layer_2.m_v" in alphas
    assert json.loads(manifest_path.read_text())["format"] == "gemma4-emma-v1"

    # 5. Reload bundle & verify incremental prefill + decode parity against full chunked forward
    reloaded = load_emma_bundle(
        tmp_path / "edge_bundle",
        base_model=_TinyGemma4ForCausalLM(intermediate=stats[0].dim_after),
        device="cpu",
    )
    engine = EmmaInferenceEngine(reloaded)
    prompt = ids[:1, :20]
    with torch.no_grad():
        ref_logits = reloaded(prompt, force_full_kv=False).logits[:, -1:, :]
    cache = EmmaInferenceCache(reloaded, batch_size=1, max_seq_len=32, device=torch.device("cpu"), dtype=torch.float32)
    inc_logits = engine.prefill(prompt, cache)
    assert (ref_logits - inc_logits).abs().max().item() < 1e-4

    gen = engine.generate(prompt, max_new_tokens=6, temperature=0.0)
    assert gen.token_ids.shape == (1, 26)
    assert gen.generated_tokens == 6
    assert gen.cache_allocated_mb > 0.0
