#!/usr/bin/env python3
"""Live end-to-end CPU/MPS/CUDA demo: prune -> LastKV+TurboQuant+ -> train -> export -> reload -> infer."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gemma4_emma import (
    EmmaLastKVConfig,
    TurboQuantConfig,
    retrofit_emma_lastkv,
)
from gemma4_emma.eval import compare_fullkv_vs_lastkv
from gemma4_emma.export import export_edge_bundle
from gemma4_emma.inference import EmmaInferenceEngine, load_emma_bundle
from gemma4_emma.pruning import collect_mlp_activation_norms, prune_decoder_mlps
from gemma4_emma.train import TrainConfig, train_emma_distill


class _DemoMLP(nn.Module):
    def __init__(self, hidden: int, intermediate: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class _DemoGemma4(nn.Module):
    """Miniature Gemma-4-style hybrid model (6 layers: 4 sliding + 2 global, GQA, 4 norms)."""

    def __init__(self, vocab: int = 256, hidden: int = 64, intermediate: int = 128) -> None:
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
        layers = []
        for _ in range(6):
            layer = nn.Module()
            layer.input_layernorm = nn.RMSNorm(hidden, eps=1e-6)
            attn = nn.Module()
            attn.q_proj = nn.Linear(hidden, 64, bias=False)
            attn.k_proj = nn.Linear(hidden, 32, bias=False)
            attn.v_proj = nn.Linear(hidden, 32, bias=False)
            attn.o_proj = nn.Linear(64, hidden, bias=False)
            attn.q_norm = nn.RMSNorm(16, eps=1e-6)
            attn.k_norm = nn.RMSNorm(16, eps=1e-6)
            layer.self_attn = attn
            layer.post_attention_layernorm = nn.RMSNorm(hidden, eps=1e-6)
            layer.pre_feedforward_layernorm = nn.RMSNorm(hidden, eps=1e-6)
            layer.mlp = _DemoMLP(hidden, intermediate)
            layer.post_feedforward_layernorm = nn.RMSNorm(hidden, eps=1e-6)
            layers.append(layer)
        self.model.layers = nn.ModuleList(layers)
        self.model.norm = nn.RMSNorm(hidden, eps=1e-6)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None):
        del attention_mask
        h = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            h = h + layer.post_feedforward_layernorm(layer.mlp(layer.pre_feedforward_layernorm(h)))
        return SimpleNamespace(logits=self.lm_head(self.model.norm(h)))


def main() -> None:
    torch.manual_seed(7)
    device = torch.device("cpu")
    print("=== Gemma 4 Emma — Live End-to-End Train + Export + Inference Demo ===")

    # Structured repeating token pattern so we can watch recovery loss actually drop!
    pattern = torch.tensor([(i * 13 + 5) % 256 for i in range(32)], dtype=torch.long)
    batch_ids = torch.stack([pattern, torch.roll(pattern, 3)])
    loader = DataLoader(
        [{"input_ids": batch_ids[i], "attention_mask": torch.ones(32, dtype=torch.long), "labels": batch_ids[i]} for i in range(2)],
        batch_size=2,
    )

    base = _DemoGemma4()
    norms = collect_mlp_activation_norms(base, loader, device, max_batches=1)
    stats = prune_decoder_mlps(base, norms, keep_ratio=0.80)
    print(f"[1/5] Pruned {len(stats)} MLPs: {stats[0].dim_before} -> {stats[0].dim_after}")

    model = retrofit_emma_lastkv(
        base,
        EmmaLastKVConfig(
            enabled=True,
            chunk_size=8,
            sink_tokens=2,
            turboquant=TurboQuantConfig(enabled=True, k_bits=4, v_bits=3, use_hadamard=True),
        ),
    )
    rep = model.kv_memory_report(32768)
    print(f"[2/5] Retrofitted: donor=L{model.donor_layer}, 32K KV={rep['full_kv_mb']} MB -> {rep['lastkv_turboquant_mb']} MB ({rep['triple_kv_compression_x']}x smaller)")

    pre_cmp = compare_fullkv_vs_lastkv(model, loader, device)
    with tempfile.TemporaryDirectory() as td:
        run_dir = Path(td) / "run"
        logs = train_emma_distill(
            model,
            loader,
            TrainConfig(lr_backbone=5e-3, lr_adapters=1e-2, max_steps=15, warmup_steps=2, log_every=5, save_every=15, bf16=False, chunk_size=8),
            run_dir,
        )
        post_cmp = compare_fullkv_vs_lastkv(model, loader, device)
        print(f"[3/5] Distilled 15 steps: loss {logs[0]['loss']:.4f} -> {logs[-1]['loss']:.4f} | LastKV PPL {pre_cmp['lastkv_ppl']:.2f} -> {post_cmp['lastkv_ppl']:.2f}")

        bundle_dir = Path(td) / "edge_bundle"
        manifest = export_edge_bundle(model, bundle_dir)
        print(f"[4/5] Exported edge bundle: {json.loads(manifest.read_text())['format']}")

        # Reload into a fresh model instance and run incremental cached generation!
        reloaded = load_emma_bundle(bundle_dir, base_model=_DemoGemma4(intermediate=stats[0].dim_after), device=device)
        engine = EmmaInferenceEngine(reloaded)
        prompt = batch_ids[:1, :20]
        gen = engine.generate(prompt, max_new_tokens=12, temperature=0.0)
        print(f"[5/5] Reloaded & generated {gen.generated_tokens} tokens: {gen.token_ids[0, 20:].tolist()}")
        print(f"      prefill={gen.prefill_ms}ms  decode={gen.decode_ms}ms ({gen.decode_tps} tok/s)  cache={gen.cache_allocated_mb} MB")


if __name__ == "__main__":
    main()
