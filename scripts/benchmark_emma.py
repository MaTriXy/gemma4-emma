#!/usr/bin/env python3
"""4-Arm Apples-to-Apples Benchmark for Gemma 4 Emma vs Untouched Baseline.

Compares on identical data, prompts, and hardware (CUDA / Apple Silicon MPS / CPU):
  - Arm 0: Baseline        (unpruned, Full-KV BF16)
  - Arm 1: Pruned Only     (20% MLP prune, Full-KV BF16)
  - Arm 2: Pruned + LastKV (20% MLP prune, 1-donor global KV BF16)
  - Arm 3: Emma Triple     (20% MLP prune, 1-donor LastKV + TurboQuant+ 4b K / 3b V)

Outputs a markdown comparison table and machine-readable JSON report.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gemma4_emma.eval import perplexity
from gemma4_emma.export import export_edge_bundle, export_mlx
from gemma4_emma.inference import EmmaInferenceEngine
from gemma4_emma.lastkv import EmmaLastKVConfig, retrofit_emma_lastkv
from gemma4_emma.pruning import collect_mlp_activation_norms, prune_decoder_mlps
from gemma4_emma.train import TrainConfig, train_emma_distill
from gemma4_emma.turboquant import TurboQuantConfig


def _pick_device(requested: str | None = None) -> torch.device:
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def _free_device_memory(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


def _param_stats(model: torch.nn.Module) -> tuple[int, float]:
    n_params = sum(p.numel() for p in model.parameters())
    weight_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024**2)
    return n_params, round(weight_mb, 2)


def _set_trainable_global_attn_and_adapters(model: torch.nn.Module) -> tuple[int, int]:
    """Freeze all weights except global-attention self_attn projections and lastkv_adapters."""
    for p in model.parameters():
        p.requires_grad_(False)
    for l_idx in model.global_layers:
        for p in model.backbone.layers[l_idx].self_attn.parameters():
            p.requires_grad_(True)
    for p in model.lastkv_adapters.parameters():
        p.requires_grad_(True)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def _snapshot_global_attn(model: torch.nn.Module) -> dict[int, dict[str, torch.Tensor]]:
    return {
        l_idx: {k: v.detach().cpu().clone() for k, v in model.backbone.layers[l_idx].self_attn.state_dict().items()}
        for l_idx in model.global_layers
    }


def _restore_global_attn(model: torch.nn.Module, snapshot: dict[int, dict[str, torch.Tensor]]) -> None:
    for l_idx, state in snapshot.items():
        layer_attn = model.backbone.layers[l_idx].self_attn
        device = next(layer_attn.parameters()).device
        layer_attn.load_state_dict({k: v.to(device) for k, v in state.items()})


@torch.no_grad()
def _bench_fullkv_generate(
    model: torch.nn.Module,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    eos_token_id: int | None = None,
) -> tuple[float, float, torch.Tensor]:
    """Simple reference timing for Full-KV greedy decode (matches EmmaInferenceEngine workload)."""
    model.eval()
    device = prompt_ids.device
    ids = prompt_ids.clone()

    t0 = time.perf_counter()
    out = model(input_ids=ids, force_full_kv=True)
    _sync_device(device)
    prefill_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    generated = 0
    for _ in range(max_new_tokens):
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        ids = torch.cat([ids, next_tok], dim=1)
        generated += 1
        if eos_token_id is not None and ids.size(0) == 1 and int(next_tok.item()) == eos_token_id:
            break
        if generated < max_new_tokens:
            out = model(input_ids=ids, force_full_kv=True)
    _sync_device(device)
    decode_ms = (time.perf_counter() - t1) * 1000.0
    decode_tps = round(generated / max(decode_ms / 1000.0, 1e-6), 2)
    return round(prefill_ms, 2), decode_tps, ids


@torch.no_grad()
def _generate_text_sample(
    model: torch.nn.Module,
    tokenizer: Any,
    sample_prompt_ids: torch.Tensor,
    *,
    force_full_kv: bool,
    max_new_tokens: int,
) -> str:
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if force_full_kv:
        _, _, out_ids = _bench_fullkv_generate(model, sample_prompt_ids, max_new_tokens, eos_token_id=eos_id)
    else:
        gen = EmmaInferenceEngine(model).generate(
            sample_prompt_ids,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            eos_token_id=eos_id,
        )
        out_ids = gen.token_ids
    new_tokens = out_ids[0, sample_prompt_ids.size(1) :].detach().cpu()
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def _evaluate_arm(
    name: str,
    model: torch.nn.Module,
    eval_loader: DataLoader,
    prompt_ids: torch.Tensor,
    device: torch.device,
    *,
    force_full_kv: bool,
    max_new_tokens: int,
    kv_mode: str,
) -> dict[str, Any]:
    n_params, weight_mb = _param_stats(model)
    ppl = perplexity(model, eval_loader, device, force_full_kv=force_full_kv, max_batches=8)
    rep_32k = model.kv_memory_report(32768)
    rep_128k = model.kv_memory_report(131072)

    if kv_mode == "full":
        kv_32k, kv_128k = rep_32k["full_kv_mb"], rep_128k["full_kv_mb"]
        prefill_ms, decode_tps, _ = _bench_fullkv_generate(model, prompt_ids, max_new_tokens)
    else:
        kv_32k = rep_32k["lastkv_turboquant_mb"] if kv_mode == "triple" else rep_32k["lastkv_bf16_mb"]
        kv_128k = rep_128k["lastkv_turboquant_mb"] if kv_mode == "triple" else rep_128k["lastkv_bf16_mb"]
        gen = EmmaInferenceEngine(model).generate(prompt_ids, max_new_tokens=max_new_tokens, temperature=0.0)
        prefill_ms, decode_tps = gen.prefill_ms, gen.decode_tps

    return {
        "arm": name,
        "params": n_params,
        "weight_mb": weight_mb,
        "ppl": round(ppl, 4),
        "donor_layer": int(model.donor_layer),
        "kv_32k_mb": kv_32k,
        "kv_128k_mb": kv_128k,
        "prefill_ms": prefill_ms,
        "decode_tps": decode_tps,
    }


def _format_markdown_table(rows: list[dict[str, Any]]) -> str:
    base_ppl = rows[0]["ppl"]
    base_kv128 = max(rows[0]["kv_128k_mb"], 1e-6)
    lines = [
        "| Arm | Params | Weight (MB) | PPL | ΔPPL vs Base | 32K KV (MB) | 128K KV (MB) | KV Savings | Prefill (ms) | Decode (tok/s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        dppl = r["ppl"] - base_ppl
        comp = base_kv128 / max(r["kv_128k_mb"], 1e-6)
        lines.append(
            f"| {r['arm']} | {r['params']:,} | {r['weight_mb']:.2f} | {r['ppl']:.3f} | "
            f"{dppl:+.3f} | {r['kv_32k_mb']:.2f} | {r['kv_128k_mb']:.2f} | {comp:.2f}× | "
            f"{r['prefill_ms']:.1f} | {r['decode_tps']:.1f} |"
        )
    return "\n".join(lines)


def _dir_size_mb(path: Path) -> float:
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / (1024**2), 2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 4-arm Emma vs Baseline benchmark.")
    parser.add_argument("--model-id", default="google/gemma-4-E2B-it", help="HF model id (ignored with --demo)")
    parser.add_argument("--demo", action="store_true", help="Run fast synthetic 6-layer Gemma-4 demo benchmark on CPU")
    parser.add_argument("--device", default=None, help="cuda | mps | cpu")
    parser.add_argument("--prune-keep-ratio", type=float, default=0.80)
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--distill-steps", type=int, default=50)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument(
        "--sample-prompt",
        default="Explain in two sentences why KV cache compression matters for running large language models on edge devices.",
        help="Prompt for qualitative Arm 0 vs Arm 3 text generation comparison",
    )
    parser.add_argument(
        "--export-mlx-dir",
        default=None,
        help="Optional directory to export Arm 3 edge bundle + 4-bit MLX checkpoint and run MLX inference check",
    )
    parser.add_argument("--out", default="outputs/benchmark_results.json")
    args = parser.parse_args()

    device = _pick_device(args.device)
    torch.manual_seed(42)
    tokenizer = None
    sample_prompt_ids: torch.Tensor | None = None
    sample_formatted_prompt: str | None = None

    if args.demo:
        from scripts.demo_train_and_infer import _DemoGemma4

        args.chunk_size = 8
        args.seq_len = 32
        args.max_new_tokens = 12
        pattern = torch.tensor([(i * 13 + 5) % 256 for i in range(args.seq_len)], dtype=torch.long)
        batch_ids = torch.stack([pattern, torch.roll(pattern, 3)])
        train_loader = DataLoader(
            [{"input_ids": batch_ids[i], "attention_mask": torch.ones(args.seq_len, dtype=torch.long), "labels": batch_ids[i]} for i in range(2)],
            batch_size=2,
        )
        eval_loader = train_loader
        prompt_ids = batch_ids[:1, :20].to(device)
        base_raw = _DemoGemma4().to(device)
    else:
        from datasets import load_dataset
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype = torch.bfloat16 if device.type != "cpu" else torch.float32
        print(f"[setup] Loading tokenizer & model {args.model_id} on {device} ({dtype})...", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(args.model_id)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        bos_id = tokenizer.bos_token_id
        base_raw = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=dtype).to(device)

        def _make_loader(split: str, limit: int) -> DataLoader:
            ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
            text = "\n\n".join(x["text"] for x in ds if x["text"] and x["text"].strip())
            ids = tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids[0]
            rows = []
            step = (args.seq_len - 1) if bos_id is not None else args.seq_len
            for i in range(0, ids.numel() - step, step):
                chunk = ids[i : i + step].clone()
                if bos_id is not None:
                    c = torch.cat([torch.tensor([bos_id], dtype=torch.long), chunk], dim=0)
                else:
                    c = chunk
                rows.append({"input_ids": c, "attention_mask": torch.ones_like(c), "labels": c.clone()})
                if len(rows) >= limit:
                    break
            return DataLoader(
                rows,
                batch_size=1,
                shuffle=(split == "train"),
                collate_fn=lambda b: {k: torch.stack([x[k] for x in b]) for k in b[0]},
            )

        print(f"[setup] Building Salesforce/wikitext (wikitext-2-raw-v1) loaders (bos_id={bos_id})...", flush=True)
        train_loader = _make_loader("train", limit=64)
        eval_loader = _make_loader("test", limit=8)
        prompt_ids = next(iter(eval_loader))["input_ids"][:, : min(256, args.seq_len)].to(device)

        if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
            sample_formatted_prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": args.sample_prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
            sample_prompt_ids = tokenizer(sample_formatted_prompt, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
            if bos_id is not None and int(sample_prompt_ids[0, 0].item()) != bos_id:
                sample_prompt_ids = torch.cat([torch.tensor([[bos_id]], device=device, dtype=torch.long), sample_prompt_ids], dim=1)
        else:
            sample_formatted_prompt = args.sample_prompt
            sample_prompt_ids = tokenizer(sample_formatted_prompt, add_special_tokens=True, return_tensors="pt").input_ids.to(device)

    results: list[dict[str, Any]] = []
    samples: dict[str, Any] = {"prompt": args.sample_prompt}
    mlx_report: dict[str, Any] | None = None

    # ── Arm 0: Untouched Baseline (Full-KV BF16) ────────────────────────────
    print("\n[Arm 0] Evaluating Untouched Baseline (Full-KV BF16)...", flush=True)
    arm0 = retrofit_emma_lastkv(
        base_raw,
        EmmaLastKVConfig(chunk_size=args.chunk_size, turboquant=TurboQuantConfig(enabled=False)),
    )
    res0 = _evaluate_arm("0. Baseline (Full-KV)", arm0, eval_loader, prompt_ids, device, force_full_kv=True, max_new_tokens=args.max_new_tokens, kv_mode="full")
    results.append(res0)
    print(f"[Arm 0] PPL={res0['ppl']:.3f} | 128K KV={res0['kv_128k_mb']:.2f} MB | prefill={res0['prefill_ms']:.1f}ms | decode={res0['decode_tps']:.1f} tok/s", flush=True)
    if tokenizer is not None and sample_prompt_ids is not None:
        samples["arm0_baseline"] = _generate_text_sample(arm0, tokenizer, sample_prompt_ids, force_full_kv=True, max_new_tokens=args.max_new_tokens)
        print(f"[Arm 0] Sample: {samples['arm0_baseline']}", flush=True)

    # Collect Wanda activation norms before releasing Arm 0 wrapper, then prune in-place (no deepcopy!)
    print(f"\n[Prune] Collecting Wanda MLP activation norms & pruning keep_ratio={args.prune_keep_ratio}...", flush=True)
    norms = collect_mlp_activation_norms(base_raw, train_loader, device, max_batches=8)
    prune_stats = prune_decoder_mlps(base_raw, norms, keep_ratio=args.prune_keep_ratio)
    base_raw.to(device)
    print(f"[Prune] Pruned {len(prune_stats)} MLP layers (e.g. {prune_stats[0].dim_before} -> {prune_stats[0].dim_after})", flush=True)
    del arm0, norms
    _free_device_memory(device)

    # ── Arm 1: Pruned Only (Full-KV BF16) ───────────────────────────────────
    print("\n[Arm 1] Evaluating Pruned Only (20% Wanda MLP prune, Full-KV BF16)...", flush=True)
    arm1 = retrofit_emma_lastkv(
        base_raw,
        EmmaLastKVConfig(chunk_size=args.chunk_size, turboquant=TurboQuantConfig(enabled=False)),
    )
    res1 = _evaluate_arm("1. Pruned (Full-KV)", arm1, eval_loader, prompt_ids, device, force_full_kv=True, max_new_tokens=args.max_new_tokens, kv_mode="full")
    results.append(res1)
    print(f"[Arm 1] PPL={res1['ppl']:.3f} | 128K KV={res1['kv_128k_mb']:.2f} MB | prefill={res1['prefill_ms']:.1f}ms | decode={res1['decode_tps']:.1f} tok/s", flush=True)

    # Snapshot pristine pruned global-attention weights on CPU so Arm 3 starts identically to Arm 2
    pruned_global_attn_snapshot = _snapshot_global_attn(arm1)
    del arm1
    _free_device_memory(device)

    with tempfile.TemporaryDirectory() as td:
        # ── Arm 2: Pruned + LastKV (BF16 donor) ─────────────────────────────
        print(f"\n[Arm 2] Building Pruned + LastKV (BF16 donor) + {args.distill_steps}-step DeepChunk KL distill...", flush=True)
        arm2 = retrofit_emma_lastkv(
            base_raw,
            EmmaLastKVConfig(chunk_size=args.chunk_size, turboquant=TurboQuantConfig(enabled=False)),
        )
        if args.distill_steps > 0:
            trainable, total = _set_trainable_global_attn_and_adapters(arm2)
            print(f"[Arm 2] donor=L{arm2.donor_layer} | trainable={trainable:,}/{total:,} ({100.0 * trainable / total:.2f}%)", flush=True)
            train_emma_distill(
                arm2,
                train_loader,
                TrainConfig(
                    lr_backbone=2e-4 if not args.demo else 5e-3,
                    lr_adapters=5e-4 if not args.demo else 1e-2,
                    max_steps=args.distill_steps,
                    warmup_steps=max(1, args.distill_steps // 10),
                    log_every=1,
                    save_every=args.distill_steps + 1,
                    save_final=False,
                    bf16=(device.type != "cpu"),
                    chunk_size=args.chunk_size,
                ),
                Path(td) / "arm2",
            )
        res2 = _evaluate_arm("2. Pruned + LastKV", arm2, eval_loader, prompt_ids, device, force_full_kv=False, max_new_tokens=args.max_new_tokens, kv_mode="lastkv")
        results.append(res2)
        print(f"[Arm 2] PPL={res2['ppl']:.3f} | 128K KV={res2['kv_128k_mb']:.2f} MB | prefill={res2['prefill_ms']:.1f}ms | decode={res2['decode_tps']:.1f} tok/s", flush=True)

        # Restore pristine pruned global-attention weights before Arm 3
        _restore_global_attn(arm2, pruned_global_attn_snapshot)
        del arm2, pruned_global_attn_snapshot
        _free_device_memory(device)

        # ── Arm 3: Gemma4-Emma (Pruned + LastKV + TurboQuant+ 4b K / 3b V) ──
        print(f"\n[Arm 3] Building Gemma4-Emma (Pruned + LastKV + TurboQuant+ 4b K / 3b V) + {args.distill_steps}-step DeepChunk KL distill...", flush=True)
        arm3 = retrofit_emma_lastkv(
            base_raw,
            EmmaLastKVConfig(chunk_size=args.chunk_size, turboquant=TurboQuantConfig(enabled=True, k_bits=4, v_bits=3, use_hadamard=True)),
        )
        if args.distill_steps > 0:
            trainable, total = _set_trainable_global_attn_and_adapters(arm3)
            print(f"[Arm 3] donor=L{arm3.donor_layer} | trainable={trainable:,}/{total:,} ({100.0 * trainable / total:.2f}%)", flush=True)
            train_emma_distill(
                arm3,
                train_loader,
                TrainConfig(
                    lr_backbone=2e-4 if not args.demo else 5e-3,
                    lr_adapters=5e-4 if not args.demo else 1e-2,
                    max_steps=args.distill_steps,
                    warmup_steps=max(1, args.distill_steps // 10),
                    log_every=1,
                    save_every=args.distill_steps + 1,
                    save_final=False,
                    bf16=(device.type != "cpu"),
                    chunk_size=args.chunk_size,
                ),
                Path(td) / "arm3",
            )
        res3 = _evaluate_arm("3. Emma (Prune+LastKV+TQ43)", arm3, eval_loader, prompt_ids, device, force_full_kv=False, max_new_tokens=args.max_new_tokens, kv_mode="triple")
        results.append(res3)
        print(f"[Arm 3] PPL={res3['ppl']:.3f} | 128K KV={res3['kv_128k_mb']:.2f} MB | prefill={res3['prefill_ms']:.1f}ms | decode={res3['decode_tps']:.1f} tok/s", flush=True)
        if tokenizer is not None and sample_prompt_ids is not None:
            samples["arm3_emma"] = _generate_text_sample(arm3, tokenizer, sample_prompt_ids, force_full_kv=False, max_new_tokens=args.max_new_tokens)
            print(f"[Arm 3] Sample: {samples['arm3_emma']}", flush=True)

        # Optional MLX 4-bit export & inference check
        if args.export_mlx_dir and not args.demo:
            export_root = Path(args.export_mlx_dir)
            bundle_dir = export_root / "hf_bundle"
            mlx_dir = export_root / "mlx_4bit"
            print(f"\n[MLX] Exporting Arm 3 edge bundle to {bundle_dir}...", flush=True)
            t_exp = time.perf_counter()
            export_edge_bundle(arm3, bundle_dir, tokenizer=tokenizer)
            # Free PyTorch MPS model before MLX conversion/inference
            del arm3, base_raw
            _free_device_memory(device)
            print(f"[MLX] Converting to 4-bit MLX checkpoint at {mlx_dir}...", flush=True)
            export_mlx(bundle_dir, mlx_dir, q_bits=4)
            from gemma4_emma.mlx_runtime import generate_emma_mlx

            t_gen = time.perf_counter()
            mlx_out = generate_emma_mlx(
                mlx_dir,
                bundle_dir,
                sample_formatted_prompt or args.sample_prompt,
                max_tokens=args.max_new_tokens,
                temp=0.0,
            )
            mlx_gen_s = round(time.perf_counter() - t_gen, 2)
            mlx_report = {
                "mlx_dir": str(mlx_dir),
                "q_bits": 4,
                "mlx_size_mb": _dir_size_mb(mlx_dir),
                "donor_layer": mlx_out["donor_layer"],
                "num_adapters": mlx_out["num_adapters"],
                "turboquant": mlx_out["turboquant"],
                "export_and_convert_s": round(time.perf_counter() - t_exp, 2),
                "generate_s": mlx_gen_s,
                "sample_output": mlx_out["text"].strip(),
            }
            print(f"[MLX] 4-bit size={mlx_report['mlx_size_mb']} MB | adapters={mlx_report['num_adapters']} | donor=L{mlx_report['donor_layer']}", flush=True)
            print(f"[MLX] Sample: {mlx_report['sample_output']}", flush=True)

    table = _format_markdown_table(results)
    print("\n" + table + "\n")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "device": str(device),
        "model": "demo" if args.demo else args.model_id,
        "config": {
            "prune_keep_ratio": args.prune_keep_ratio,
            "seq_len": args.seq_len,
            "chunk_size": args.chunk_size,
            "distill_steps": args.distill_steps,
            "max_new_tokens": args.max_new_tokens,
        },
        "arms": results,
    }
    if "arm0_baseline" in samples or "arm3_emma" in samples:
        payload["samples"] = samples
    if mlx_report is not None:
        payload["mlx_4bit_check"] = mlx_report
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved JSON report to {out_path}")


if __name__ == "__main__":
    main()
