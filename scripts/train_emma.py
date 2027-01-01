#!/usr/bin/env python3
"""End-to-end runner for Gemma 4 Emma: load -> prune -> LastKV + TurboQuant+ -> distill -> export."""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gemma4_emma.eval import compare_fullkv_vs_lastkv
from gemma4_emma.export import export_edge_bundle, export_mlx
from gemma4_emma.lastkv import EmmaLastKVConfig, retrofit_emma_lastkv
from gemma4_emma.pruning import collect_mlp_activation_norms, prune_decoder_mlps
from gemma4_emma.train import TrainConfig, train_emma_distill
from gemma4_emma.turboquant import TurboQuantConfig


def pick_device(requested: str | None = None) -> torch.device:
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _tokenize_chunks(dataset, tokenizer, seq_len: int, limit: int, field: str | None = None) -> list[dict]:
    bos_id = tokenizer.bos_token_id
    step = (seq_len - 1) if bos_id is not None else seq_len
    chunks: list[dict] = []
    buf: list[int] = []

    for ex in dataset:
        if field == "messages" or (field is None and "messages" in ex):
            msgs = ex.get("messages") or []
            if not msgs:
                continue
            if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
                text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            else:
                text = "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in msgs)
        else:
            key = field or "text"
            text = ex.get(key) or ex.get("text") or ex.get("content") or ""
        if not text or not text.strip():
            continue

        ids = tokenizer(text, add_special_tokens=False).input_ids
        if not ids:
            continue
        buf.extend(ids)
        while len(buf) >= step:
            piece = torch.tensor(buf[:step], dtype=torch.long)
            buf = buf[step:]
            c = torch.cat([torch.tensor([bos_id], dtype=torch.long), piece], dim=0) if bos_id is not None else piece
            chunks.append({"input_ids": c, "attention_mask": torch.ones_like(c), "labels": c.clone()})
            if len(chunks) >= limit:
                return chunks
    return chunks


def _collate(batch: list[dict]) -> dict[str, torch.Tensor]:
    return {k: torch.stack([b[k] for b in batch]) for k in batch[0]}


def _set_trainable_global_attn_and_adapters(model: torch.nn.Module) -> tuple[int, int]:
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Gemma 4 Emma (Prune + LastKV + TurboQuant+ QAT).")
    parser.add_argument("--config", required=True, help="Path to YAML config (e.g. configs/gemma4_e2b_emma_it.yaml)")
    parser.add_argument("--device", default=None, help="cuda | mps | cpu (auto-detected if omitted)")
    parser.add_argument("--max-steps", type=int, default=None, help="Override train.max_steps")
    parser.add_argument("--grad-accum", type=int, default=None, help="Override train.grad_accum")
    parser.add_argument("--prune-keep-ratio", type=float, default=None, help="Override prune_keep_ratio (1.0 = unpruned)")
    parser.add_argument("--run-name", default=None, help="Override run_name")
    parser.add_argument("--global-attn-only", action="store_true", help="Train only global self_attn + lastkv_adapters")
    parser.add_argument("--bundle-out", default=None, help="Override exported edge bundle directory")
    parser.add_argument("--mlx-out", default=None, help="Optional MLX 4-bit export directory")
    parser.add_argument("--skip-train", action="store_true", help="Only prune + retrofit + report KV stats")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    device = pick_device(args.device)
    out_dir = Path(cfg.get("output_dir", "outputs")) / (args.run_name or cfg.get("run_name", "gemma4_emma"))
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[emma] device={device}  model={cfg['model_id']}  out={out_dir}", flush=True)

    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = getattr(torch, cfg.get("torch_dtype", "bfloat16")) if device.type != "cpu" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"])
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(cfg["model_id"], torch_dtype=dtype).to(device)

    seq_len = int(cfg.get("seq_len", 1024))
    ds_name = cfg.get("dataset", "Salesforce/wikitext")
    ds_subset = cfg.get("dataset_subset", None)
    ds_split = cfg.get("dataset_split", "train")
    ds_field = cfg.get("dataset_field", None)
    max_train_chunks = int(cfg.get("max_train_chunks", 512))
    max_eval_chunks = int(cfg.get("max_eval_chunks", 8))

    print(f"[emma] Loading {ds_name} (subset={ds_subset}, split={ds_split}, field={ds_field})...", flush=True)
    if ds_subset:
        train_ds = load_dataset(ds_name, ds_subset, split=ds_split, streaming=True)
    else:
        train_ds = load_dataset(ds_name, split=ds_split, streaming=True)

    all_chunks = _tokenize_chunks(train_ds, tokenizer, seq_len, max_train_chunks + max_eval_chunks, field=ds_field)
    eval_chunks = all_chunks[-max_eval_chunks:] if len(all_chunks) > max_eval_chunks else all_chunks[:max_eval_chunks]
    train_chunks = all_chunks[:-max_eval_chunks] if len(all_chunks) > max_eval_chunks else all_chunks
    print(f"[emma] Prepared {len(train_chunks)} train chunks and {len(eval_chunks)} eval chunks (seq_len={seq_len})", flush=True)

    train_loader = DataLoader(train_chunks, batch_size=int(cfg.get("batch_size", 1)), shuffle=True, collate_fn=_collate)
    eval_loader = DataLoader(eval_chunks, batch_size=1, shuffle=False, collate_fn=_collate)

    # 1. Optional structured MLP pruning
    keep_ratio = float(args.prune_keep_ratio if args.prune_keep_ratio is not None else cfg.get("prune_keep_ratio", 0.80))
    if keep_ratio < 1.0:
        norms = collect_mlp_activation_norms(base_model, train_loader, device, max_batches=int(cfg.get("calib_batches", 16)))
        stats = prune_decoder_mlps(base_model, norms, keep_ratio=keep_ratio)
        base_model.to(device)
        print(f"[emma] pruned {len(stats)} MLPs to keep_ratio={keep_ratio:.2f}", flush=True)
        del norms
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

    # 2. LastKV + TurboQuant+ donor QAT retrofit
    lkv_raw = cfg.get("lastkv", {})
    tq_raw = lkv_raw.get("turboquant", {})
    lkv_cfg = EmmaLastKVConfig(
        enabled=True,
        chunk_size=int(lkv_raw.get("chunk_size", 256)),
        sink_tokens=int(lkv_raw.get("sink_tokens", 4)),
        donor_layer_idx=lkv_raw.get("donor_layer_idx", None),
        cross_head=bool(lkv_raw.get("cross_head", False)),
        turboquant=TurboQuantConfig(
            enabled=bool(tq_raw.get("enabled", True)),
            k_bits=int(tq_raw.get("k_bits", 4)),
            v_bits=int(tq_raw.get("v_bits", 3)),
            use_hadamard=bool(tq_raw.get("use_hadamard", True)),
        ),
    )
    model = retrofit_emma_lastkv(base_model, lkv_cfg)
    rep_128k = model.kv_memory_report(131072)
    print(
        f"[emma] donor=L{model.donor_layer} ({len(model.global_layers)} global -> 1), "
        f"128K KV={rep_128k['lastkv_turboquant_mb']} MB ({rep_128k['triple_kv_compression_x']}x)",
        flush=True,
    )

    if args.global_attn_only or device.type == "mps":
        trainable, total = _set_trainable_global_attn_and_adapters(model)
        print(f"[emma] trainable={trainable:,}/{total:,} ({100.0 * trainable / total:.2f}%)", flush=True)

    # 3. Same-weight self-distillation recovery
    if not args.skip_train:
        t_raw = dict(cfg.get("train", {}))
        t_raw.setdefault("chunk_size", lkv_cfg.chunk_size)
        t_raw.setdefault("log_every", 1)
        t_raw.setdefault("save_final", False)
        if args.max_steps is not None:
            t_raw["max_steps"] = args.max_steps
            t_raw["warmup_steps"] = min(int(t_raw.get("warmup_steps", 20)), max(1, args.max_steps // 10))
            t_raw["save_every"] = args.max_steps + 1
        if args.grad_accum is not None:
            t_raw["grad_accum"] = args.grad_accum
        train_cfg = TrainConfig(**{k: v for k, v in t_raw.items() if k in TrainConfig.__dataclass_fields__})
        logs = train_emma_distill(model, train_loader, train_cfg, out_dir)
        if logs:
            print(
                f"[emma] distill complete: loss {logs[0]['loss']:.4f} -> {logs[-1]['loss']:.4f} "
                f"(kl {logs[0]['kl_loss']:.4f} -> {logs[-1]['kl_loss']:.4f})",
                flush=True,
            )

    # 4. Eval + edge bundle export
    metrics = compare_fullkv_vs_lastkv(model, eval_loader, device, max_batches=8)
    (out_dir / "eval_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    bundle_dir = Path(args.bundle_out) if args.bundle_out else (out_dir / "edge_bundle")
    manifest = export_edge_bundle(model, bundle_dir, tokenizer=tokenizer)
    print(f"[emma] done — PPL delta={metrics['ppl_delta']:+.4f}, bundle={manifest}", flush=True)

    if args.mlx_out:
        mlx_dir = Path(args.mlx_out)
        del model, base_model
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()
        print(f"[emma] Converting bundle to 4-bit MLX at {mlx_dir}...", flush=True)
        export_mlx(bundle_dir, mlx_dir, q_bits=4)
        print(f"[emma] MLX 4-bit export complete: {mlx_dir}", flush=True)


if __name__ == "__main__":
    main()
