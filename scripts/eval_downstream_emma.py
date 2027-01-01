#!/usr/bin/env python3
"""Zero-shot downstream multiple-choice evaluator for Gemma 4 Emma (ARC-Easy, PIQA, HellaSwag).

Scores each candidate completion by length-normalized log-likelihood directly
through ``EmmaLastKVCausalLM`` (``force_full_kv=True`` vs ``False``) so every
arm is evaluated identically with zero external harness wrapper fragility.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gemma4_emma.inference import load_emma_bundle
from gemma4_emma.lastkv import EmmaLastKVConfig, retrofit_emma_lastkv
from gemma4_emma.turboquant import TurboQuantConfig


@torch.no_grad()
def _score_continuation(
    model: torch.nn.Module,
    tokenizer,
    prompt: str,
    continuation: str,
    device: torch.device,
    *,
    force_full_kv: bool,
) -> float:
    """Return length-normalized log-likelihood of ``continuation`` given ``prompt``."""
    p_ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids[0]
    full_ids = tokenizer(prompt + continuation, add_special_tokens=False, return_tensors="pt").input_ids[0]
    bos_id = getattr(tokenizer, "bos_token_id", None)
    if bos_id is not None:
        bos = torch.tensor([bos_id], dtype=torch.long)
        if p_ids.numel() == 0 or int(p_ids[0].item()) != bos_id:
            p_ids = torch.cat([bos, p_ids], dim=0)
        if full_ids.numel() == 0 or int(full_ids[0].item()) != bos_id:
            full_ids = torch.cat([bos, full_ids], dim=0)
    if full_ids.numel() <= p_ids.numel():
        return -1e9
    ids = full_ids.unsqueeze(0).to(device)
    logits = model(input_ids=ids, force_full_kv=force_full_kv).logits[0]  # [S, V]
    logp = F.log_softmax(logits[:-1].float(), dim=-1)
    targets = full_ids[1:].to(device)
    start = max(0, p_ids.numel() - 1)
    cont_lp = logp[start:].gather(-1, targets[start:].unsqueeze(-1)).squeeze(-1)
    return float(cont_lp.mean().item())


def _load_task_examples(task: str, limit: int) -> list[tuple[str, list[str], int]]:
    from datasets import load_dataset

    items: list[tuple[str, list[str], int]] = []
    if task == "arc_easy":
        ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
        for ex in ds.select(range(min(limit, len(ds)))):
            labels = ex["choices"]["label"]
            texts = ex["choices"]["text"]
            if ex["answerKey"] not in labels:
                continue
            gold = labels.index(ex["answerKey"])
            items.append((f"Question: {ex['question']}\nAnswer:", [f" {t}" for t in texts], gold))
    elif task == "arc_challenge":
        ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
        for ex in ds.select(range(min(limit, len(ds)))):
            labels = ex["choices"]["label"]
            texts = ex["choices"]["text"]
            if ex["answerKey"] not in labels:
                continue
            gold = labels.index(ex["answerKey"])
            items.append((f"Question: {ex['question']}\nAnswer:", [f" {t}" for t in texts], gold))
    elif task == "hellaswag":
        ds = load_dataset("Rowan/hellaswag", split="validation")
        for ex in ds.select(range(min(limit, len(ds)))):
            if not str(ex["label"]).isdigit():
                continue
            items.append((ex["ctx"], [f" {e}" for e in ex["endings"]], int(ex["label"])))
    else:
        raise ValueError(f"Unsupported task {task!r}; choose from arc_easy, arc_challenge, hellaswag")
    return items


def evaluate_tasks(
    model: torch.nn.Module,
    tokenizer,
    tasks: list[str],
    device: torch.device,
    *,
    force_full_kv: bool,
    limit: int = 50,
) -> dict[str, dict[str, Any]]:
    model.eval()
    results: dict[str, dict[str, Any]] = {}
    for task in tasks:
        examples = _load_task_examples(task, limit=limit)
        correct = 0
        for prompt, choices, gold in examples:
            scores = [
                _score_continuation(model, tokenizer, prompt, c, device, force_full_kv=force_full_kv)
                for c in choices
            ]
            if int(max(range(len(scores)), key=lambda i: scores[i])) == gold:
                correct += 1
        acc = correct / max(1, len(examples))
        results[task] = {"accuracy": round(acc * 100.0, 2), "correct": correct, "total": len(examples)}
        print(f"[eval] {task:14s} (full_kv={force_full_kv}): {results[task]['accuracy']:5.2f}% ({correct}/{len(examples)})")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-shot downstream benchmark for Gemma 4 Emma.")
    parser.add_argument("--model-id", default="google/gemma-4-E2B-it", help="HF model id or local checkpoint")
    parser.add_argument("--bundle", default=None, help="Optional exported Emma edge bundle dir")
    parser.add_argument("--tasks", default="arc_easy,hellaswag", help="Comma-separated tasks")
    parser.add_argument("--limit", type=int, default=50, help="Examples per task")
    parser.add_argument("--device", default=None, help="cuda | mps | cpu")
    parser.add_argument("--force-full-kv", action="store_true")
    parser.add_argument("--out", default="benchmarks/downstream_eval.json")
    args = parser.parse_args()

    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.bfloat16 if device.type != "cpu" else torch.float32
    src = args.bundle or args.model_id
    tokenizer = AutoTokenizer.from_pretrained(src)
    if args.bundle:
        model = load_emma_bundle(args.bundle, device=device, dtype=dtype)
    else:
        base = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=dtype).to(device)
        model = retrofit_emma_lastkv(base, EmmaLastKVConfig(chunk_size=256, turboquant=TurboQuantConfig(enabled=False)))

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    res = evaluate_tasks(model, tokenizer, tasks, device, force_full_kv=args.force_full_kv, limit=args.limit)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"source": src, "force_full_kv": args.force_full_kv, "tasks": res}, indent=2) + "\n")
    print(f"Saved downstream results to {out_path}")


if __name__ == "__main__":
    main()
