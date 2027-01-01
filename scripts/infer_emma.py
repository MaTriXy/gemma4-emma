#!/usr/bin/env python3
"""CLI inference runner for Gemma 4 Emma (PyTorch CUDA/MPS/CPU or Apple Silicon MLX)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gemma4_emma.inference import EmmaInferenceEngine, load_emma_bundle
from gemma4_emma.mlx_runtime import generate_emma_mlx


def main() -> None:
    parser = argparse.ArgumentParser(description="Run inference on a Gemma 4 Emma edge bundle.")
    parser.add_argument("--bundle", required=True, help="Path to exported edge bundle directory")
    parser.add_argument("--prompt", required=True, help="Input prompt text")
    parser.add_argument("--backend", choices=["torch", "mlx"], default="torch")
    parser.add_argument("--mlx-model-dir", default=None, help="Converted MLX weights dir (for --backend mlx)")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--device", default=None, help="cuda | mps | cpu")
    args = parser.parse_args()

    if args.backend == "mlx":
        res = generate_emma_mlx(
            args.mlx_model_dir or args.bundle,
            args.bundle,
            args.prompt,
            max_tokens=args.max_new_tokens,
            temp=args.temperature,
        )
        print(res["text"])
        return

    from transformers import AutoTokenizer

    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    dtype = torch.bfloat16 if device.type != "cpu" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.bundle)
    model = load_emma_bundle(args.bundle, device=device, dtype=dtype)
    engine = EmmaInferenceEngine(model)

    enc = tokenizer(args.prompt, return_tensors="pt").to(device)
    result = engine.generate(
        enc.input_ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        eos_token_id=tokenizer.eos_token_id,
    )
    decoded = tokenizer.decode(result.token_ids[0], skip_special_tokens=True)
    print(decoded)
    print(
        f"\n[emma-infer] prefill={result.prefill_ms}ms  decode={result.decode_ms}ms "
        f"({result.decode_tps} tok/s)  cache={result.cache_allocated_mb} MB"
    )


if __name__ == "__main__":
    main()
