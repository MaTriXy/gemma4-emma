"""Portable edge export for Apple Silicon (MLX), Android (llama.cpp), and Web."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import torch


def export_edge_bundle(
    model: torch.nn.Module,
    out_dir: str | Path,
    *,
    tokenizer=None,
    seq_lens: tuple[int, ...] = (8192, 32768, 131072),
) -> Path:
    """Export backbone weights + ``lastkv_alphas.safetensors`` + ``lastkv_edge_manifest.json``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    base = getattr(model, "base_model", model)
    if hasattr(base, "save_pretrained"):
        base.save_pretrained(out)
    else:
        torch.save(base.state_dict(), out / "model.pt")
    if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(out)

    if hasattr(model, "export_lastkv_adapters"):
        model.export_lastkv_adapters(out)

    kv_table = {str(s): model.kv_memory_report(s) for s in seq_lens} if hasattr(model, "kv_memory_report") else {}
    manifest = {
        "format": "gemma4-emma-v1",
        "artifacts": {
            "adapters": "lastkv_alphas.safetensors",
            "lastkv_config": "lastkv_config.json",
        },
        "kv_memory_table": kv_table,
        "runtime_targets": {
            "apple_silicon_ios": "mlx-lm / mlx-swift-lm (upstream TurboQuant PR #232) + DualSubspaceAdapter on donor global layer",
            "android_cross_platform": "llama.cpp (upstream Hadamard KV rotation PR #21038) + 1-donor global KV slot",
            "web": "WebGPU / ONNX Runtime Web with 2-zone LSE merge on global consumer layers",
        },
    }
    manifest_path = out / "lastkv_edge_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest_path


def export_mlx(model_dir: Path, out_dir: Path, q_bits: int = 4) -> Path:
    """Convert HF backbone checkpoint to Apple Silicon MLX format via ``mlx_lm convert``."""
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [sys.executable, "-m", "mlx_lm", "convert", "--hf-path", str(model_dir), "--mlx-path", str(out_dir), "-q", "--q-bits", str(q_bits)],
        check=True,
    )
    return out_dir


def export_gguf(model_dir: Path, out_dir: Path, llama_cpp_dir: Path, quant: str = "Q4_K_M") -> Path:
    """Convert HF backbone checkpoint to GGUF for Android / cross-platform ``llama.cpp``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fp16 = out_dir / "model-f16.gguf"
    quantized = out_dir / f"model-{quant}.gguf"
    convert = llama_cpp_dir / "convert_hf_to_gguf.py"
    if not convert.exists():
        raise FileNotFoundError(f"missing {convert}")
    subprocess.run(["python", str(convert), str(model_dir), "--outfile", str(fp16), "--outtype", "f16"], check=True)
    binary = llama_cpp_dir / "build" / "bin" / "llama-quantize"
    if not binary.exists():
        binary = shutil.which("llama-quantize") or str(binary)
    subprocess.run([str(binary), str(fp16), str(quantized), quant], check=True)
    return quantized
