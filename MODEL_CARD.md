---
language: [en]
license: apache-2.0
base_model: google/gemma-4-E2B-it
library_name: mlx
pipeline_tag: text-generation
tags: [gemma4, edge, kv-cache, mlx, apple-silicon, swift, quantization, long-context]
---

# Gemma 4 Emma

Gemma 4 Emma keeps all 5.11B parameters and shares one packed key-value (KV) history across seven global attention layers.
At 31,047 tokens on an Apple M1 Max, Emma used **18.11 MB** of global KV memory against **183.00 MB** for stock Gemma 4.

## At a glance

| Feature | Gemma 4 Emma |
|---|---|
| Base model | [google/gemma-4-E2B-it](https://huggingface.co/google/gemma-4-E2B-it) · Apache 2.0 |
| Use | Local English text generation on Apple Silicon |
| MLX weights | 2.35 GB on disk · 4-bit quantization · 4.501 bits/weight on average |
| Global KV cache | One donor layer · 4-bit keys · 3-bit values |
| At 31,047 tokens | 10.1× smaller global cache · 44.2 tok/s decode versus 83.6 tok/s for stock |
| Developer tools | Python MLX generation · Swift components · PyTorch training and evaluation |

## How it works

Stock Gemma 4 maintains three independent global KV histories. Emma uses LastKV to keep one.

1. **L14 stores the history.** TurboQuant+ rotates the donor vectors with a Walsh–Hadamard transform. It packs keys into 4 bits and values into 3 bits.
2. **L4 and L9 keep recent tokens locally.** Dual-Subspace Adapters map queries into L14’s space and map the attention results back. Each layer merges those results with local attention.
3. **L19, L24, L29 and L34 read the packed history directly.** MLX uses quantized matrix multiplication without expanding the entire history.

Sliding-window layers retain their own caches. Weight quantization and KV packing use separate settings.

## Memory savings

The first four rows show measured global KV allocations on Apple Metal. The last column shows the separate change in peak Metal memory.

| Prompt tokens | Stock Gemma 4 | Gemma 4 Emma | Stock / Emma | Peak Metal change |
|---:|---:|---:|---:|---:|
| 29 | 1.50 MB | 0.35 MB | 4.2× | — |
| 2,517 | 16.50 MB | 2.43 MB | 6.8× | −231 MB |
| 15,513 | 91.50 MB | 9.57 MB | 9.6× | −100 MB |
| 31,047 | 183.00 MB | 18.11 MB | 10.1× | — |

**128K projection.** At 131,072 tokens, the total KV budget falls from 774.00 MB to 65.00 MB (11.9×).
This calculation includes sliding windows and local buffers. It excludes model weights and temporary allocations.

## Quality benchmarks

### Zero-shot accuracy

| Configuration | ARC-Easy | HellaSwag | Mean |
|---|---:|---:|---:|
| Stock Gemma 4 | 77.0% | 49.0% | 63.0% |
| Emma with 20% MLP pruning and packed KV | 61.0% | 49.0% | 55.0% |
| **Gemma 4 Emma with full weights and packed KV** | **72.0%** | **58.0%** | **65.0%** |

Keeping all MLP channels raised the sample mean by 10 percentage points over pruning.
Against stock, Emma scored 5 points lower on ARC-Easy and 9 points higher on HellaSwag.
On the same unpruned Emma weights, switching from full KV to packed KV changed held-out perplexity (PPL) by −0.1128.

### What does donor packing cost?

Both WikiText-2 runs used the same 20% MLP pruning setting and 50 distillation steps.
Lower PPL indicates better next-token prediction.

| LastKV donor | WikiText-2 PPL | Projected 128K KV |
|---|---:|---:|
| BF16 keys and values | 34.300 | 263 MB |
| TurboQuant+ with 4-bit keys and 3-bit values | 35.182 | 65 MB |

Packing reduced the projected KV budget by **4.05×** for **+0.882 PPL** across eight test sequences.
PyTorch simulated quantization during this comparison. MLX stores packed values during generation.

## Apple Silicon throughput

Both models used MLX on an M1 Max at 4.501 bits/weight. All rates use tokens per second.

| Prompt tokens | Stock decode | Emma decode | Emma prefill |
|---:|---:|---:|---:|
| 29 | 114.1 | 115.7 | — |
| 2,517 | 106.1 | 82.4 | 3,232 |
| 15,513 | 95.6 | 58.9 | 3,057 |
| 31,047 | 83.6 | 44.2 | 2,619 |

Decode rates were similar at 29 tokens. For longer prompts, Emma used less cache memory and generated tokens more slowly.

## Quickstarts

### Python MLX on Apple Silicon

Install Git and uv. Use Python 3.10 or later. Start with the [source repository](https://github.com/MaTriXy/gemma4-emma).

```bash
git clone https://github.com/MaTriXy/gemma4-emma.git
cd gemma4-emma
uv sync --extra mlx

# Download the pre-exported 4-bit MLX weights + LastKV adapters
uv run hf download MaTriXy/gemma-4-E2B-it-emma-mlx-4bit --local-dir outputs/emma_hf
```

Generate text immediately using the downloaded weights and adapter bundle:

```bash
uv run --extra mlx python - <<'PY'
from gemma4_emma.mlx_runtime import generate_emma_mlx

result = generate_emma_mlx(
    mlx_model_dir="outputs/emma_hf",
    bundle_dir="outputs/emma_hf/edge_bundle",
    prompt="A key-value cache helps a language model by",
    max_tokens=64,
    temp=0.0,
)
print(result["text"])
print(result["kv_memory_mb"])
PY
```

To train and export your own checkpoint from scratch on Apple Silicon (requires BF16 support and unified memory):

```bash
uv sync --extra train --extra mlx
uv run --extra train --extra mlx python scripts/train_emma.py \
  --config configs/gemma4_e2b_emma_it_unpruned.yaml --device mps \
  --global-attn-only --max-steps 4 --grad-accum 1 --run-name quickstart \
  --bundle-out outputs/quickstart/edge_bundle --mlx-out outputs/quickstart/mlx_4bit
```

### Native Swift with EmmaMLX

Use Swift Package Manager with macOS 14+ or iOS 17+.
In Xcode, add the local `swift/` package and link the `EmmaMLX` product to your target.
Copy `lastkv_config.json` and `lastkv_alphas.safetensors` from the exported bundle into the app’s resource root.

```swift
import Foundation
import EmmaMLX

func inspectEmma() throws {
    guard let root = Bundle.main.resourceURL else { throw CocoaError(.fileNoSuchFile) }
    let (config, adapters) = try loadEmmaAdapters(from: root)
    print("Donor", config.donor_layer, "Readers", adapters.keys.sorted())
}
```

Call `try inspectEmma()` from a throwing context. Expect donor 14 and readers 4 and 9.
The package supplies adapters and a packed cache. Your app supplies the model and generation loop.

### Google Colab with PyTorch

Select a high-memory GPU with BF16 support. Run these cells in a fresh notebook.

```python
!git clone https://github.com/MaTriXy/gemma4-emma.git /content/gemma4-emma
%cd /content/gemma4-emma
%pip install -q -e '.[train]' 'transformers>=5.20.2'
```

```python
import torch
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
!python scripts/train_emma.py --config configs/gemma4_e2b_emma_it_unpruned.yaml --device cuda --global-attn-only --max-steps 4 --grad-accum 1 --run-name colab
!python scripts/infer_emma.py --backend torch --device cuda --bundle outputs/colab/edge_bundle --prompt "A key-value cache helps by" --max-new-tokens 32
```

Save `outputs/colab/` before the runtime disconnects. It contains the bundle, training log and held-out metrics.

## Evaluation notes

- The zero-shot test used BF16 on PyTorch MPS with `--limit 100` per task. It sampled ARC-Easy test and HellaSwag validation. The mean gives both tasks equal weight.
- These small samples do not establish a general accuracy advantage or long-context retrieval quality.
- Metal measurements cover 29 through 31,047 tokens. The 128K projection uses exact cache geometry. No 128K timing was measured.
- See the [benchmark records](https://github.com/MaTriXy/gemma4-emma/tree/main/benchmarks) and [illustrated report](https://github.com/MaTriXy/gemma4-emma/blob/main/docs/emma_showcase_report.html).

## License

Gemma 4 Emma uses the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).
Google provides the [base model](https://huggingface.co/google/gemma-4-E2B-it) under the same license.
