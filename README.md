# Gemma 4 Emma

Run [Gemma 4 E2B IT](https://huggingface.co/google/gemma-4-E2B-it) on Apple Silicon with one packed KV history for seven global attention layers.
Emma keeps all 5.11B parameters. The 4-bit MLX weights occupy **2.35 GB** on disk at 4.501 bits/weight.

At 31,047 tokens on an M1 Max, Emma used **10.1× less global KV memory**.
The trade-off was slower decoding at long prompts, from 83.6 to 44.2 tokens per second.

[Model card](MODEL_CARD.md) · [Illustrated benchmark report](docs/emma_showcase_report.html) · [Launch posts](docs/LAUNCH_POSTS.md)

## Apple Silicon benchmarks

Apple Metal measurements compare stock Gemma 4 and Emma at the same MLX weight precision.

| Prompt tokens | Stock global KV | Emma global KV | Stock / Emma | Stock decode | Emma decode |
|---:|---:|---:|---:|---:|---:|
| 29 | 1.50 MB | 0.35 MB | 4.2× | 114.1 tok/s | 115.7 tok/s |
| 2,517 | 16.50 MB | 2.43 MB | 6.8× | 106.1 tok/s | 82.4 tok/s |
| 15,513 | 91.50 MB | 9.57 MB | 9.6× | 95.6 tok/s | 58.9 tok/s |
| 31,047 | 183.00 MB | 18.11 MB | 10.1× | 83.6 tok/s | 44.2 tok/s |

At 2,517 tokens, Emma reduced peak Metal memory by 231 MB. At 15,513 tokens, it reduced peak memory by 100 MB.

**128K projection.** Exact cache geometry gives a total KV budget of 774.00 MB for stock and 65.00 MB for Emma (11.9×).
This estimate includes sliding windows and local buffers. Direct measurements stopped at 31,047 tokens.

## How Emma shares the cache

- LastKV keeps the full history in L14. TurboQuant+ packs each key at 4 bits and each value at 3 bits per component.
- L4 and L9 keep local windows. Dual-Subspace Adapters let them query L14 for older tokens.
- L19, L24, L29 and L34 read the packed history directly with quantized matrix multiplication.

### Why keep the full weights?

The zero-shot evaluation used 100 examples per task with BF16 on PyTorch MPS.

| Configuration | ARC-Easy | HellaSwag | Mean |
|---|---:|---:|---:|
| [Stock Gemma 4](benchmarks/downstream_arm0.json) | 77.0% | 49.0% | 63.0% |
| [Emma with 20% MLP pruning](benchmarks/downstream_arm3.json) | 61.0% | 49.0% | 55.0% |
| [Gemma 4 Emma with full weights](benchmarks/downstream_arm3_unpruned.json) | 72.0% | 58.0% | 65.0% |

Both Emma runs used packed KV. Keeping all MLP channels improved the sample mean by 10 percentage points.
The small samples leave the broader accuracy comparison open.

A separate [WikiText-2 experiment](benchmarks/gemma4_e2b_4arm_m1max.json) held pruning at 20% for both runs.
Packing the BF16 LastKV donor reduced projected 128K KV from 263 MB to 65 MB (4.05×).
Perplexity rose from 34.300 to 35.182 (+0.882).

## Install

Use Python 3.10+ and uv. Run the examples from the repository root.

```bash
git clone https://github.com/MaTriXy/gemma4-emma.git
cd gemma4-emma
uv sync --extra train
```

## Generate with Python MLX

Use an Apple Silicon Mac with BF16 support. The example downloads Gemma 4 and UltraChat, trains for four steps and exports matching files.
Skip training if you already have an Emma bundle and its converted MLX weights.
Choose a fresh output path because the converter replaces the MLX directory.

```bash
uv run --extra train --extra mlx python scripts/train_emma.py \
  --config configs/gemma4_e2b_emma_it_unpruned.yaml --device mps \
  --global-attn-only --max-steps 4 --grad-accum 1 --run-name quickstart \
  --bundle-out outputs/quickstart/edge_bundle --mlx-out outputs/quickstart/mlx_4bit
```

```bash
uv run --extra mlx python scripts/infer_emma.py --backend mlx \
  --bundle outputs/quickstart/edge_bundle --mlx-model-dir outputs/quickstart/mlx_4bit \
  --prompt "A key-value cache helps a language model by" --max-new-tokens 64
```

The short run demonstrates the workflow. Use the full training schedule for evaluation.

## Add EmmaMLX to a Swift app

Use Swift 5.10+ with macOS 14+ or iOS 17+. For an app package beside this checkout, add the local dependency in `Package.swift`.

```swift
.package(path: "../gemma4-emma/swift")
```

Add the product to your app target’s dependencies.

```swift
.product(name: "EmmaMLX", package: "swift")
```

The package provides native adapter loading and packed cache operations. Your app provides the generation loop.
See the [Swift example](MODEL_CARD.md#native-swift-with-emmamlx) for resource setup and adapter loading.

## Train and evaluate with PyTorch

Use a BF16-capable CUDA GPU. The unpruned configuration trains global attention and adapters for 160 steps with the command below.
For Apple Silicon, replace `cuda` with `mps` in all three commands.

```bash
uv run --extra train python scripts/train_emma.py \
  --config configs/gemma4_e2b_emma_it_unpruned.yaml --device cuda \
  --global-attn-only --run-name emma

uv run --extra train python scripts/eval_downstream_emma.py \
  --model-id google/gemma-4-E2B-it --force-full-kv --device cuda \
  --limit 100 --out outputs/stock.json

uv run --extra train python scripts/eval_downstream_emma.py \
  --bundle outputs/emma/edge_bundle --device cuda \
  --limit 100 --out outputs/emma.json
```

Compare the two JSON files for task accuracy. See `outputs/emma/eval_metrics.json` for the same-weight perplexity comparison.
PyTorch simulates donor quantization. Use MLX to measure packed cache memory.

## Repository layout

| Directory | Contents |
|---|---|
| [gemma4_emma/](gemma4_emma/) | LastKV, TurboQuant+, MLX inference, PyTorch training and export |
| [configs/](configs/) | Model and training settings |
| [scripts/](scripts/) | Training, inference and evaluation commands |
| [swift/](swift/) | EmmaMLX package and Swift tests |
| [tests/](tests/) | Python tests |
| [benchmarks/](benchmarks/) | Accuracy and perplexity records |
| [docs/](docs/) | Usage examples and benchmark report |
| [notebooks/](notebooks/) | Colab notebook |

## License

Gemma 4 Emma and the Google base model use the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).
