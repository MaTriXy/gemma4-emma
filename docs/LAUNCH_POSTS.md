# Gemma 4 Emma — Launch Posts (Powered by `marketingskills`)

Built using the `social`, `launch`, and `image` frameworks from `MaTriXy/marketingskills` (xAI open-sourced X algorithm + LinkedIn reach rules).

## Visual Assets to Attach

1. **Hero visual (Slide 1 / Tweet 1):** `docs/assets/gemma4_emma_launch_visual.jpg`
2. **KV Memory & Architecture Card (Slide 2 / Tweet 2):** `docs/assets/gemma4_emma_hero_card.png`
3. **Accuracy & Throughput Card (Slide 3 / Tweet 3):** `docs/assets/gemma4_emma_benchmarks_card.png`

---

## X (Twitter) — 4-Post Launch Thread

> **Posting rules (`x-algorithm.md`):** Keep links out of Tweet 1 so it gets full For You distribution. Attach the hero visual to Tweet 1 for photo-expand + dwell signals. Stay active for the first 30 minutes to reply to comments.

### Tweet 1 (Attach: `gemma4_emma_launch_visual.jpg` — NO links here)

```text
I cut Gemma 4's KV cache 10.1× on Apple Silicon without pruning a single weight.

At 31,047 tokens on an M1 Max:
• Stock Gemma 4 global KV: 183.00 MB
• Gemma 4 Emma global KV: 18.11 MB
• Weights on disk: 2.35 GB (4-bit MLX)

Here is how we did it—and the speed tradeoff you should know before trying it 🧵
```

### Tweet 2 (Attach: `gemma4_emma_hero_card.png`)

```text
Long-context models blow up local RAM because global attention layers each store full-precision KV history.

Gemma 4 Emma compresses all 7 global layers into 1 packed donor (L14):
• L14 stores 4-bit keys + 3-bit values (TurboQuant+ WHT rotation)
• L4 & L9 read older tokens via learned Dual-Subspace Adapters
• L19, L24, L29, L34 read the packed cache directly

Projected 128K total KV drops from 774 MB → 65 MB (11.9×).
```

### Tweet 3 (Attach: `gemma4_emma_benchmarks_card.png`)

```text
First we tried pruning 20% of MLP channels too. Bad trade: it saved 6% of RAM and tanked ARC-Easy by 16 points.

So we kept 100% of the 5.11B weights and only compressed KV:
• ARC-Easy / HellaSwag avg (100-item sample): 65% vs 63% stock (pruned was 55%)
• Short prompt decode: 115.7 tok/s vs 114.1 stock
• 31K context decode: 44.2 tok/s vs 83.6 stock (2,619 tok/s prefill)
```

### Tweet 4 (Links + Call to Try)

```text
Everything is open-source under Apache 2.0—including Python MLX inference, native Swift components for macOS 14+ / iOS 17+, and the PyTorch training + benchmark scripts.

Weights + model card (2.48 GB):
https://huggingface.co/matrixy/gemma-4-E2B-it-emma-mlx-4bit

Code + Swift package:
https://github.com/MaTriXy/gemma4-emma

Curious what context lengths people are actually hitting on local Macs and phones right now.
```

---

## X (Twitter) — Single-Post Alternative (Attach: `gemma4_emma_hero_card.png`)

> Put the Hugging Face + GitHub links in the immediate reply to this post.

```text
I cut Gemma 4's global KV cache 10.1× on Apple Silicon while keeping all 5.11B parameters intact.

At 31,047 tokens on M1 Max (4-bit MLX, 2.35 GB weights):
• Global KV: 183.00 MB → 18.11 MB
• Decode: 115.7 tok/s short / 44.2 tok/s at 31K
• Zero-shot sample avg: 65% vs 63% stock

Open weights (Apache 2.0) + native Swift package for macOS/iOS in the reply.
```

**Immediate Reply:**
```text
Hugging Face (4-bit MLX + LastKV adapters):
https://huggingface.co/matrixy/gemma-4-E2B-it-emma-mlx-4bit

GitHub (Python MLX, Swift EmmaMLX, PyTorch training):
https://github.com/MaTriXy/gemma4-emma
```

---

## LinkedIn Post

> **Posting rules (`platforms.md`):** Attach all 3 visuals (`gemma4_emma_launch_visual.jpg`, `gemma4_emma_hero_card.png`, `gemma4_emma_benchmarks_card.png`). Do NOT put URLs in the post body—drop them in the **first comment** right after posting.

### Post Body

```text
I tried pruning 20% of Google's Gemma 4 to shrink it for laptops and phones.

It dropped ARC-Easy by 16 points just to save 6% of weight memory.

So I threw weight pruning out and attacked the real long-context bottleneck instead: the KV cache.

Meet Gemma 4 Emma—an open-weight build of google/gemma-4-E2B-it (Apache 2.0) that keeps 100% of its 5.11B parameters and cuts global KV memory 10.1× on Apple Silicon.

How it works:
Instead of letting every global attention layer store its own full-precision history, one donor layer (L14) stores a single Walsh-Hadamard rotated cache packed to 4-bit keys and 3-bit values. Layers 4 and 9 read it through lightweight Dual-Subspace Adapters; layers 19, 24, 29, and 34 attend directly to the packed cache on Metal.

Measured on an Apple M1 Max (4-bit MLX, 2.35 GB on disk):
→ At 31,047 tokens, global KV dropped from 183.00 MB to 18.11 MB (164.89 MB saved per session)
→ At 128K context, total KV is projected to drop from 774.00 MB to 65.00 MB (11.9×)
→ Zero-shot accuracy (100-item ARC-Easy & HellaSwag samples): 65% average vs 63% stock (vs 55% when pruned)
→ Short-prompt decode matched stock at 115.7 tok/s vs 114.1 tok/s

The real tradeoff: at 31K tokens, quantized donor reads decode at 44.2 tok/s vs 83.6 tok/s for stock (with 2,619 tok/s prefill). For local multi-file coding sessions and on-device apps, trading top-end decode speed for 10× more context headroom in RAM is a trade I will take every day.

The release ships with Python MLX inference, a native Swift package (EmmaMLX) for macOS 14+ and iOS 17+, and the full PyTorch training and benchmark scripts.

Links to the Hugging Face weights and GitHub repo are in the first comment.

For those running local LLMs on Macs or mobile devices—are you hitting weight limits first, or KV cache limits on long sessions?
```

### First Comment (Post immediately after publishing)

```text
Hugging Face (4-bit MLX weights + LastKV adapters, Apache 2.0):
https://huggingface.co/matrixy/gemma-4-E2B-it-emma-mlx-4bit

GitHub (Python MLX runtime, Swift EmmaMLX package, PyTorch training & benchmarks):
https://github.com/MaTriXy/gemma4-emma
```
