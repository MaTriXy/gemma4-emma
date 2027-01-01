# Gemma 4 Emma launch posts

## X · Single post

Gemma 4 Emma keeps all 5.11B parameters and cuts global KV memory 10.1× at 31,047 tokens on M1 Max.

Stock Gemma 4 → Emma
Global KV 183.00 → 18.11 MB
Decode 83.6 → 44.2 tok/s

Model https://huggingface.co/MaTriXy/gemma-4-E2B-it-emma-mlx-4bit
Code https://github.com/MaTriXy/gemma4-emma

## X · Four-post thread

### 1/4

1/4 We built Gemma 4 Emma for long prompts on Apple Silicon. At 31,047 tokens, stock Gemma 4 used 183.00 MB of global KV memory. Emma used 18.11 MB.

The 4-bit MLX weights take 2.35 GB on disk. All 5.11B parameters stay in the model.

### 2/4

2/4 Seven global attention layers share one history. L14 stores 4-bit keys and 3-bit values. L4 and L9 use learned adapters to read older tokens. L19, L24, L29 and L34 read the packed cache directly.

### 3/4

3/4 Smaller caches cost decode speed on long prompts. On M1 Max, Emma reached 44.2 tok/s at 31,047 tokens versus 83.6 for stock. At 29 tokens, the rates were close at 115.7 for Emma and 114.1 for stock.

### 4/4

4/4 Why keep every MLP channel? Emma averaged 65% across ARC-Easy and HellaSwag. With 20% MLP pruning, it averaged 55%. Stock scored 63%. We tested 100 items per task, so treat these as sample results.

Model https://huggingface.co/MaTriXy/gemma-4-E2B-it-emma-mlx-4bit
Code https://github.com/MaTriXy/gemma4-emma

## LinkedIn

Gemma 4 Emma saved 164.89 MB of global KV memory per session at 31,047 tokens on an Apple M1 Max.

We kept all 5.11B parameters of Google’s Gemma 4 E2B IT. We changed how the model stores earlier tokens.

One layer stores the history as 4-bit keys and 3-bit values. Six other global attention layers read from it. Two use learned adapters. Four read the packed cache directly.

The chart shows the trade-off at 31,047 tokens.

- Global KV memory fell from 183.00 MB to 18.11 MB.
- Decode speed fell from 83.6 to 44.2 tokens per second.
- Emma processed the prompt at 2,619 tokens per second.

Short prompts showed little difference in decode speed. At 29 tokens, Emma generated 115.7 tokens per second against 114.1 for stock Gemma 4.

We measured through 31,047 tokens on Apple Metal. At 128K, we project 65.00 MB of total KV memory for Emma against 774.00 MB for stock. That estimate includes sliding windows and local buffers.

The model card covers accuracy and the cost of packing the cache. The repository includes Python MLX generation, Swift components and PyTorch training.

Model card https://huggingface.co/MaTriXy/gemma-4-E2B-it-emma-mlx-4bit
GitHub https://github.com/MaTriXy/gemma4-emma

---

**LinkedIn visual.** Pair the global KV and decode charts from the [benchmark report](emma_showcase_report.html). Keep the 128K projection label visible.

**Alt text.** At 31,047 tokens, Emma used 10.1× less global KV memory than stock Gemma 4. Decode speed fell from 83.6 to 44.2 tokens per second.
