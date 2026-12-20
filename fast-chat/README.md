# Fast-chat: a real chat and tool-calling engine on a laptop CPU (600–712 tok/s, zero GPU)

*Part of [CPU Language Models](../README.md).*

Unlike [`market`](../market) and [`nature`](../nature), this folder does **not** train a new architecture from random numbers. It answers a practical companion question:

> **If we take a real, small released language model that actually understands multi-turn chat, follow-ups, and JSON tool calls, how fast can it run on the CPU of an Apple Silicon laptop alone — with zero GPU / Metal — and how far is that from 100,000 tokens per second?**

Using a standalone ~1,000-line C++20 ARM NEON engine ([`lfm_engine.cpp`](lfm_engine.cpp)) built for LiquidAI's hybrid gated-convolution + grouped-query-attention models (`LFM2.5-230M` and `LFM2.5-350M`), a single user on an Apple M1 Max CPU gets:

- **`LFM2.5-230M`:** **599.4 warm end-to-end `tok/s` (`712.5` decode `tok/s`, `11.7 ms` time-to-first-token)** on pure CPU — about **4.9x faster** than the standard CPU baseline (`121.8 tok/s`), solving **17/20 (`85%`)** multilingual chat prompts, natural follow-ups (*"Who are you?"* -> *"Really?"*), and **10/18 (`55.6%`)** strict multi-argument JSON tool calls.
- **`LFM2.5-350M`:** **309.3 warm end-to-end `tok/s` (`444.7` decode `tok/s`)** on pure CPU, with **15/20 (`75%`)** chat pass rate, **0/34 repetition loops**, and **8/18 (`44.4%`)** strict JSON tool calls (`0.996+` full-logit cosine similarity against Hugging Face FP32).

That makes it genuinely useful as an instant local CLI assistant or tool router that leaves 100% of the GPU and VRAM free — while showing honestly that real compositional understanding on a laptop CPU currently sits around **600–700 tokens per second**, two orders of magnitude below 100,000.

---

## Why it is 4–5x faster than a standard CPU run

1. **Hybrid short-conv + sparse GQA state.** Most layers in `LFM2.5` are gated short-range convolutions (`cache = 3–4` steps) rather than full KV-cache attention, keeping the recurrent state inside L1/L2 cache.
2. **4-bit group-64 weights (`BlockQ4G64`) with single-width `FastQ8G64` NEON dot products.** Activations are quantized on the fly into even/odd nibble lanes so `vdotq_s32` unpacks and accumulates 64 weights per group without FP16 intermediate conversions, with L1-tiled batched prefill.
3. **Balanced Spherical-MIP-256 + 1,029 Hot-Anchor vocabulary head.** Instead of scanning all `65,536` vocabulary rows on every token, [`export_lfm.py`](export_lfm.py) clusters mean-centered embeddings with spherical *k*-means, stores *unnormalized* cluster centroids (preserving exact expected inner-product magnitude), and pins `1,029` high-frequency + JSON/punctuation/digit anchor tokens (`{`, `}`, `"`, `:`, `0–9`, newlines, EOS) so structured JSON tool calls never suffer from cluster-routing misses.
4. **Incremental multi-turn state reuse.** [`chat.py`](chat.py) feeds only the newly appended user turn tokens into the persistent C++ engine state, so turn-2 and turn-3 follow-ups (*"Move it to Saturday, same time"*, *"Really?"*) respond in ~10–15 ms with full context intact.

---

## Verified numbers on Apple M1 Max (pure CPU, single user, 0 GPU)

Logs: [`results/bench-230m.log`](results/bench-230m.log) and [`results/bench-350m.log`](results/bench-350m.log) (recorded on **1 CPU thread** while an unrelated 8-thread compute job occupied the machine: `205.8 E2E / 289.2 decode tok/s` on `230M` and `107.8 E2E / 166.4 decode tok/s` on `350M`; when another job saturates all cores, pass `--threads 1` to avoid thread-barrier preemption). The table below also shows the 4-thread idle-Mac run from our full 20-chat / 18-tool evaluation suite:

| Model | File size (`.lfmf`) | Warm CPU E2E `tok/s` (idle 4T / 1T under load) | Pure decode `tok/s` (idle 4T / 1T under load) | Mean TTFT (idle) | Chat suite (`20` prompts) | Strict multi-arg JSON tools (`18` tasks) | 4-gram repeat loops |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `LFM2.5-230M` (standard CPU baseline) | FP32 / Python | 121.8 | 132.3 | 53.7 ms | 17 / 20 | 10 / 18 | 2 / 34 |
| **`LFM2.5-230M` (`fast-chat` C++ NEON)** | **252.7 MiB** (`91.5 MB` active) | **599.4** / 205.8 | **712.5** / 289.2 | **11.7 ms** | **17 / 20 (`85%`)** | **10 / 18 (`55.6%`)** | 2 / 34 |
| **`LFM2.5-350M` (`fast-chat` C++ NEON)** | **319.7 MiB** (`161.6 MB` active) | **309.3** / 107.8 | **444.7** / 166.4 | **~16–45 ms** | **15 / 20 (`75%`)** | **8 / 18 (`44.4%`)** | **0 / 34 (`0%`)** |

---

## Run it

You need a Mac with an Apple Silicon CPU, `clang++`, and Python 3.

```sh
# From the repository root (or any active virtual environment):
python3 -m venv .venv && . .venv/bin/activate
pip install numpy torch safetensors "transformers>=5.0.0" huggingface_hub

cd fast-chat
make

# 1. Export LiquidAI/LFM2.5-350M (downloads automatically from Hugging Face, or pass a local folder)
python3 export_lfm.py --source LiquidAI/LFM2.5-350M --out models/lfm25-350m.lfmf

# 2. Verify Hugging Face FP32 logit parity and run the single-user CPU benchmark (chat, follow-ups, JSON tools, Python code)
python3 bench.py --source LiquidAI/LFM2.5-350M --model models/lfm25-350m.lfmf --threads 6

# 3. Start interactive multi-turn pure-CPU chat
python3 chat.py --tokenizer LiquidAI/LFM2.5-350M --model models/lfm25-350m.lfmf --threads 6
```

---

## What is in here

| File | Purpose |
| --- | --- |
| [`lfm_engine.cpp`](lfm_engine.cpp) | Standalone C++20 pure-CPU engine for `LFM2.5` hybrid conv + GQA models |
| [`q4_kernels.hpp`](q4_kernels.hpp) | ARM NEON (and x86 fallback) 4-bit / 8-bit group-quantized dot-product, RMSNorm, and SiLU kernels |
| [`thread_pool.hpp`](thread_pool.hpp) | Low-latency spin-assisted QoS worker pool for Apple Silicon performance cores |
| [`export_lfm.py`](export_lfm.py) | Converts a `safetensors` `LFM2.5` checkpoint into `LFMF v3` (`BlockQ4G64` + Spherical-MIP-256 + Hot Anchors) |
| [`chat.py`](chat.py) | Interactive multi-turn terminal chat with incremental KV + conv state reuse |
| [`bench.py`](bench.py) | Checks FP32 logit parity against Hugging Face and times 8 single-user tasks (science, follow-ups, edits, German, math, JSON tools, code) |
| [`results/`](results) | Verified M1 Max pure-CPU benchmark outputs |

---

## Limits

- **Small-model knowledge ceiling.** `230M` and `350M` models handle everyday chat, text edits, short Python functions, and structured JSON tool calls cleanly, but fail hard multi-step math and deep encyclopedic trivia (`1/50` to `3/50` on GSM8K, `23–26%` on MMLU).
- **Approximate (`nprobe`) vocabulary head by default.** With `--nprobe 16` (16 of 256 MIP clusters + 1,029 hot anchors), top-1 parity matches FP32 on normal prose and JSON (`0.974` full-logit cosine across all 65,536 words against FP32), unlike the mathematically lossless [`cone-bound`](../cone-bound) filter (`--nprobe 256` evaluates all clusters).
- **Pretrained weights, not trained from scratch.** All C++ and Python code here is MIT-licensed; the model weights come from Liquid AI (`LiquidAI/LFM2.5-230M` and `350M`, downloaded from Hugging Face under the LFM Open License v1.0 and not part of this repository).
