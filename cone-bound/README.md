# Cone-bound: skipping 99.9% of the vocabulary matrix on the CPU without changing a word

*Part of [CPU Language Models](../README.md).*

**Exact acceleration of the output layer.** At every generated token, a language model multiplies its final hidden state `y` (`D` numbers) by one row `w_i` per token in the vocabulary (`V` rows, often 32,000 to 150,000). On a laptop CPU — especially for small models — that output matrix alone can take more time than all inner layers combined.

Most vocabulary-pruning methods guess which rows matter and risk changing rare words. Here we use a **geometric cone bound** plus a **16-row NEON INT8 upper bound** ([`cone_head.hpp`](cone_head.hpp)) so the CPU only computes full FP32 dot products for rows that *could still mathematically enter the top 12*.

Across four released TinyStories models (`1M`, `3M`, `8M`, `33M` — hidden width `64` up to `768`, 12 times wider, with no threshold tuning) and all **13,004 positions of the 64 unseen test stories** (`156,048` top-12 slots per model):

- **100.000% of all top-12 token IDs and scores** match the full 50,257-row FP32 search (`156,048 / 156,048` on every size).
- **99.87% to 99.91% of full FP32 vocabulary rows are skipped** (`47.7` to `65.5` full rows checked out of `50,257`).
- **All free story continuations (`24 / 24` per size, including token IDs and stops)** match the full FP32 model identically, with a **6.2x to 10.8x faster vocabulary head** and **1.78x to 3.39x faster end-to-end generation** on 1 CPU thread.

---

## How it works

1. **One axis from the final layer norm.** Before multiplying by the vocabulary matrix, the model applies a final layer normalization with a learned bias `b`. Let `u = b / ||b||` be that unit direction, and `c` be the mean of all vocabulary rows `w_i`.
2. **Project and sort once at startup.** Split every centered vocabulary row into its component along `u` and its perpendicular length:
   - `p_i = (w_i - c) . u`
   - `r_i = ||(w_i - c) - p_i u||`
   Put the rows into 32 bins of `p_i`, and sort each bin by **decreasing perpendicular radius `r_i`**.
3. **Skip tails of bins by Cauchy-Schwarz.** For a hidden vector `y`, compute `c . y`, `d = u . y`, and the perpendicular length `h = sqrt(||y||^2 - d^2)` once (`2` dot products instead of `50,257`). Every row in a bin starting at tile `t` satisfies:

   ```text
   w_i . y  <=  c . y + max(p_low * d, p_high * d) + r_max(t) * h
   ```

   Because each bin is sorted by decreasing `r_i`, the first tile whose upper bound falls below the current 12th-best score lets the CPU **break out of the rest of the bin immediately** without even reading those rows from memory.
4. **16-row NEON INT8 filter with exact quantization-error margin.** Tiles that survive the cone check are scored 16 rows at a time with ARM NEON `vdotq_laneq_s32`, adding each row's precomputed INT8 quantization residual `||w_i - s_i q_i||` and query residual `||y - s_y q_y||`. Only individual rows whose upper bound still reaches place 12 receive the exact FP32 dot product, with deterministic tie-breaking by token ID.

---

## Results on the 64 unseen stories (`13,004` tokens) and free generation

Measured on an Apple M1 Max (64 GB), **1 CPU thread**, zero GPU, against the exact same 64 unseen test stories (`../data/panel/heldout.u32`) used by [`market`](../market) and [`nature`](../nature). Notice that `TinyStories-1M` reproduces the `1.956` nats/token reference line from the main README (`1.9556`). Full log: [`results/tinystories-1m-3m-8m-33m.log`](results/tinystories-1m-3m-8m-33m.log).

| Released model | Shape (`L x D`) | Loss on 64 unseen stories | Exact top-12 slots matched | Mean full FP32 rows checked (of `50,257`) | Identical free stories | LM head speedup | End-to-end 1-thread CPU `tok/s` (`ref` -> `cone`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `TinyStories-1M` | `8 x 64` | 1.9556 | **156,048 / 156,048** | **47.7** (`99.91%` skipped) | **24 / 24** | **10.84x** (`372.6` -> `34.4 us`) | `1,959` -> **`6,638 tok/s` (`3.39x`)** |
| `TinyStories-3M` | `8 x 128` | 1.5184 | **156,048 / 156,048** | **50.4** (`99.90%` skipped) | **24 / 24** | **6.98x** (`632.5` -> `90.6 us`) | `1,069` -> **`2,738 tok/s` (`2.56x`)** |
| `TinyStories-8M` | `8 x 256` | 1.2174 | **156,048 / 156,048** | **54.2** (`99.89%` skipped) | **24 / 24** | **6.89x** (`1,291.0` -> `187.4 us`) | `439` -> **`898 tok/s` (`2.05x`)** |
| `TinyStories-33M` | `4 x 768` | 1.0353 | **156,048 / 156,048** | **65.5** (`99.87%` skipped) | **24 / 24** | **6.86x** (`3,758.9` -> `547.6 us`) | `137` -> **`248 tok/s` (`1.81x`)** |

**Why the end-to-end factor shrinks while the head speedup stays ~7x–11x:**
In `1M` (`D = 64`), the `50,257 x 64` vocabulary matrix (`3.2M` weights) is eight times larger than all eight inner transformer blocks combined (`0.39M` weights), so shrinking the vocabulary check speeds up the whole model by more than `3x`. By `33M` (`D = 768`), the inner attention and FFN matrices have grown 72-fold (`28.3M` weights) and already take `86.6%` of total time. Even an infinitely fast vocabulary head could not give more than `1.15x` once the body dominates — the first sign of the FFN/attention wall documented in [`limits`](../limits).

---

## Run it

You need a Mac with an Apple Silicon CPU, `clang++`, and Python 3.

```sh
# From the repository root (set up the Python environment and 64 test stories once):
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt torch huggingface_hub
python3 shared/prepare.py

cd cone-bound
make

# Downloads roneneldan/TinyStories-1M (or pass --size all, or --source /path/to/local/checkpoint)
python3 export_tinystories.py --size 1m

# 1. Verify all 156,048 top-12 candidate slots on the 64 unseen stories
./build/story_cone --model models/tinystories-1m.tsbin --verify ../data/panel/heldout.u32 ../data/panel/heldout.offsets

# 2. Benchmark 24 free story continuations (1 CPU thread, exact match check vs full FP32)
./build/story_cone --model models/tinystories-1m.tsbin --bench --rounds 3

# 3. Write a story continuation and verify exact match against full FP32 on the fly
./build/story_cone --model models/tinystories-1m.tsbin --prompt "Once upon a time there was a little fox who"
```

---

## What is in here

| File | Purpose |
| --- | --- |
| [`cone_head.hpp`](cone_head.hpp) | Standalone header-only C++20 ARM NEON `ConeBoundedHead<V, D>` — drop-in exact top-*K* LM-head filter for any `D % 16 == 0` |
| [`bpe.hpp`](bpe.hpp) | Zero-dependency GPT-2 Byte-Level BPE encoder/decoder |
| [`story_cone.cpp`](story_cone.cpp) | Reference FP32 vs Cone-Bound GPT-Neo runner (`1M`, `3M`, `8M`, `33M`), exact panel verifier, and 1-thread benchmark |
| [`export_tinystories.py`](export_tinystories.py) | Exports unmodified `roneneldan/TinyStories-{1M,3M,8M,33M}` weights + BPE table into git-ignored `models/*.tsbin` |
| [`results/`](results) | Full verification and benchmark log across `1M`, `3M`, `8M`, and `33M` |

---

## Limits

- **Not a general chat model.** `TinyStories` checkpoints only complete simple English children's stories; for real multi-turn chat and tool calling on the CPU, see [`fast-chat`](../fast-chat).
- **Floating-point rounding guards.** In real arithmetic Cauchy-Schwarz is exact; in IEEE-754 float32 + INT8 we include small norm-proportional guard margins (`1e-4 * ||y||` and `1e-5`), verified across `> 600,000` top-12 slots without a single miss, rather than formal interval arithmetic over every adversarial float vector.
- **Only speeds up the output matrix.** When a model has dozens of wide inner layers, the output head is only `10–25%` of total runtime (on `Qwen3.5-0.8B`, group bounds saved `97.2%` of full output rows and `15.4%` of total wall time).
- **Pretrained weights, not trained from scratch.** All C++ and Python code here is MIT-licensed; `TinyStories` checkpoints (`roneneldan/TinyStories-{1M,3M,8M,33M}`) are downloaded from Hugging Face and are not part of this repository.
