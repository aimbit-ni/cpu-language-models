# Limits: what broke on the way to 100,000 tokens per second

*Part of [CPU Language Models](../README.md).*

The main question behind all of our work was simple: **can a language model run on the CPU of a laptop at 100,000 tokens per second and still understand a real conversation?**

We tried to reach that point from two opposite sides on the same Apple M1 Max (64 GB):

1. **From the top down (220+ experiment folders on released models):** take a model that already understands language and tools (`Qwen3.5-0.8B` and `Qwen3.5-27B`) and try to compile, skip, factor, or precompute its weights until the CPU needs only a tiny fraction of the work per token.
2. **From the bottom up (14 architecture rounds from scratch):** build a model that reaches 100,000+ tokens per second and learns at hundreds of megabytes to gigabytes per second from day one, then try to make it understand free multi-turn dialogue.

**Neither side reached the goal.** What came out instead are two usable pieces — [exact cone-bound vocabulary pruning](../cone-bound) and a [600–712 tok/s pure-CPU chat and tool engine](../fast-chat) — plus a set of hard experimental boundaries that took weeks to learn the hard way. This page records those boundaries so nobody else has to repeat the same dead ends.

---

## 1. Trying to compile a 27B (and 0.8B) model for the CPU

In a dense 27B model, one token reads tens of gigabytes of weights. On an M1 Max (about 400 GB/s memory bandwidth), an ordinary 8-bit CPU reference ran `Qwen3.5-27B` at **2.2 to 3.9 tokens per second**, while solving almost every multi-turn question and strict JSON tool call (`10/11` and `12/12`). To reach 1,000 or 100,000 tokens per second without losing that ability, the CPU would have to skip almost all weights before reading them, or replace whole groups of layers by cheap lookups.

Here is what worked in isolation, and where each idea broke on the full model.

### What actually held up

| Finding | Model | Measured result on M1 Max CPU | Where it stops working |
| --- | --- | --- | --- |
| **Exact / group-bounded vocabulary head** | TinyStories 1M–33M, `Qwen3.5-0.8B` | On TinyStories 1M–33M, skips **99.87–99.91%** of full FP32 vocabulary rows (`48–66` of `50,257`) with **100% identical top-12 IDs and scores** ([`cone-bound`](../cone-bound)). On `Qwen3.5-0.8B`, group signatures skip **97.2%** of full output rows (`37.1 MB` instead of `143.0 MB` per word) and keep **55/55** replies and stops identical (`-15.4%` wall time). | Only accelerates the final output matrix, where a single winner (or top-*k*) matters. Inner layers still dominate larger models (`86.6%` of runtime already at 33M). |
| **Late-layer memory postings (`96x` fewer bytes there)** | `Qwen3.5-27B` | At 8 late memory exits, selecting **64 of 6,144 pairs** before reading cuts logical weight reads there from **1,006.6 MB to 10.5 MB** per call (`96x`). Full chat keeps **11/12** complete answers and **4/4** strict JSON tool calls (`2.21 tok/s`). | Only those 8 exits were sparse; the first 56 layers still ran densely. |
| **Compact step effect (4 spikes + 2 sign patterns)** | `Qwen3.5-27B` | Compressing the state update across all 64 stages into 4 outlier values and 2 sign patterns preserves **147/152** next-token decisions and **8/8** free replies (including **4/4** follow-ups and **2/2** JSON tool calls). | Computing which 4 spikes win still reads the sender weights (`2.39 tok/s` vs `2.40 tok/s` control). Replacing the sender by a precomputed direction table broke immediately. |
| **Self-correcting input residual feedback** | `Qwen3.5-0.8B` | Representing groups of 8 FFN activations by 2 signed sums creates a quantization error that is *already known before reading the output matrix*. Feeding a precomputed linear correction of that input residual forward cuts local relative FFN error across 8 layers from **18.68% to 3.62%** (`7.89%` in a 1-bit version). | Full-precision correction tables took `25.6 MB` per layer against `2.1 MB` for the matrix itself; end-to-end free-chat gain remained unproven. |

### Four attractive ideas that failed cleanly

1. **Why top-*k* pruning works on the vocabulary head, but breaks inside FFN layers.**
   At the output head, only the top token (or top-12) matters: if a word cannot beat place 12, dropping it changes nothing. Inside an FFN, thousands of small channel contributions are *added into the residual stream* and read by 60 later layers. When we applied aggressive pre-selection across all 64 stages of `Qwen3.5-27B`, next-token agreement fell to **47/152** and **not a single free reply started right (`0/8`)**. Even skipping ~40% of FFN channels on `0.8B` (`8 → 9` correct out of 17) quietly broke **3 previously correct answers** — especially second-turn detail corrections.

2. **Fewer bytes in math can run slower on real silicon (exact column sums on 27B).**
   If three integer activations are `3, 5, 2`, then `3 W_1 + 5 W_2 + 2 W_3 = 3(W_1 + W_2) + 2(W_2 + W_3)`: two precomputed column sums replace three original columns with **zero numerical error**. Across 6 down-projection matrices of `Qwen3.5-27B` and 288 calls, all **1,474,560 output values were bit-identical** to the INT8 reference, and the loop addressed **22.48% fewer bytes** (including indices). Yet on a single M1 Max core it took **3.12 ms instead of 1.82 ms** — slower in *every single one* of the 288 pairs. Contiguous SIMD/NEON streaming beats smaller, data-dependent indirect gathers.

3. **Even 0 ms for every FFN in the model would not reach 1,000 tok/s on 27B.**
   Across 46 graded control runs, we subtracted the entire measured FFN runtime from the wall clock. Every single run still missed the `1 ms/token` (`1,000 tok/s`) budget. In a representative 16-message control (`997` visible tokens, budget `0.997 s`), total time was `5.18 s`: `2.04 s` in FFNs, `2.31 s` in recurrence/attention, and `0.83 s` in projections and vocabulary readout — leaving **3.14 s even if FFNs were free**.

4. **Compiling a 27B model into transition / residual tables hits 2,700–4,100 tok/s with zero dialogue ability.**
   Whenever we replaced the deep layer stack by word-transition tables, continuous 4-step table programs, or residual lookup banks calibrated from `Qwen3.5-27B`, single-thread speed jumped straight to **2,500–4,131 tok/s** — and usable free answers collapsed to **0/20** (`residual-memory`, `0/5` corrections), **0/16** (`continuous-programs`), **0/14** (`context-channels`), or **3/22 with 0/11 follow-up instructions** (`transition-filter`). As soon as generation leaves the exact calibrated prefix, only **3 of 142 newly needed token IDs** are even reachable.

---

## 2. Trying to build a 100,000+ tok/s chat model from scratch

When top-down compilation of 27B hit those walls, we tried the opposite route: design a non-transformer from scratch around two hard gates — **at least 100,000 warm CPU tokens per second** on the M1 Max and **100 MB/s to 1.5+ GB/s** training throughput — using tiny SLC-cached state-space / dilated-convolution cores (`D = 128`, 3–6 layers, `< 40 MB`, fitting inside the 48 MB system-level cache of the M1 Max), `O(sqrt(V))` hierarchical softmax (`128 x 256 = 32,768`), and massive `O(1)` sparse hash-addressed logit/memory banks (`0.52B` parameters in 2.34 GB of RAM).

On benchmarks that only measured throughput and held-out perplexity, these prototypes looked exciting:
- One-pass lossless tokenizer (`V = 32,768`): **1.88 GB/s**.
- Indexed long-context file loader: **6.14 GB/s**.
- Sparse bank fitting / multi-pass updates: **128 MB/s to 1.55 GB/s**, with held-out log-perplexity dropping monotonically across passes (`5.835 -> 5.775 -> 5.761` in `1.16 s`, and down to `3.13` after conversational shards).
- Multi-stream batched M1 Max CPU throughput: **107,890 to 559,000 CPU tokens per second**.

Then we opened the interactive chat and typed two normal human messages:

```text
You > who are you
Model > Hey, I'm a text-based AI.
[10 tok | 6.48 ms | 1,542.7 CPU-E2E-tok/s]

You > really?
Model > Hi, a type of forecast is a great example of a food chain, which is a good idea to use the process of studying and the most important things.
[32 tok | 20.58 ms | 1,554.9 CPU-E2E-tok/s]
```

**Zero understanding.** Here are the four traps that produced great-looking benchmark numbers and a completely useless chat model — written down plainly as a warning:

1. **Trap 1: Batch-128 throughput is not single-user chat speed.**
   Our speed gate ran **8 CPU threads x 16 parallel conversations = 128 independent prompts at once**, reaching **108,000–134,000 tok/s** in aggregate. A human sitting in front of a terminal is **one conversation (`batch = 1`)**. Seven of eight performance cores sit idle, speculative draft trees accept barely more than 1 token per step on unexpected phrasing, and random probes into a 2.34 GB RAM table drop single-user speed to **1,540–2,130 tok/s**. Any honest speed claim for a local assistant must measure **one user, one conversation at a time**.

2. **Trap 2: Token-hash sparse banks (`Engram`-style N-gram tables at the output) fake standard prompts and collapse on follow-ups.**
   A 513M-parameter hash table keyed by `(prompt_anchor, prev_3, prev_2, prev_1)` easily memorizes clean continuations for common questions like *"who are you"* or *"Hallo, wer bist du?"*. The instant the user replies *"really?"*, *"echt?"*, or changes a single word, there is no shared semantic vector between those phrasings in hash space. The anchor misses, and the table falls back to stitching high-frequency 3-grams (*"a great example of a food chain, which is a good idea to use the process of studying..."*). **Large memory only helps understanding when it is addressed in a continuous learned representation space — never as raw surface N-grams at the output.** (This matches what we already saw in [`nature`](../nature): in the germinal forest, *how* the core state picks a block carried 97% of the gain, and behind a tiny core even 620 million memory weights cannot replace deeper compositional layers.)

3. **Trap 3: Splitting fast hash fitting from slow neural learning hides the real bottleneck.**
   Our C++ gate measured **128 MB/s** because it timed fitting the 2.34 GB sparse hash bank (`262 MB` in ~2 seconds), while the 3-layer `D = 128` neural backbone had only **~380,000 hidden layer weights** (outside its static `32k x 128` embedding table) and trained separately in Python/MLX over a full 32,768-way softmax at **~0.14 MB/s** (~15 minutes for 30M tokens). A 380k-weight network is ~500x too small for general language understanding.

4. **Trap 4: Wiping or compressing away full multi-turn state breaks dialogue immediately.**
   Even a short follow-up like *"really?"* only makes sense relative to *both* the user's previous question and the assistant's own previous sentence. Resetting the recurrent state per turn — or summarizing prior turns into a few extracted key-value slots (ports, names, numbers) — passes synthetic slot-copy tests (`100/100` on `"repeat turn 4"` or `"Port=5190"`) while failing the simplest natural human follow-up.

---

## 3. Where the real frontier actually sits right now

Putting all verified runs on the same Apple M1 Max CPU side by side shows the honest trade-off curve we actually measured (single conversation, zero GPU):

| System | Stored weights | Pure CPU speed (1 user) | Real multi-turn chat & follow-ups | Strict JSON tool calls | Where it lives |
| --- | ---: | ---: | --- | --- | --- |
| `Qwen3.5-27B` (INT8 CPU reference) | 27,000 M | **2.2 – 3.9 tok/s** | Yes (`10/11` to `12/12`) | Yes (`4/4`) | 27B experiments |
| **`LFM2.5-350M` (`fast-chat` C++ NEON)** | **350 M** | **309 E2E / 445 decode tok/s** | **Yes (`15/20`, `0/34` repeat loops)** | **Yes (`44%` strict multi-arg)** | [**`fast-chat/`**](../fast-chat) |
| **`LFM2.5-230M` (`fast-chat` C++ NEON)** | **230 M** | **599 E2E / 712 decode tok/s** (`11.7 ms` TTFT) | **Yes (`17/20` usable/partial)** | **Yes (`56%` strict multi-arg)** | [**`fast-chat/`**](../fast-chat) |
| TinyStories-1M + **Exact Cone-Bound head** | 3.7 M | **6,638 – 8,341 tok/s** (`1 thread`, **100% lossless**) | Children's stories only (no chat) | No | [**`cone-bound/`**](../cone-bound) |
| Germinal forest ([`nature`](../nature)) | 29 – 702 M (`0.34–4.2 M` active) | **~440,000 – 1,070,000 tok/s** (`0.93–2.25 us/tok` forward+solve) | TinyStories / web-text BPC only (no chat) | No | [**`nature/`**](../nature) |
| From-scratch hash-residual + tiny SSM | 523 M (`0.38 M` hidden dense) | **1,540 – 2,130 tok/s** (1 user) / `134k` (batch 128) | **No (`0` understanding on `"really?"`)** | No | Discarded (documented above) |

**The takeaway in one sentence:**
On a laptop CPU today, **600–712 tok/s with real multi-turn chat and tool calls** ([`fast-chat`](../fast-chat)), **3.1–3.4x lossless output-head acceleration** ([`cone-bound`](../cone-bound)), and **sub-microsecond closed-form 600M memory blocks** ([`nature`](../nature)) are real, reproducible, and ready to run — while **100,000 tok/s *with* genuine conversational understanding** remains wide open and cannot be faked with N-gram tables, static layer pruning, or tiny dense cores.
