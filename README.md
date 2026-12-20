# CPU Language Models

Language models that learn on the CPU of a laptop, from random numbers, in minutes and without a GPU. Most of them start with a picture from another world
instead of a formula: a stock exchange, an immune system, a nuclear reactor.

Everything here is a **proof of concept**: ideas to look at, run and take apart, not models for a product.

**Only for Macs with an Apple chip.** The code uses Apple's Accelerate library and undocumented matrix instructions of the CPU, so it does not build on x86
or Linux. It has only been tested on an M1 Max.

## Highlights

### A large memory that is solved, not learned

The [germinal forest](nature) puts a large memory behind a small network. The small network reads the text. Behind it sit thousands of blocks of 128 x 128
numbers, and every token uses 4 of them, picked by the state of the network and by the last 2 tokens. A block is not learned in many small gradient steps. It
is computed directly by least squares from sums over the tokens it has seen, a few times per run.

So more weights cost little time. In a dense network like GPT-2 every token uses all weights, and 8 times the weights cost 8 times the time. Here, on
TinyStories with the commands in this repository:

| Stored weights | Used per token | Time per token | Loss on 64 unseen stories |
| ---: | ---: | ---: | ---: |
| 29 million | 0.34 million | 930 ns | 1.646 |
| 90 million | 0.36 million | 982 ns | 1.594 |
| 247 million | 0.40 million | 1,124 ns | 1.567 |

8.4 times as many weights cost 21% more time per token, and each size is better than the one before. The small network is the same in all 3 (1.828 alone),
and the blocks learned from 60 million more tokens. 1 run each, [logs](nature/results/sizes). The load on the Mac rose during the 3 runs, which works against
the larger ones.

The same held in larger runs on web text (ClimbMix, [logs](nature/results/climbmix), the code of the larger networks is not in this repository):

- **Large network** (width 384, 4 layers, about 2.2 hours in all): 702 million weights stored, 4.19 million used per token.
- **Wide network:** 6.5 times as many weights (95 to 621 million) cost 63% more time per token.
- **Solved against learned:** behind the same small network and on the same 60 million tokens, a memory of 537 million weights learned in gradient steps
  gained 0.014 bits per byte. The germinal forest with 619 million weights gained 0.081.

Using only some of the weights for each token is not new: mixture of experts does it, and so do large memories like [Engram](https://arxiv.org/abs/2601.07372),
[STEM](https://arxiv.org/abs/2601.10639) and [Memory Layers](https://arxiv.org/abs/2412.09764). But all of them learn by backpropagation. Least squares on
top of a fixed network is old too, reservoir computing does it. A memory of hundreds of millions of weights for language, solved this way, is something we
have not found elsewhere. [Numbers and how they were measured](nature/README.md#more-weights-on-tinystories).

### Children's stories in 6 minutes on a laptop CPU

This is the run to repeat first, everything for it is in this repository. With 3 commands the germinal forest learns from random numbers on the CPU of an
M1 Max. After 364 s it has a loss of 1.591 on 64 children's stories it has never seen. TinyStories-1M, a released small transformer, has 1.956 on the
same stories, while our model stores about 30 times as many numbers. Given the beginning, it writes on (not picked):

> Once upon a time there was a little fox who lived near a barn. He loved to eat, catch fish. One day the little fox was looking for his friends running
> fast and independent.

### A language model as a market

In the [market](market), up to 2 million traders push the prices of the next token. Each one is a learned row in a hash table, and about 23 of them speak
per token. Whoever makes the market better earns money, whoever loses it goes bankrupt and makes room for someone new. In 9 minutes it learns a loss of
1.777 on the same stories. An economy appears that nobody programmed: the richest 1% of the traders own 61% of all that was earned. The most important
finding was another one, though: most of the work is done by the attention that all traders share, the traders themselves add 0.09.

### Skipping 99.9% of the vocabulary matrix without changing a word

At every generated token a language model compares its state with one row per word in the vocabulary (here 50,257 rows). Using a geometric cone bound from the
final layer norm plus a 16-row NEON 8-bit upper bound ([`cone-bound`](cone-bound)), the CPU checks only **48 to 66 full rows out of 50,257** on average and
skips the remaining **99.87 to 99.91%**. Across four released TinyStories sizes (`1M`, `3M`, `8M`, `33M` — 12 times wider states, no retuned thresholds) and all
13,004 tokens of the 64 unseen test stories, **all 156,048 top-12 candidates and scores per size match the full FP32 search (100.000%)**, and end-to-end
1-thread generation speeds up by **1.81x to 3.39x** (`6.86x` to `10.84x` on the vocabulary head itself).

### A real chat and tool-calling engine on a laptop CPU (600–712 tok/s, zero GPU)

To see where a small model that *already* understands multi-turn chat, follow-ups and JSON tool calls sits on the same CPU, [`fast-chat`](fast-chat) runs
LiquidAI's hybrid short-convolution + grouped-query-attention models (`LFM2.5-230M` and `350M`) in standalone C++20 with 4-bit group-64 NEON kernels and a
spherical-MIP + hot-anchor output head: **599 end-to-end / 712 decode tokens per second** on an idle M1 Max CPU (`289 decode tok/s` on a single CPU thread even
under full background load), `11.7 ms` to the first token, zero GPU.

### What broke on the way to 100,000 tokens per second

[`limits`](limits) summarizes **220+ controlled experiments** trying to compile `Qwen3.5-0.8B` and `Qwen3.5-27B` into fast CPU programs, alongside 14 rounds of
from-scratch `100,000+ tok/s` sparse/state-space prototypes: what actually carried (`96x` fewer bytes at 8 late 27B exits, `18.7% -> 3.6%` self-correcting input
residual feedback) and the four traps where high `tok/s` or `GB/s` numbers hid zero conversational understanding.

## What I noticed: agents work better with analogies

AI agents wrote the code and ran the experiments. What I take away from it is less about the models than about the agents:

**Agents cope much better with machine learning when you give them analogies that a human understands.** For example the world of trading, an exchange where every
weight is a trader. Or something from biology, or geology. Then Claude really starts to test all kinds of theories on its own, and it succeeds at the task it was
given, far more than with ordinary ML code.

I am sure that all of this already exists in normal ML, only under another name or described more elegantly in mathematics. But the results speak for themselves:
whenever I work like this, things move forward really well. One of the best results was the trading one. Right now it is something from biology.

I don't know what the reason is. Maybe ML is too abstract or too mathematical for the agents. Or the frontier models are deliberately weakened in exactly this field,
as is already known. This is my perception from the experiment, and I stand by it.

## What was tried

The goal was a new kind of language model for the CPU that does 3 things at once. None of the architectures here reaches it yet:

| | Goal | Where we are |
| --- | --- | --- |
| Quality | As good as GPT-2 (124M) on web text, like the [nanoGPT](https://github.com/karpathy/nanoGPT) run that took about 4 days on 8 A100 GPUs | Far from it. The market has a loss of 5.01 on OpenWebText, the nanoGPT run about 2.85. The largest germinal forest has 1.18 bits per byte on ClimbMix, [nanochat](https://github.com/karpathy/nanochat) with as many weights 0.72 |
| Learning | At most 1 hour on the CPU of an M1 Max, in one run from random numbers | 6 to 9 minutes for children's stories, but not yet at the needed quality on web text |
| Answering | 100,000 tokens per second on 1 CPU thread | The market needs 46 ms for 1,984 tokens in and 64 out, the goal allows 0.64 ms. Not measured for the forests |

For such a goal it is not enough to make a transformer a little faster, it needs other ideas. So every architecture starts from a picture from another world.
AI agents build and test it, and I choose the direction.

| | The picture | Loss on 64 unseen stories | Stored numbers | Training on the CPU of an M1 Max | Status |
| --- | --- | ---: | ---: | ---: | --- |
| [**Market**](market) | An exchange: up to 2 million traders push the prices of the next token, earn money or go bankrupt | 1.777 | 329 million | 549 s | Works on simple stories, far from the goal on web text |
| [**Germinal forest**](nature) | Immune system: blocks of numbers multiply, are tested on new text, and the ones that help are kept | **1.591** | 110 million | 364 s | Works, the best of [12 ideas from nature](nature) |
| [Breeder reactor](nature) | Nuclear physics: a small active part slowly turns a large resting mass into fuel | 1.602 | 121 million | 358 s | Works, but its key idea adds nothing |
| *For comparison: TinyStories-1M, a released transformer* | | 1.956 | 3.7 million | not published | |

The loss is in nats per token, lower is better. It is measured on the same 64 stories from [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)
for every architecture, and none of them is in the training text. The settings of the germinal forest and the breeder reactor were chosen on web text and
not changed for these stories. Every number is 1 run.

**What we learned on the way:**

- **12 ideas from nature in 1 day,** 1 agent each: granule cells, open chromatin, river networks, earthquakes, a breeder reactor and more. 2 carry, 3 carry
  in part, 7 do not. [Each has a page](nature) with its numbers, including what failed.
- **The parts that gave the ideas their names brought little.** In the market the traders add 0.09. In the forests, selection, splitting and maturing hardly
  mattered. What carried almost everything was the way a token picks its block: with a random block, about 3% of the gain is left.
- **More weights bring less and less.** On TinyStories each step to about 3 times the weights gave half as much as the one before (0.052, then 0.027).
  On web text the step from 95 to 621 million weights gave 0.009 bits per byte. The time stays low, the gain gets small.

More architectures will follow.

## How the repository is built

```
shared/prepare.py    makes the training text and the 64 test stories, the same for all
market/              one folder per architecture, each stands on its own
nature/              12 ideas from nature, 2 of them with code
    README.md        the idea, the results, how to run it, the limits
    results/         logs of the runs behind the numbers
    ...              more pages: notes, what did not work, the single ideas
cone-bound/          exact geometric + INT8 cone bound for the vocabulary matrix (1M to 33M)
fast-chat/           standalone C++20 pure-CPU chat & JSON tool engine for LFM2.5 (600-712 tok/s)
limits/              what held and what broke across 220+ experiments toward 100,000 tok/s
```

The architectures share the data and the test, but no code. So a change to one of them cannot break the results of another. Every architecture brings
a README, the log of its run and the command that repeats it. Ideas that failed are welcome too, as long as it says so.

To start, prepare the data once (2.2 GB download, this part also runs outside a Mac). Then begin with the germinal forest on TinyStories, it is the
complete set of code, commands and logs ([Run it](nature/README.md#run-it)):

```sh
python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
python3 shared/prepare.py
```

## Who is behind this

I'm not a machine learning expert. I'm curious, and I'm feeling my way forward step by step: I have an idea, let AI agents build it, look at what comes out
and learn from it. The goal, the direction and many of the ideas are mine. The agents wrote the code, ran the experiments and put the texts into words.

So some things here may be naive, have been known for a long time under another name, or simply be wrong.

**Don't trust it, verify it.** The code, the logs and the commands are all here.

## Citation

If you use this work, please cite it as:

```bibtex
@misc{ioannidis2026cpulm,
  title={{CPU} Language Models: Language Model Architectures That Learn on a Laptop {CPU}},
  author={Ioannidis, Nikolaos},
  year={2026},
  publisher={GitHub},
  howpublished={\url{https://github.com/aimbit-ni/cpu-language-models}},
}
```

## License

All code in this repository has the [MIT license](LICENSE). External datasets and model checkpoints used by the scripts are downloaded from Hugging Face and are not
part of this repository: TinyStories (by Ronen Eldan and Yuanzhi Li, CDLA-Sharing-1.0) and `LiquidAI/LFM2.5` (by Liquid AI, LFM Open License v1.0).
