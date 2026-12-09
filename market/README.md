# Market: a language model as an exchange of traders

*One of the [CPU Language Models](../README.md).*

**Proof of concept.** A small language model in which the next token is not only computed by a network, but also *traded*. Up to 2 million traders each
know one small thing. They wake up when it matters, push the prices of possible next tokens, and get paid if the market would have been worse without them.
Who loses money goes bankrupt and makes room for someone new. The final prices are the probabilities of the next token.

It is written from scratch in Rust, has no dependencies, and learns on the CPU of a Mac. In 9 minutes on an M1 Max, from random numbers, it learns to write
simple children's stories ([TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)).

## What it is for

The question was: **can a language model be organized like an economy?** In a normal network every weight takes part in every token. In a market only the
few who know something about the current place have to speak (here about 23 per token), so knowledge costs memory instead of time. And there is a natural
rule for what to keep: whoever earns, stays.

It is **not** a model to use in a product, and it does not beat the usual way of building language models. What worked and what did not is written down in the
[notes](NOTES.md#what-was-tried), including the failures.

## Results

One training run on TinyStories, one seed ([log](results/tinystories-80M.log)). The loss is in nats per token, lower is better, measured on 64 stories
(13,004 tokens) that are not part of the training text.

| | TinyStories-1M (released model) | Market |
| --- | ---: | ---: |
| **Loss on 64 unseen stories** | 1.956 | **1.777** |
| Stored numbers | 3.7 million | 329 million (1.3 GB) |
| Training | not published | 80 million tokens, 549 s, CPU of an M1 Max |

Please read this table with care:

- The market stores about 88 times as many numbers as the reference, 268 million of them in the rows of the traders. The comparison shows that the idea
  learns something real. It does not show that a market is better than a transformer.
- The settings were chosen on web text, not on these stories.

**What do the traders really bring?** Measured on the finished model:

| | Loss |
| --- | ---: |
| The whole market | 1.776 |
| All traders asleep, except the one who is always there | 1.865 |

So the traders are worth about 0.09. Most of the work is done by the part that all places share, above all the attention: without it, the loss on the 32
longest stories rises from 1.833 to 4.175. That is the most important finding of this project, and it is not the one we had hoped for.

**The economy at the end of the run:** 3.8 million traders opened, 1.7 million went bankrupt, 2.1 million are left. The richest 1% own 61% of everything that
was earned, the richest 10% own 95%. Nobody programmed that.

**Web text is much harder.** On OpenWebText the same program reaches a loss of 5.013 after 30 million tokens and 193 s
([log](results/openwebtext-30M.log)). On the first 32 of these 128 windows it has 5.410, the released GPT-2 (124M) has 3.621.

### What it writes

The first try with seed 1, not picked. The beginning was given: *Once upon a time there was a little fox who*

> Once upon a time there was a little fox who was always very kind. One day, he hid beneath a plant, in a big garden. The fox saw a there and wanted to try
> it, so he started jumping up and down the plant. The fox was upset and began to run after the ball of plant!
>
> He got off the plant. He stopped and watched as the garden drank again. He felt a lot of bad land and had lots of nature to clean up. This time, the fox bit
> scared, knowing he was being kind and using good creatures.

The sentences sound like a story and the fox stays in it. The story itself makes no sense.

## How it works

For every place in the text the market goes through these steps. The full explanation, with the usual machine learning names for all parts, is in
the [notes](NOTES.md#how-it-works-in-detail).

1. **A thought begins.** The token at this place gives the first 128 numbers.
2. **The place looks back.** It asks all earlier places (up to 1,024) what they think. This is attention, as in a transformer.
3. **Traders wake up.** What the attention has found is a signal, for example "a token of this kind stood there". A trader works for exactly one signal. If
   its signal appears, it adds its opinion to the thought. Good traders can sell their signals: two of them together make a new signal with a trader of its own.
4. **An office puts it together.** A small dense layer multiplies the opinions with each other. Steps 2 to 4 repeat up to 4 times. The market starts with one
   round and adds another one when it stops getting better.
5. **The prices.** The thought is compared with the profile of every possible next token. The prices add up to 1.
6. **Payday.** After the text everyone is paid by how much worse the prices would have been without them, and pays rent. Whoever falls below 0 can lose the
   place to a newcomer.

## Try it

You need a Mac with an Apple chip, [Rust](https://rustup.rs) 1.88 or newer, Python 3, about 6 GB of free disk space and about 4 GB of free memory. It has only
been tested on an M1 Max. Other chips may not work, see [Limits](#limits).

```sh
# In the main folder of the repository, once for all architectures
python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
python3 shared/prepare.py           # downloads TinyStories (2.2 GB) and turns it into tokens

cd market
cargo build --release

# Training, about 10 minutes on an M1 Max with nothing else running
VECLIB_MAXIMUM_THREADS=1 target/release/market IDS=80e6 MARKS=8 GROW=0.03 SAVE=models/stories.model

# Writing, and the loss on the 64 unseen stories
python3 market.py models/stories.model "Once upon a time there was a little fox who"
python3 market.py models/stories.model --heldout
```

For a first look, `IDS=5e6 MARKS=1 GROW=0.03` takes less than a minute and ends at a loss of about 2.26.

The program prints one line at every mark. The most important numbers in it: `heldout` is the loss on the unseen stories, `alone` the same without the traders,
`edit` how much the loss of the last 128 tokens rises when the text before them is exchanged (so how much the model uses the context), `awake` how many traders
speak per token. Two runs are never exactly the same, because 8 threads write to the same memory without waiting for each other. Two short runs with the same
settings differed by about 0.006.

All settings are in [`src/rules.rs`](src/rules.rs) and can be given as `NAME=value`. `cargo test --release` runs the tests. Among other things they check that
all prices add up to 1, that no price depends on later tokens, and that the gradients are right.

## What is in here

| | |
| --- | --- |
| [`src/`](src) | The market: learning, answering and the arithmetic, about 3,400 lines of Rust without dependencies |
| [`market.py`](market.py) | Writes text with a trained market and measures its loss |
| [`NOTES.md`](NOTES.md) | How it works in detail, and what was tried on the way |
| [`results/`](results) | The logs of the 2 runs above |

The trained model (1.3 GB) is not part of the repository.

## Limits

- **Proof of concept.** Research code with unusual names. Nothing about it is stable.
- **One run, one seed,** 64 test stories. Small differences mean nothing.
- **Only Macs with an Apple chip.** It uses Apple's Accelerate library and matrix instructions of the CPU that Apple has not documented
  ([`src/half.rs`](src/half.rs)). They may be missing or different on newer chips.
- **Reading is slow.** Every place of a prompt has to think. A prompt of 1,984 tokens and 64 new ones took 46 ms on 1 thread.
- **It repeats itself.** When it always takes the most probable token, 11.8% of all runs of 4 tokens are repeats.
- **Long runs on web text were not stable** for a long time. The likely cause was found (sums that do not fit into 16 bits) and repaired, but no run longer than 30
  million tokens has been finished on web text with this version.
