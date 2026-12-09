# Nature: 12 ideas from biology, geology and physics

*One of the [CPU Language Models](../README.md).*

**Proof of concept.** In one day, 12 ideas taken from nature were built, one AI agent per idea. Each started from a picture: immune cells that are selected,
rivers that carve their beds, uranium that turns into fuel. 2 of them carry, 3 carry in part, 7 do not. This folder has a page for each of them, and the code
of the 2 that carry, so you can run them.

## The task

A small language model on the CPU should get clearly better from many more stored numbers, while each token stays cheap: the aim was about 730 million
weights at no more than 1,017 ns per token. Most ideas hang new parts behind a small, frozen network (the **core**: 2 layers, width 128, 0.24 million dense
weights). The core reads the text, and the new parts add what it misses.

## The 12 ideas

| # | Idea | The picture | Result |
| ---: | --- | --- | --- |
| 1 | [Granule cells](ideas/01-granule-cells.md) | Brain: very many tiny cells, each with about 4 inputs | Does not carry |
| 2 | [Open chromatin](ideas/02-open-chromatin.md) | Cell: only 2 to 3% of the DNA lies open to be read | Does not carry |
| 3 | [**Germinal center**](ideas/03-germinal-center.md) | Immune system: cells multiply, mutate, are tested, and the losers die | **Carries, the best of all** |
| 4 | [Food pyramid](ideas/04-food-pyramid.md) | Only a small part of the energy reaches the next level up | Does not carry |
| 5 | [Retinal waves](ideas/05-retinal-waves.md) | The retina practices with its own waves before the eyes open | Does not carry |
| 6 | [River network](ideas/06-river-network.md) | Many tiny streams, few wide rivers, each as wide as its water needs | Partly |
| 7 | [Stacking](ideas/07-stacking.md) | Seismic echoes of the same point are added up, the noise cancels | Does not carry |
| 8 | [Polar wander](ideas/08-polar-wander.md) | Old rocks keep the direction of the magnetic pole of their time | Does not carry |
| 9 | [Zircon clocks](ideas/09-zircon-clocks.md) | A crystal carries 2 uranium clocks that check each other | Does not carry |
| 10 | [Earthquakes](ideas/10-earthquakes.md) | A fault stays locked while stress builds up, then slips at once | Does not carry |
| 11 | [**Breeder reactor**](ideas/11-breeder-reactor.md) | A small active part slowly turns the large resting mass into fuel | **Partly: the model carries, its key idea adds nothing** |
| 12 | [Decay chain](ideas/12-decay-chain.md) | Uranium decays over 14 stations with very different speeds | Partly |

These were measured on ClimbMix (the web text of [nanochat](https://github.com/karpathy/nanochat)) in bits per byte, one seed each, with the settings chosen on
the same dev file. The pages give all numbers, including what failed and what was not measured. The code of ideas other than 3 and 11 is not in this
repository.

**What they have in common:** the ideas that carry all use *solved blocks*. A block is a matrix of 128 x 128 numbers that is computed in one step by least
squares from sums over its tokens, instead of being learned by gradient steps. The models differ in how a token picks its block and when a block is computed
again. What gave the 2 best ideas their names, splitting by gain and maturing on its own, brought little. The way a token picks its block brought almost everything.

## Results on TinyStories

To compare them with the other architectures, the core and the 2 forests were trained again on TinyStories, with the settings from ClimbMix, unchanged.
Nothing was chosen on these stories. One run each, measured on the same 64 unseen stories (13,004 tokens) as the market. The loss is in nats per token, lower
is better.

| | Loss on 64 unseen stories | Stored numbers | Weights used per token | Wall clock to the finished model |
| --- | ---: | ---: | ---: | ---: |
| Core alone | 1.828 | 13.0 million | 0.24 million | 286 s |
| **Core + germinal forest** | **1.591** | 110.4 million | 0.36 million | 286 + 78 s |
| Core + breeder reactor | 1.602 | 120.7 million | 0.34 million | 286 + 72 s |
| *For comparison:* [market](../market) | 1.777 | 329 million | | 549 s |
| *For comparison:* TinyStories-1M, a released transformer | 1.956 | 3.7 million | | not published |

Logs: [core](results/kern.log), [germinal forest](results/wald.log), [breeder reactor](results/reaktor.log).

- **The forests add a lot quickly:** 0.24 nats in less than 1.5 minutes, on text the core has never read.
- **This is not the best model on this text.** In the same earlier project a plain dense network with 27.3 million numbers reached 1.537 after 10 minutes (its
  code is not in this repository). The forests are a cheap way to add knowledge behind a small core, not a replacement for a good network.
- **Stored numbers** count everything in the model file, including the tables with a row per token. **Weights used per token** count only the dense weights and
  the blocks a token really uses, without these tables.
- **Wall clock** is measured from the start of each program to the saved model, including preparing the text, the measurements in between and the final
  measurement. Other jobs ran on the Mac at times.
- These numbers come from a fresh copy of this repository, run with the commands below. An earlier run with the same settings, while the Mac was very busy,
  gave 1.808 for the core, 1.590 for the germinal forest and 1.604 for the breeder reactor. Threads write without waiting for each other, so 2 runs are never
  exactly the same.
- The core read 200 million tokens, in pieces of 512, from the first 250 million tokens of the training text. The forests read the part after it.
  So the blocks were always checked on text they had not learned from.
- None of the 64 test stories appears word for word in the training text. Of all pieces of 32 tokens in them, 0.3% also appear there: TinyStories uses many
  fixed phrases ("Once upon a time, there was a little girl").

### What it writes

The germinal forest, seed 1, not picked. The beginning was given: *Once upon a time there was a little fox who*

> Once upon a time there was a little fox who lived near a barn. He loved to eat, catch fish. One day the little fox was looking for his friends running
> fast and independent.
>
> But the little fox didn't do anything to do any separate his friends or run away. The little fox quickly took him to a wise sir. The wise old owl knew
> many things. He decided he would help him do his work and independent because his friends were sad.

The sentences sound like a story, and the fox and the owl stay in it. What happens makes little sense.

## More weights on TinyStories

The forest in 3 sizes behind the same core (1.828 alone), each with 60 million tokens for the blocks, 1 run each. The time per token counts everything:
reading, the core, choosing, applying, the output, the sums and solving.

| Stored weights | Used per token | Time per token | Wall clock of the forest | Loss on 64 unseen stories | Log |
| ---: | ---: | ---: | ---: | ---: | --- |
| 29.4 million | 0.34 million | 930 ns | 69 s | 1.646 | [log](results/sizes/wald-29M.log) |
| 90.2 million | 0.36 million | 982 ns | 73 s | 1.594 | [log](results/sizes/wald-90M.log) |
| 247 million | 0.40 million | 1,124 ns | 82 s | 1.567 | [log](results/sizes/wald-247M.log) |

- **8.4 times as many weights cost 21% more time per token.** The load on the Mac rose from about 28 to 64 during the 3 runs, so the larger sizes were timed
  under more load.
- **Each size is better, by less each time:** about 3 times the weights gave 0.052, the next 3 times 0.027.
- The 90 million forest is the one of the results above with the same settings. The 2 runs gave 1.594 and 1.591.
- **The smallest size broke off.** A forest of about 10 million weights had NaN after 19 million tokens ([log](results/sizes/wald-10M-nan.log)). On web text
  the same size worked. The cause is not found.

## More weights on web text

The web text part of the [first highlight](../README.md#a-large-memory-that-is-solved-not-learned) of the main README comes from these runs on ClimbMix,
in the earlier project. Their logs are in [results/climbmix](results/climbmix).
The germinal forest at several sizes, each behind a frozen core, 60 million tokens for the blocks, 1 run each. Bits per byte on the dev file, lower is
better. The ns per token count everything: reading, the core, choosing, applying, the output, the sums and solving. Other jobs ran on the machine,
so the times are rough.

| Core | Stored weights | Used per token | Bits per byte | ns per token |
| --- | ---: | ---: | ---: | ---: |
| Small (width 128, alone 1.3888) | 9.9 million | 0.22 million | 1.3518 | 644 |
| | 94.5 million | 0.27 million | 1.3235 | 840 |
| | 619 million | 0.36 million | 1.3076 | 1,263 |
| Wide (width 256, alone 1.2915) | 95.5 million | 1.13 million | 1.2669 | 1,379 |
| | 266 million | 1.17 million | 1.2597 | 1,669 |
| | 621 million | 1.22 million | 1.2579 | 2,252 |

- **The time grows much slower than the weights.** Small core: 62 times as many weights, about twice the time. Wide core: 6.5 times as many weights, 63% more
  time. Solving gets cheaper in longer runs: with 300 million tokens, 642 million weights took 896 ns per token, of which solving was 83 ns.
- **Learned in gradient steps, a large memory gained much less.** Behind the same small core and on the same 60 million tokens, idea 1 ([granule
  cells](ideas/01-granule-cells.md)) reached 1.3744 with 537 million weights, the gain of 0.014 against 0.081 for the forest with 619 million.
- **The gain grows much slower too.** More weights are better every time, but by less and less. On the wide core the step from 95 to 621 million brings only
  0.009 bits per byte.
- **Large core.** Behind a core of width 384 with 4 layers (3.44 million weights, 1 billion tokens), a forest of 698 million weights learned from 200 million
  more tokens. Together 702 million stored weights, 4.19 million used per token. On the test file 1.178 bits per byte, the core alone 1.196. The blocks took
  3,809 ns per token, the core 7,155 ns. For comparison, nanochat (d24, 730 million weights) reaches 0.718.
- The code of the wide and the large core is not in this repository, so these runs cannot be repeated from here. The code of the forest is the one in
  this folder, adapted to TinyStories.

## How the 2 forests work

**Germinal forest.** For every token the core gives a state of 128 numbers. 4 trees add to it, each with 1 block per token: `state + sum of W x`. Each tree
picks its block in another way:

| Tree | Picks its block by | Works on |
| --- | --- | --- |
| `n0` | the state of the core | the state |
| `v0>1` | the token that was just read | the state one position earlier |
| `v1` | the token before it | the state |
| `n0>1` | the state of the core | the state one position earlier |

- A block keeps 3 sums over its tokens and is solved from them by least squares.
- **Selection:** in every round each block is tested on new text: what does its own difference from its mother block bring? That decides whether the difference
  grows or shrinks.
- **Growing:** in 4 rounds the blocks that bring the most split in two. In this run the 4 trees grew to 5,473 blocks.

**Breeder reactor.** The same kind of trees, but each block collects its tokens in a buffer and is solved again on its own as soon as it has enough new ones
("matures"). 2 of its trees pick blocks by the state of the core, 2 by the pair of the last 2 tokens. When it is finished it is turned into a germinal forest
for saving. On ClimbMix it was the fastest large model; maturing on its own did not make it better.

Everything runs on the CPU. The core and the blocks are written in C, with Apple's Accelerate and 16-bit products on the matrix unit of the CPU
([`netz/halb.h`](netz/halb.h)). PyTorch only sets up the start values, holds the tensors and checks the C code in the tests.

## Run it

You need a Mac with an Apple chip, the Xcode command line tools (`clang`), Python 3 with PyTorch, and about 8 GB of free memory. It has only been tested on an
M1 Max. First prepare the data in the main folder (see the [main README](../README.md)), then:

```sh
pip install -r nature/requirements.txt   # PyTorch and pytest, in the same environment as for the main folder
cd nature

python3 -m training.kern --tokens 200e6 --name kern        # the core, about 5 minutes
python3 -m training.keimwald --tokens 60e6 --name wald "n0:13,13+v0>1:13,13+v1:13,13+n0>1:13,13;ziel=6084;teilen=4,6,8,9;plan=2,2,3,4,5,6,8,10,14,18,20,22,26,28,30,30"
python3 -m training.brutreaktor --tokens 60e6 --name reaktor "wald=zustand:zustand:39,39+paar:vor:39,39+paar:zustand:39,39+zustand:vor:39,39 kraft=0.5 kraft1=0.5 kraft0=0.5 streck=0.5 lern=1 k=1e4"

python3 -m training.messen wald                                                    # loss on the 64 stories
python3 -m training.schreiben wald "Once upon a time there was a little fox who"   # writes on
python3 -m pytest -q                                                               # 45 tests, about 30 s
```

The C code is compiled on first use. Models are saved in `models/`. The 2 forests both need the core. The tests check, among other things, the gradients
of the C code against PyTorch and that no block sees later tokens.

## Limits

- **Proof of concept,** one run and one seed for every number.
- **The code speaks German.** Names and comments are in German, as the code was written (`kern` = core, `wald` = forest, `keim` = germ, `reaktor` = reactor,
  `ausgerechnet` = solved, `Rang` = position of a token in the output order). The text in this folder is in English.
- **Only Macs with an Apple chip,** for the same reasons as the market: Accelerate and undocumented matrix instructions of the CPU.
- **Memory:** the forest of 247 million weights needed about 13 GB. The forests of over 600 million weights on web text needed about 24 GB and were not
  run on TinyStories.
- **Speed was not measured on TinyStories.** The ns per token on the idea pages come from ClimbMix runs with other jobs on the machine.
- **A crash at exit in the tests:** all 45 tests pass, but in about 1 of 6 runs of the whole test suite Python then aborts while it cleans up at exit. Each
  test folder alone never did in 45 runs, and no training run ever stopped like this. The cause is not found.
- The 10 ideas without code here cannot be repeated from this repository.
