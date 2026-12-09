# 08. Polar wander

**Result:** does not carry. Rotating old blocks to fit the drifted core is worse than leaving them alone (1.5560 against 1.5435 bits per byte, 20M tokens from scratch). Core and solved blocks that learn together reach 1.5380, but the small network alone with smaller batches already reaches 1.5127.

## The picture

When lava cools, it freezes the direction of Earth's magnetic field at that time. Rocks of different ages point to different poles, and from this geologists compute back how the continents have moved. This is called [apparent polar wander](https://en.wikipedia.org/wiki/Apparent_polar_wander). Here an old block is the frozen rock: it was solved for the states of the core at one time, and when the core learns on, its states drift like a continent.

## What was built

All runs used the CPU of an M1 Max only (10 threads), one seed, text from ClimbMix (the data of nanochat) and nanochat's tokenizer. Numbers are bits per byte on the dev file, where the settings were also chosen, so they are a little too good. Lower is better. The [overview](../README.md) explains the setup. The code of this idea is not part of this repository.

The first plan had about 730M weights in 2,800 blocks, 8,192 fixed probe tokens to track how the states shift, and 2 solved matrices that rotate an old block to the current state when it is loaded again. It would carry if the rotated block closes at least 80% of the gap. What was built:

- The core is the small network (width 128, MLP 128, 2 layers, 0.14M stored weights), with 128 sequences of 512 tokens per step. Behind its last layer sits a tree of 25 x 25 solved blocks (10.3M stored weights, 0.023M used per token on top of the core).
- A measure of the drift: the share of the mean square of the states that changed, and how much of it a single best matrix catches.
- Ways to rotate an old block, compared with no block, the raw old block and a newly solved block. The report tries 2 variants of the rotation, named "T = R" and "T from errors", and also rotating only the centers that choose a block, or everything but the centers. In the report's numbers the last 2 lie within 0.0006 of the raw block and of the rotation with T = R, so the table shows only the first 2.
- The core can learn through the solved blocks: the derivative goes back through them, checked against PyTorch. With this, core and blocks learn together from scratch. The blocks join after 15% of the run and are solved again every 1.3M tokens.
- Also built, but checked only for correct values and never timed: a basket that collects tokens per block over several steps, choosing and applying a block in one go, blocks and the first output stage in half precision, solving in single precision with a fallback to double, and a control with random choice of blocks.

## Results

Core and blocks learning together, 20M tokens from scratch, 128 sequences per step. Times under load (load 39 to 70), comparable only within one run. The report gives 10.3M stored weights for the blocks in the rotation test and 10.5M for these rows; the difference fits the 0.14M of the core.

| Version | Stored weights | Used per token | Bits per byte | ns per token |
| --- | ---: | ---: | ---: | ---: |
| Small network alone | 0.14M | 0.14M | 1.5686 | 938 |
| Together, everything rotated | 10.5M | 0.16M | 1.5560 | 1,229 |
| Together, no rotation | 10.5M | 0.16M | 1.5435 | 1,179 |
| Core learns 12M tokens, is frozen, then blocks | 10.5M | 0.16M | 1.6245 | 1,054 |
| No rotation, old sums count 0.8 per round | 10.5M | 0.16M | 1.5399 | 1,340 |
| Blocks behind the 2nd layer, other program | 10.46M | 0.160M | 1.5380 | 1,327 |
| Blocks behind each layer | 20.78M | 0.183M | 1.5434 | 1,466 |
| Small network alone, 64 sequences per step (measured in idea 07) | 0.14M | 0.14M | 1.5127 | not given |

Rotation test: the core learns on, then old blocks are used in different ways. Dev after the extra tokens:

| Core at the start | Core learns | Extra tokens | No block | Raw old block | Rotated, T = R | Rotated, T from errors | Newly solved |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 200M tokens (1.3888, with blocks 1.3727) | alone | 20M | 1.3931 | 1.3795 | 1.3791 | 1.3790 | not measured |
| 200M tokens | through the blocks | 20M | 1.3954 | 1.3751 | 1.3757 | 1.3757 | not measured |
| 10M tokens (1.5933, with blocks 1.5650) | alone | 10M | 1.5224 | 1.5870 | 1.5245 | 1.5210 | 1.5033 |
| 10M tokens | through the blocks | 10M | 1.5520 | 1.5129 | 1.5187 | 1.5195 | 1.5053 |

The core that started from 200M tokens learned on at 0.3 times the learning rate.

## What it means

- The drift is only partly a rotation: one matrix catches 12 to 17% of it for the late core and 18 to 25% for the early one. One matrix per coarse group is hardly better or worse.
- If the core learned without the block, rotating closes about 79% of the gap between the raw and the newly solved block after 10M tokens. But then it is only as good as no block at all (1.5210 against 1.5224).
- If the core learns through the blocks, it adapts to them itself. Rotating then makes it a little worse in all 3 measurements.
- Learning together without rotation beats the small network at the same batch size (1.5435 and 1.5380 against 1.5686). Learning one after the other is clearly worse (1.6245), but there the core learned only 12M tokens.
- Blocks behind the first layer bring nothing, and blocks cannot replace the MLP (MLP 32 with blocks behind each layer: 1.5653 with 2 layers, 1.6030 with 3).
- The catch: with 64 sequences per step the small network alone reaches 1.5127, better than the best version with blocks. The gain above may come fully or partly from the core learning too rarely at 128 sequences per step.
- Chance: almost the same setting in 2 programs gave 1.5435 and 1.5380, so differences below about 0.005 say nothing with one seed. Letting old sums fade a little (0.8) was a hair better, within chance.
- The report's lesson: if the core keeps learning, let it learn through the blocks, and do not rotate them.
- The 4 checks of the task: better than the small network at equal tokens: no, only at the same batch size of 128. More weights clearly better at 3 sizes: not measured, there was only one tree size, and twice the weights in 2 layers were not better. Control clearly worse: partly, learning one after the other is clearly worse, random choice was not measured. At most 1,017 ns per token: no, 1,118 to 1,340 ns under load in the main runs (the report's range), and up to 1,496 ns in the runs with blocks at other places.

## Open

- The decisive question: does learning together still help with small batches, and does it last at 60M tokens? 2 runs for this waited in the queue and were stopped before they computed anything. The fair comparison is the network without blocks at the same batch size.
- A wide MLP in half precision with blocks, 3 sizes, random choice of blocks, and any 60M-token run from scratch.
- The speed of the last changes, which were only checked for correct values.
- A drift run meant for 60M tokens aborted after 240 s, so its comparisons at 60M are missing. The report names one more value, a block newly solved from 17M tokens at 1.3704, and places it after 60M tokens of the core learning alone. The printed output of that run shows this value right after the 20M-token mark, so it may instead belong to the first row of the rotation table, where the report says "not measured".
- The test file was not used.
