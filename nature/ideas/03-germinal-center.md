# 03. Germinal center

**Result:** carries, the best approach of the series. The germinal forest with 642M stored weights (0.363M used per token) reaches 1.2931 bits per byte on the test file after 300M tokens, at 896 ns per token under load. The choice of blocks carries the gain; which blocks split, the part that gave the idea its name, hardly matters.

## The picture

In the germinal centers of lymph nodes, immune cells multiply, mutate and are tested. Cells that are not selected die. Over time only the variants that work best are left. Sources: [Gitlin 2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC4271732), [Mayer 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5957278).

## What was built

All runs used the CPU of an M1 Max only (10 threads), one seed, text from ClimbMix (the data of nanochat) and nanochat's tokenizer. Numbers are bits per byte on the dev file, where the settings were also chosen, so they are a little too good. Lower is better. Only the 300M-token run was also measured once on the test file. The [overview](../README.md) explains the setup.

The first plan: blocks that collect their worst tokens, 4 copies with different step sizes that learn on one half and are tested on the other, a block that splits when 2 copies win on different parts, and blocks that die when hardly used. What was really built, the **germinal forest**, sits behind the frozen core (2 layers, width 128, 0.14M weights, trained on 200M tokens, 1.3888 on dev):

- **Forest.** The state n of the core becomes n plus the sum of W n over 4 trees. Each tree picks 1 matrix W (a block) per token, first a coarse group, then the nearest block in it.
- **4 trees, 4 ways to pick:** n0 by the final state, v1 by the vector of the previous token, v0>1 by the vector of the token just read, n0>1 by the final state. In the 2 trees marked >1, the matrix works on the state one position earlier.
- **Learning.** Each block keeps 3 sums over its tokens, and its matrix comes from least squares: a solved block, computed in closed form instead of by gradient steps. The blocks are solved again in rounds during the run. A block with little text stays close to its mother in the family tree of blocks.
- **Check (the selection).** In every round, on text not yet learned from, the model computes what each block's own difference from its mother brings. That decides whether the difference is strengthened or cut.
- **Growing.** In 4 of the rounds, part of the blocks split in two, each half taking a group of the block's tokens. Which blocks split is chosen by gain.
- Stored weights are the blocks and the centers used for the choice. The core (0.14M, or 0.80M for the wide core) comes on top. Used per token counts the core too.
- Checked against PyTorch or numpy, including that no block sees the future. 70 tests pass, plus 26 at width 256. The large version needs about 24 GB of memory.

A version that learns on TinyStories is in this folder, see the [overview](../README.md#run-it).

## Results

All rows 60M tokens unless noted, dev, times under load from other runs.

| Version | Stored weights | Used per token | Bits per byte | ns per token |
| --- | ---: | ---: | ---: | ---: |
| Earlier solved blocks, 1 tree, fixed clock (reference) | 10 / 100 / 735M | not given | 1.3657 / 1.3531 / 1.3483 | 680 / 792 / 1,333 |
| 4 trees, fixed blocks, nearest block | 10.3M | 0.215M | 1.3516 | 766 |
| Control: same, any block at random | 10.3M | 0.215M | 1.3875 | 719 |
| 4 trees, grown | 9.9M | 0.224M | 1.3518 | 644 |
| 4 trees, grown | 94.5M | 0.266M | 1.3235 | 840 |
| 4 trees, grown | 619M | 0.358M | 1.3076 | 1,263 |
| 4 trees, grown by gain (earlier run) | 94.8M | 0.266M | 1.3234 | 750 |
| Control: blocks to split chosen at random | 93.9M | 0.265M | 1.3247 | 763 |
| Cheaper solving (flatter family tree, 4 instead of 7 late rounds), grown | 647M | 0.364M | 1.3082 | 1,769 (heavy load) |
| Same, grown | 95.1M | 0.266M | 1.3233 | 1,389 (heavy load) |
| Same, fixed blocks | 100.5M | 0.243M | 1.3273 | 820 |
| **300M tokens**, grown | **642M** | **0.363M** | **1.2805, test file 1.2931** | **896** |
| Wide core (width 256, alone 1.3592), grown | 95.1M | 1.129M | 1.3092 | 1,776 |

The 300M-token run was approved by the owner and started by the coordinating agent.

## What it means

- **The choice of blocks carries almost everything.** With a random block per token, only 0.0013 of the 0.0372 gain is left, about 3%. This control passed.
- **Which block splits hardly matters:** random 1.3247 against 1.3234 by gain, one seed. This control failed. Growing itself brings about 0.0040 against fixed blocks at 100M weights (1.3233 against 1.3273, different runs) and nothing at 10M (1.3518 against 1.3516). Caution: the same fixed blocks reached 1.3258 and 1.3298 with 2 versions of the code.
- **More weights are clearly better:** 9.9M 1.3518, 94.5M 1.3235, 619M 1.3076, all grown with the same settings in 2 runs.
- **Against the small network that keeps learning:** better, but not measured in the same run. On dev, the core trained on for 71.6M tokens reached 1.3879 (measured in idea 12, with another batch size), the forest with 94.5M weights 1.3235 after 60M tokens. On the test file, the small network after 500M tokens has 1.378, core plus forest 1.2931.
- **Speed:** under the 1,017 ns target only in the long run (896 ns with 642M weights). At 60M tokens no: 1,263 ns with 619M weights, 840 ns with 94.5M. Solving cost 386 ns per token in the 60M-token run with 619M weights, but only 83 of the 896 ns in the 300M-token run. The cheaper solving is as good (1.3082 with 647M against 1.3076 with 619M). Relative to the core in the same run its cost fell from 2.8 to 1.5, but the runs had different load.
- **Wide core:** it keeps about 77% of the gain (1.3592 to 1.3092 with 95.1M weights, against 1.3888 to 1.3235 on the small core). With 95M weights it is almost as good as the small core with 619M. It is too slow: 1,776 ns (core 459, output 391, sums 493 ns). The cheaper settings cost 0.006 on it (1.3152 against 1.3092); 3 changes came at once and were not separated.
- **The aim of about 735M weights was not reached,** the runs ended at 619 to 647M. The trees that pick by token vector grew only to about 5,000 blocks. Probably blocks for a single token cannot be split further, which was not checked.
- The core in half precision gives the same dev: 1.38877 against 1.38878 (wide core 1.35922 against 1.35923).
- **What went wrong.** The text stream gave some positions twice, on average 14.6% of the check text of the blocks. This was fixed. The first 1-tree run ran before the fix and is probably a little too good. Dev was never affected. Sums in half precision were inaccurate for blocks with nearly equal states, also fixed; at 100M grown weights it changed nothing (1.3234 against 1.3235). In the queue log, one run stands with the wrong command, because a waiting run was given another task. The report calls this wrong and gives the real command.

## Open

- Everything has one seed. Differences under about 0.002 mean nothing. A second seed is missing for the small differences: growing against fixed blocks, splitting by gain against random.
- No time was measured alone on the machine.
- The small network learning on in the same run, and a forest whose core learns too: built, not run.
- The forest cannot be saved yet, and the native answering program does not support it.
- On the wide core: which of the 3 cheaper settings costs the 0.006, and making its core, output and sums faster.
