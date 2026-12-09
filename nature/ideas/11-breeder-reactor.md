# 11. Breeder reactor

**Result:** partly. The model carries: 735.1M stored weights (0.310M used per token) reach 1.3061 bits per byte on dev and 1.3171 on the test file, at 773 ns per token under load 28. But the core of the idea, letting each block mature on its own, adds no quality. The speed comes from a buffer per block.

## The picture

About 99.3% of natural uranium is uranium 238, which cannot carry a chain reaction alone. Only 0.7%, uranium 235, can. When uranium 238 catches a spare neutron, it becomes plutonium 239 within a few days, and that can be split. So the small active part slowly turns the large resting mass into fuel. Here the small network (0.14M weights) is the uranium 235, the 735M weights of the blocks are the uranium 238, and the neutrons are the errors that come up anyway while reading.

## What was built

All runs used the CPU of an M1 Max only (10 threads), one seed, text from ClimbMix (the data of nanochat) and nanochat's tokenizer. Numbers are bits per byte on the dev file, where the settings were also chosen, so they are a little too good. Lower is better. The [overview](../README.md) explains the setup, the frozen core and the solved blocks.

Before this idea, all solved blocks were computed again together at a fixed clock, even when a block had seen little that was new. What was built:

- **4 trees** of solved blocks side by side behind the frozen core, all adding to the same output. Each tree picks its block by something else, the state or the pair of the last 2 tokens, and computes with the current state or the one before.
- **A buffer per block.** Blocks are matrices of 128 x 128. The input and error of a token wait in 16 bit in the buffer of their block. When the buffer is full (128 tokens), they go into the sums of the block. When the block has enough new tokens, it is solved again: it matures. Until it first matures, the matrix of its parent group applies.
- **A check on fresh text** at maturing, on tokens the block has not learned from yet. It measures whether its deviation from the parent group helps, stretches or shortens that deviation, and learns how closely it keeps to the parent group from then on.
- Taken from idea 03: half precision, input spread and curvature for each block, trees by token and by state, the check with a learned strength, and a text stream without repeated positions. New here: the buffer and maturing, the check at maturing, the token pair for choosing, a flat choice with its own nodes in between.
- All kernels were checked against numpy or PyTorch, and all 74 tests of the project pass.

"Used per token" counts the core, 4 matrices of 128 x 128 and the centers used for choosing. Of the 735.1M stored weights, 6.9M are matrices of parent groups, used only while a block is not mature and for smoothing. The token tables of the core do not count.

A version that learns on TinyStories is in this folder, see the [overview](../README.md#run-it).

## Results

60M tokens behind the frozen core (1.3888). Times include reading, computing and solving the blocks, but not building the groups at the start (20 steps, about 5M tokens) and not the measurement. They were taken with other programs running, at the load given.

| Version | Stored weights | Used per token | Bits per byte | ns per token |
| --- | ---: | ---: | ---: | ---: |
| Breeder reactor, final run, load 28 | 735.1M | 0.310M | 1.3061 (test 1.3171) | 773 |
| Same setting, another run, load 72 | 735.1M | 0.310M | 1.3053 | 1,283 |
| Smaller, load 60 | 103.0M | 0.243M | 1.3242 | 969 |
| Smaller, block chosen at random (control), load 80 | 103.0M | 0.243M | 1.3883 | 903 |
| Smallest, load 70 | 12.0M | 0.216M | 1.3623 | 1,216 |
| All blocks solved together 12 times instead of maturing | 735M | not given | 1.3042 | not given |
| Old solved blocks, 1 tree, fixed clock (given in the task) | 735M | 0.21M | 1.3483 | 1,333 |
| Germinal forest (idea 03) | 619M | 0.358M | 1.3076 | 1,263 |

The rows with 103M, 103M at random and 12M ran in 1 run on the same text. The test file was measured only once with this design, in the final run.

## What it means

- The 4 checks of the task. Better than the small network that keeps learning: yes, 1.3061 against 1.3879, but that value comes from idea 12 (the core with 71.6M more tokens), not from the same run. More weights clearly better: yes, 12M / 103M / 735M give 1.3623 / 1.3242 / 1.3053. Control clearly worse: half. Random choice is clearly worse (1.3883 against 1.3242), but the fixed clock instead of maturing is not worse (1.3042 against 1.3053). At most 1,017 ns: yes, 773 ns at load 28. At load 48 to 99 the 735M versions took 995 to 1,426 ns. A measurement on a quiet machine is still missing.
- **The core of the idea does not carry.** Whether each block is solved when it has enough tokens of its own, or all together 12 times in a run, makes no difference to quality. The fast solving comes from the buffer per block, which loads the matrices only rarely, and from half precision. Maturing keeps a small edge in time: storing and solving took 258 ns against 311 ns with the fixed clock, but with different trees at load 57 and 48, so only roughly.
- Stale errors in the buffer cost nothing measurable: maturing against solving all together gave 1.3712 / 1.3711 (3.1M tokens, 103M weights) and 1.3053 / 1.3042 (60M tokens, 735M weights). A maturing limit that grows with the block hardly matters (1.3576 / 1.3571).
- Where the quality comes from, at 735M weights: the check on fresh text brought 0.0165 (1.3287 to 1.3122), choosing by the token pair instead of 1 token 1.3111 to 1.3053. The text stream without repeated positions was 0.004 worse, but on other text, so it is no proof that repeats help. The split into state, pair and earlier state was not switched off part by part, only token against pair.
- The smallest size looks too bad: its parent groups overshoot (stretched down to -5), and idea 03 reaches 1.3516 with 10.3M. So the gap from small to large looks somewhat better than it is. The gap from 103M to 735M does not.
- 2 runs of the same setting gave 1.3061 and 1.3053, so differences around 0.001 mean nothing. With the check on fresh text alone, 0.005 were still missing to the germinal forest (1.3076 with 619M weights at 1,263 ns). Choosing by the token pair closed that gap too.
- Mistakes the report names: 2 queued runs were changed while they waited (1 crashed, 1 stopped early), 1 script was changed during its run, and some small probes outside the queue took up to 60 s instead of 30 s, 1 with 2 threads. They may have disturbed the times of other runs.

## Open

- 300M tokens (the old solved blocks reach 1.338 on the test file there).
- The time on a quiet machine.
- Saving the model (the version in this folder saves it, turned into a germinal forest). The native answer program does not know the blocks yet. 735M weights need about 16 GB of memory by calculation.
- Joining the blocks with the wide core from idea 12. Idea 03 shows that about 77% of the gain remains there, but at 1,776 ns. The buffer and half precision from here might shorten that. Not measured.
- Braking the step size of the parent groups at small sizes.
- A second seed.
