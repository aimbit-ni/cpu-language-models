# 06. River network

**Result:** partly. Alone behind the frozen core it works (1.3888 to 1.3447 bits per byte with 231.4M stored weights), but it is worse and slower than the germinal forest (1.3235), and next to the germinal forest its narrow stages add only 0.001.

## The picture

A river network has many tiny streams and few wide rivers. The width of a river grows about with the square root of the water it carries. Water that starts at one source always takes the same path down to the mouth. Sources: [overview](https://blogs.ubc.ca/beaton/files/2015/02/Eaton-2010-TiFG.pdf), [watersheds](https://www.nature.com/articles/s43017-023-00511-z).

## What was built

All runs used the CPU of an M1 Max only (10 threads), one seed, text from ClimbMix (the data of nanochat) and nanochat's tokenizer. Numbers are bits per byte on the dev file, where the settings were also chosen, so they are a little too good. Lower is better. The [overview](../README.md) explains the setup, the frozen core and the solved blocks.

The first plan had 5 stages with 1, 16, 256, 4,096 and 65,536 blocks, from 256 down to 16 wide. The state picks the source, which fixes the path to the mouth, and every block on the path adds its correction. What was built:

- A tree behind the frozen core (2 layers, width 128, 0.14M weights, trained on 200M tokens, 1.3888 on dev). At the top a few wide blocks with full matrices (the branches, 25 x 25 = 625 of them). Below them stages with very many narrow blocks of rank 16 and 8. Every token runs through all stages of its path.
- All weights are solved blocks. They are computed in rounds, and each stage only fits what the stages above leave over.
- The wide blocks read the last 4 end states of the core, and on request also means over earlier ones.
- An option to add the narrow stages behind the trees of the germinal forest (idea 03). There the branches of the river network only choose the path: the narrow stages hang on their own tree beside the germinal forest, not on its blocks.
- All kernels were checked against PyTorch. Taken from other ideas: the germinal forest, the core and output in half precision, and a text stream without repeated positions (idea 03).
- The plan also had a border that moves toward the better of 2 paths. The report does not mention it.

The code of this idea is not part of this repository.

## Results

River network alone behind the frozen core. "Used per token" is given only for the last row, without the core:

| Version | Stored weights | Used per token | Tokens | Bits per byte | ns per token |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen core, nothing added | 0.14M | 0.14M | 0 | 1.3888 | |
| 625 branches, 1 state | 10.3M | not given | 28M | 1.3666 | not given |
| 625 branches, 4 states | 41.0M | not given | 28M | 1.3585 | not given |
| 625 branches, 1 state, 2 narrow stages | 200.6M | not given | 28M | 1.3613 | not given |
| 625 branches, 4 states, 2 narrow stages | 231.4M | not given | 28M | 1.3537 | not given |
| Same, longer run | 231.4M | 0.079M | 57M | 1.3447 | 1,606 |

The summary of all ideas gives 60M tokens for the last row. The report says 57M, which is used here. The 1,606 ns (under load) split into core 233, blocks 378, output 434, collecting sums 416 and solving 144. The small network took 996 ns in the same slot.

Narrow stages behind the germinal forest, 60M tokens each, times under load. Here "used per token" includes the core:

| Version | Stored weights | Used per token | Bits per byte | ns per token |
| --- | ---: | ---: | ---: | ---: |
| Germinal forest alone | 94.8M | 0.266M | 1.3235 | 705 |
| Plus narrow stages, path chosen by the end state | 283.6M | 0.278M | 1.3225 | 949 |
| Plus narrow stages, path chosen by the last 2 states | 285.6M | 0.288M | 1.3224 | 1,000 |
| Control: the same with random paths | 287.1M | 0.289M | 1.3236 | 984 |

## What it means

- Alone, the river network works: 1.3888 to 1.3447. For comparison, the task gave one tree of solved blocks with a fixed clock at 1.3531 (100M weights) and 1.3483 (735M weights). But it is behind the germinal forest (1.3235 with 94.8M) and too slow: 1,606 ns per token under load, where at most 1,017 is allowed.
- Next to the germinal forest the narrow stages bring 0.001 for 189M more weights and about 250 ns more per token. That is not worth it.
- Chosen paths beat random paths, but only by 0.0011 and 0.0012. With one seed, how big chance is here was not measured.
- A guess of the report: in the germinal forest, the blocks that choose by the end state gain only 0.007 nats per token over their mothers (about 0.002 bits per byte), so even finer groups find little there.
- Small probes beside the queue (2 threads, 8M tokens, a small germinal forest at 1.3703): with narrow stages, random paths or 2 extra trees that read 2 and 3 positions back, all landed between 1.3692 and 1.3707.
- Repeated text: the training loss of the long run rose at the end from 4.336 to 4.393. The cause was the text stream, which gave out parts of a file again, up to 28% in one round. When the next file began, the advantage from memorizing was gone. So the training loss of the first 4 runs looked too good, most of all for the narrow stages, and only the dev values count. The fix, a stream that gives each position once, came from idea 03.
- The steps of the narrow stages were probably too strong in the long run. A small probe without repeated text: 1.3841 without narrow stages, 1.3878 with the steps of the long run, 1.3840 with weaker steps. The germinal forest runs used the weaker steps.
- Mistakes: some rows of the first 2 runs were invalid because of bugs, which are fixed and have a test. One short timing run measured the small network on the test file by mistake; that value was not used.
- The 4 checks of the task, river network alone: better than the small network that keeps learning: not measured on dev (better than the frozen core: yes). More weights clearly better at 3 sizes: not shown, since 10M, 41M and 231M get better but are built differently. Control clearly worse: not cleanly measured. At most 1,017 ns: no. Narrow stages behind the germinal forest: 189M more weights bring 0.001, the control is only 0.0012 worse, the time is within the limit (949 to 1,000 ns under load).

## Open

- No state of this idea was measured on the test file.
- Whether the long run would have been better with the weaker steps.
- The speed-ups made after the long run (half precision, choosing among all children at once, scattering only every 4th step) were not measured in a real run of the river network alone.
- Means over the last 16 or 64 states as extra input. An estimate without training saw about 15% more possible gain than with 4 states. The code exists, nothing was measured.
- The report advises not to follow the narrow stages further. It guesses that the bottleneck is the frozen core, not how fine the groups are: in idea 10 the narrow state was the bottleneck (20M tokens from scratch: width 256 at 1.4504, only a wider MLP at 1.495).
