# 02. Open chromatin

**Result:** does not carry. 64 topics with their own weights improve the small network by only 0.0034 bits per byte (1.4902 to 1.4868) and hurt a little at width 192 (1.4521 to 1.4543). The big jump came from the wider network itself.

## The picture

Almost every cell carries the whole genome, but only 2 to 3% of the DNA lies open and can be read. A cell rarely decides what it is, and then works cheaply for a long time with the open part. For text: choose the topic rarely, then compute with the weights of that topic only. Source: [Klemm 2019](https://greenleaf.stanford.edu/s/Klemm-Shipony-Nature-Reviews-2019.pdf), related in machine learning: [experts per topic area](https://arxiv.org/abs/2303.14177).

## What was built

All runs used the CPU of an M1 Max only, one seed, text from ClimbMix (the data of nanochat) and nanochat's tokenizer. Numbers are bits per byte on the dev file, where the settings were also chosen, so they are a little too good. Lower is better. The [overview](../README.md) explains the setup.

The first plan: 22,000 domains of 64 neurons (721M weights). Every 256 tokens, the state picks 7 domains to open, plus an eighth at random so that all of them learn. What was really built:

- **Topic choice.** Each text is split into sections of 16, 32, 64, 64, ... tokens. Each section gets 1 topic, chosen from the mean of the earlier states or from fixed word vectors of the same text. The first section has no past and gets topic 0. A test checks that later tokens change nothing.
- **LSA word vectors:** built from which words occur in the same texts.
- **Domains in the MLP.** Within a section, every MLP matrix is the shared matrix plus the matrix of the open domain, in all layers. Adding them up costs only once per section.
- **Topics in solved blocks** behind the frozen core (2 layers, width 128, 0.14M weights, trained on 200M tokens): each group of states gets its own block per topic. Solved blocks are matrices computed in closed form by least squares instead of gradient steps.
- The MLP in half precision on the CPU's matrix unit.

The code of this idea is not part of this repository.

## Results

All rows: 20M tokens, dev. "Seq." is the number of sequences of 512 tokens per training step. Times are medians under load from other runs (load 26 to 83), compare them only within a run. For the solved blocks, the weights are those added to the core.

| Version | Seq. | Stored weights | Used per token | Bits per byte | ns per token |
| --- | ---: | ---: | ---: | ---: | ---: |
| From scratch, width 128, MLP 128, 32 bit | 32 | 0.14M | 0.14M | 1.4904 | 1,146 |
| Same, MLP in 16 bit | 32 | 0.14M | 0.14M | 1.4902 | 1,007 |
| Plus 64 topics (LSA) | 32 | 4.33M | 0.20M | 1.4868 | 1,007 |
| Control: topic of each section drawn at random | 32 | 4.33M | 0.20M | 1.4931 | 1,273 |
| From scratch, width 192, MLP 384, MLP in 16 bit | 32 | 0.40M | 0.40M | 1.4521 | 1,748 |
| Plus 64 topics (LSA) | 32 | 19.28M | 0.70M | 1.4543 | 2,024 |
| From the core, all learns at 0.3 times the learning rate, no topics | 128 | 0.14M | 0.14M | 1.3897 | 810 |
| Plus 64 topics from the states | 128 | 4.33M | 0.20M | 1.3873 | 936 |
| Control: topics at random | 128 | 4.33M | 0.20M | 1.3906 | 1,075 |
| Frozen core (1.3888) + solved blocks, 78 state groups | 512 | +1.3M | +0.026M | 1.3781 | 699 |
| 78 state groups x 24 topics | 512 | +30.9M | +0.029M | 1.3852 | 687 |
| Control: 78 x 24, topics at random | 512 | +30.9M | +0.029M | 1.3955 | 644 |

The learning rate of the domains (0.003, starting after 15% of the run) was guessed and never tuned. All queued runs together took 564 s.

## What it means

- Topics beat the random control in every learned comparison, but the gap is small: 0.0063 from scratch, 0.0033 from the core, 0.0103 with the blocks.
- Against the same network without topics they bring at most 0.0034. With the blocks, 30.9M weights with topics were worse than 1.3M without (1.3852 against 1.3781). At width 192 the topics hurt a little.
- **Upper bound:** the whole core learned 1 of 8 topics, recognized in hindsight from the whole window, and was measured on dev windows of that topic. Topic 0: core 1.3548, core trained on 6.9M tokens of all topics 1.3586, core trained on its own topic 1.3376 (5.9M tokens). Topic 1: 1.5472, 1.5503, 1.5363. Topic 2: 1.3242, 1.3273, 1.3132.
- **Estimate against reality.** A second-order estimate on text halves from separate files gave 0.0399 bits per byte for 64 LSA topics, 0.0754 for 512, and 0.0020 for 64 random topics. Learning delivered 0.0034 instead of about 0.04. Why is not clear. The report names possible reasons: the estimate sums over 4 matrices and may count the same gain several times (1 matrix alone: about 0.010), the curvature is only approximated, 20M tokens are few for 64 domains, or the learning rule is bad.
- **What carried was the wider network:** width 192, MLP 384, 0.40M weights all used per token, 1.4521 against 1.4902 after 20M tokens, at 1.7 times the time.
- **Half precision has open questions.** At standard width all 76 tests pass, and the 16-bit MLP learned as well as 32 bit (1.4902 against 1.4904). At width 192 with MLP 384, 2 tests fail. At width 256 with MLP 512, 4 fail. The agent had already loosened the limits (for MLP gradients from 0.5% to 5%). The cause is probably neurons near 0 that flip through rounding, which is not proven. There is no 32-bit training run at width 192, so it is open whether 1.4521 holds in full precision.
- The 4 checks of the task: better than the small network at equal tokens: barely yes at width 128 (1.4868 against 1.4902, from the core 1.3873 against 1.3897), no at width 192, with one seed partly chance. More weights clearly better (3 sizes): no. Control clearly worse: yes, but by a small gap. At most 1,017 ns per token: only for the small network (1,007 ns under load). 730M weights were never computed.
- The owner stopped this idea on December 8, 2026.

## Open

- Domains solved in rounds instead of learned in small steps. This would have been the real test of the estimated gain. It was stopped on request before it started.
- Topic choice in the germinal forest of [idea 03](03-germinal-center.md), with a random control: built, but only a tiny trial on 1 thread ran (0.3M tokens), which says nothing about quality.
- Which matrices carry the gain per topic, and the learning rate of the domains.
- More than 64 topics, 60M tokens, width 192 in 32 bit, other batch sizes, times without load, more seeds, the test file.
- The report's next step: follow the wider network, not the topics. First width 192 in 32 bit against 16 bit, then the cause of the failing tests. Of the topics, at most the germinal forest run is still worth it.
