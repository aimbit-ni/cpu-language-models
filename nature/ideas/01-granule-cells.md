# 01. Granule cells

**Result:** does not carry. Behind the frozen core, 537M stored weights improve dev from 1.3888 to 1.3744 bits per byte, while the solved blocks reach 1.3657 with only 10M.

## The picture

Granule cells in the cerebellum are tiny, and there are very many of them. Each one has only about 4 inputs. Four coarse signals together are already an address: the cell that fits them is reached directly, nothing has to be searched. Source: [Litwin-Kumar 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5379477), related in machine learning: [Memory Layers](https://arxiv.org/abs/2412.09764).

## What was built

All runs used the CPU of an M1 Max only, one seed, text from ClimbMix (the data of nanochat) and nanochat's tokenizer. Numbers are bits per byte on the dev file, where the settings were also chosen, so they are a little too good. Lower is better. The [overview](../README.md) explains the setup.

The first plan: 44 banks of 65,536 cells each, 738M weights, the cells learning in place of an MLP layer. What was really built:

- The state of the network is turned into groups of 16 signals. In each group the strongest signal wins, which gives 4 bits.
- Each bank reads 4 groups. Their 4 winners pick 1 of 16^4 = 65,536 cells.
- A cell is a single neuron: 128 weights in, 128 weights out, stored in half precision. Only the picked cells compute and learn.
- The directions that make the signals are drawn at random and do not learn.
- The cells learn right after each sequence. All threads write without a lock.
- The cells can sit behind every layer, and the gradient flows through them into the core. Or they sit behind the last layer of the frozen core (2 layers, width 128, 0.14M weights, trained on 200M tokens).
- Checked against PyTorch: addresses, loss, gradients of the core through the cells and of the cells themselves (deviation under 1%).

The code of this idea is not part of this repository.

## Results

All rows: 60M tokens, dev. The times were taken under heavy load from other runs (load 140 to 220). In brackets: the small network timed in the same run, and the ratio.

| Version | Stored weights | Used per token | Bits per byte | ns per token |
| --- | ---: | ---: | ---: | ---: |
| Small network from scratch (reference) | 0.14M | 0.14M | 1.448 | 829 |
| Core and cells learn together from scratch, 16 banks per layer, k1 = 100 | 537M | 0.244M | 1.4490 | 1,640 (926, 1.77) |
| Frozen core alone (reference) | 0.14M | 0.14M | 1.3888 | not given |
| Frozen core + 32 banks behind the last layer, k1 = 30 | 537M | 0.228M | 1.3755 | 1,175 (872, 1.35) |
| Same, input weights stay at 0 (k1 = 0), 268M of the weights learn | 537M | 0.228M | 1.3744 | 1,237 (898, 1.38) |
| Frozen core + solved blocks (reference) | 10 / 100 / 735M | not given | 1.3657 / 1.3531 / 1.3483 | 680 / 792 / 1,333 |

k0 and k1 are settings of the learning rule. k1 = 0 keeps the input weights at 0. The values come from lab measurements that later turned out invalid (below), so they were not chosen cleanly. An early probe with 2M tokens, 2 threads and 16 banks of 256 cells was worse than the core alone (1.3984 against 1.3888). All queued runs together took 461 s of the allowed 30 min.

## What it means

- Learned together with the core from scratch, 537M weights bring nothing: 1.4490 against 1.448 for the small network alone.
- Behind the frozen core they help a little, but less than the solved blocks with 10M weights (1.3657).
- "The input weights do not help" (1.3744 without, 1.3755 with) was measured at this one setting only.
- Why the idea does not carry is not clear. The clean measurement for it never ran.
- **The lab measurements were invalid.** To compare learning rules fast, the states and errors of 6M tokens were stored and the loss was computed in a second-order approximation. The training and test parts came from the same text stream, whose pieces partly overlap: 3.5% of the test positions were already in the training part. Fine addresses can learn such positions by heart. By a rough estimate this explains a large part of the signal. The report keeps these numbers only so that nobody measures them again and believes them. The warning went to all other ideas: never take training and test parts from the same stream.
- Speed: 1,175 to 1,640 ns per token under load, over the 1,017 ns target.
- The 4 checks of the task: better than the small network at equal tokens: no (from scratch). More weights clearly better (3 sizes): not measured, only 1 size. Control with random cells clearly worse: not measured in a real run (in the lab yes, but that lab was invalid). At most 1,017 ns per token: no.
- Side results: cells in half precision cut the time from 2,538 to 1,156 ns per token in a small timing test under load (no log of it was kept). Threads that write without a lock into very few cells make the learned steps deviate by up to 5% in tests (0.2 to 0.6% with 1 thread).
- The owner stopped this idea on December 8, 2026, as one of the 4 weakest.

## Open

- A clean lab: a training part without overlaps and a test part from another file. The script was ready, the run never started.
- The control with random cells and 3 sizes in a real run.
- The frozen core with cells against a core that keeps learning for the same 60M tokens.
- Learned addresses in a real run, cells only behind the last layer from scratch, other values of k0, k1 and rho, a time profile by part.
- Times alone on the machine. The test file was never used.
- The report's next step: the clean lab first, because it decides whether fine addresses carry real signal at all. Then the control and 3 sizes in a real run. Only if both carry are learned addresses worth it.
