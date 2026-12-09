# 05. Retinal waves

**Result:** does not carry. Practice on made-up sequences gave no gain: the best version reached 1.5674 bits per byte, text only 1.5666 (20M tokens).

## The picture

In mice, waves of activity run across the retina before the eyes open. The retina makes them by itself, and they exercise the wiring of the visual system before it sees anything. The idea: let a language model practice on made-up sequences before or while it reads real text. Source: [Ge 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8841103), related in machine learning: [practice tasks for small transformers](https://arxiv.org/abs/2505.22308v1), [for image models](https://arxiv.org/abs/2511.13945).

## What was built

All runs used the CPU of an M1 Max only, one seed, text from ClimbMix (the data of nanochat) and nanochat's tokenizer. Numbers are bits per byte on the dev file, where the settings were also chosen, so they are a little too good. Lower is better. The [overview](../README.md) explains the setup.

This idea changed the small network itself and trained it from scratch, without the frozen core: width 128, MLP 128, 2 layers, 0.14M stored weights, all used per token. Every run read 20M tokens, and the practice tokens count within these 20M.

- A generator of practice sequences with freshly drawn random tokens, in 7 kinds: repeat, remember pairs, duplicate keys, brackets, changing topic, distances, and an invented language. It makes 220M tokens/s on one core.
- Practice first, then text: 0.3M or 1M practice tokens. The variants differ in which parts are kept after practice (everything or only the attention), whether only the targets that can be derived count in the loss, whether token vectors and output learn too, and whether token vectors are kept as small during practice as at the start of text.
- No practice first, but 2% practice sequences mixed into the text (the first plan said about 1%).
- 2 extra measures. Context gain: the loss on the same 16 targets with at most 24 tokens before, minus the loss with about 500 tokens before. Copy test: the share of targets that get more than 50% probability.
- A check of what good wiring could bring at all: the new network got the finished wiring of the core (trained on 200M tokens of text), and its token tables started fresh.
- Side work: the MLP in half precision on the matrix unit, and a way to grow a network in depth. The code of this idea is not part of this repository.

## Results

All rows: 20M tokens from scratch, dev. The times were taken with heavy other load on the machine (load 44 to 189) and are not valid as speed: the same network needed 1,039 to 1,299 ns instead of 829.

| Version | Stored weights | Used per token | Bits per byte | Copy test | ns per token |
| --- | ---: | ---: | ---: | ---: | ---: |
| Text only | 0.14M | 0.14M | 1.5669 | 62% | 1,299 |
| Text only, same run again | 0.14M | 0.14M | 1.5666 | 63% | 1,039 |
| Text only, other seed | 0.14M | 0.14M | 1.5844 | 60% | 1,424 |
| 1M practice, only derivable targets count, everything kept | 0.14M | 0.14M | 1.6185 | 65% | 1,717 |
| 1M practice, all targets count, everything kept | 0.14M | 0.14M | 1.5868 | 55% | 1,849 |
| 1M practice, only the attention kept | 0.14M | 0.14M | 1.5753 | 62% | 898 |
| Same, token vectors small during practice (best) | 0.14M | 0.14M | 1.5674 | 62% | 1,071 |
| No practice first, 2% practice inside the text | 0.14M | 0.14M | 1.5720 | 95% | 1,180 |

## What it means

- No version beats text only. The best one is equal (1.5674 against 1.5666). The network learns the practice tasks fast, but this does not help it on text.
- 2% practice inside the text raised the copy test from 63% to 95%. The loss on text did not get better (1.5720).
- The context gain stayed between 0.789 and 0.807 in all versions in the table (text only: 0.790 and 0.791).
- Chance is large: 2 seeds of the same network lie 0.0175 apart at 20M tokens (the order of the text changes too), the same run twice only 0.0003. Differences below about 0.02 are only hints.
- The wiring check is a guide, not a strict upper bound, because the core had also read the text these runs read. With the core's wiring the network was 0.025 better after 20M tokens (1.5414) but only 0.007 better after 60M tokens (1.4398 against 1.4469 for text only). The report reads this as a sign that a head start does not last when there is much text.
- The core's wiring with shuffled weights was clearly worse than the ordered one (1.5958 against 1.5414). That is a control for the wiring of the core, not for the practice.
- Half precision: the MLP alone, on 1 thread under load, got 1.11 times faster at MLP 128 (324 to 290 ns per token), 1.36 times at MLP 512 (979 to 718 ns) and 1.59 times at MLP 1,024 (2,132 to 1,342 ns). It matches PyTorch within 0.1 to 0.3%. The whole training step with it is not safe: at MLP 512 tests fail (a loss off by 0.0075 where 0.005 is allowed, a derivative off by 7% where 6% is allowed). These limits were set after the first deviations and raised once. The cause is not clear, probably address bits that flip through rounding (a guess). It was never used to train on text, and the summary of all ideas warns against using this version.
- The 4 checks of the task: better than the small network at equal tokens: no. More weights clearly better: not measured. Control clearly worse: not measured for the practice. At most 1,017 ns per token: not shown, all times were under load.
- The owner stopped this idea on December 8, 2026, as one of the 4 weakest.

## Open

- Growing in depth (start small, then add layers) was built but never measured: the run was still waiting in the queue when the idea was stopped. Only checked: the grown network first computes exactly the same, and afterwards all layers learn.
- The control of the idea itself, shuffling the practiced weights, was not measured. The first run with it was aborted after 240 s.
- Practice with a bigger network, or with 30M or 60M tokens.
- Time per token with half precision in real training on 10 threads.
- The test file was not used.
- The report's next step: measure growing at equal total time (big from scratch, small, and small then big in the same run), in full precision first.
