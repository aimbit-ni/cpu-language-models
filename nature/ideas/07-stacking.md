# 07. Stacking similar states

**Result:** does not carry. A network that learns from stacks of similar states gains at most 0.005 bits per byte, where solved blocks gain 0.02 to 0.04. The search for the reason gave a much better core: 1.3425 after 60M tokens from scratch (test file 1.3551), but at 2,396 to 3,647 ns per token under load it is too slow.

## The picture

In seismic surveys the same point underground is measured many times, and the echoes are added up. This is called stacking. The noise averages out and the signal stays. Source: [SEG wiki](https://wiki.seg.org/wiki/Normal-moveout_correction).

## What was built

All runs used the CPU of an M1 Max only, one seed, text from ClimbMix (the data of nanochat) and nanochat's tokenizer. Numbers are bits per byte on the dev file, where the settings were also chosen, so they are a little too good. Lower is better. The [overview](../README.md) explains the setup. The code of this idea is not part of this repository.

**Stacking, the original idea.** The core (2 layers, width 128, 0.14M weights, trained on 200M tokens, 1.3888 on dev) is frozen. Similar end states of the core go into the same bin of a balanced tree (the first plan sorted by the last token plus about 16 signs of the state). A bin of 32 positions becomes one training example: the mean state and the mean derivative. The first plan used the mean distribution of the next tokens instead; in a first probe that was worse (+0.0099). From these examples a wide MLP learns a correction to the core. When the model runs, the MLP computes directly on every token, without bins and without counting, so it stays a network. Controls: the same number of single tokens (every 32nd token), and stacks of random positions.

**The recipe that came out of the search,** for a core trained from scratch:

- Small batches: 20 sequences per step instead of 128.
- Shared token vectors, the part of stacking that remained: the vector of a token is its own part plus a part of its subgroup (16 tokens) plus a part of its group (256 tokens), with the same groups as in the output. At the end all parts are folded into one vector, so the finished model is not bigger.
- The learning rate falls at the end to 15% instead of 2%, and the stored weights are the mean of the last tenth of the run (1.3425 against 1.3452 for the last state).
- The wide core: width 256, MLP 640, 2 layers, computed in half precision. Half against full precision made no difference in quality beyond noise.

## Results

Stacking behind the frozen core (1.3888), 60M tokens, 1.97M examples per version. The change on dev at a quarter, half and full strength of the correction. The report gives no weights used per token, and the time per token was never measured in a real run. Only parts were timed, under load: reading with derivatives 477 to 525 ns, sorting 159 to 199 ns per token, learning 0.1 to 0.4 µs per token.

| Version | Added stored weights | Change at 1/4 / 1/2 / full strength |
| --- | ---: | --- |
| Stacks of 32, 512 neurons | 0.13M | -0.0010 / -0.0013 / +0.0003 |
| Stacks of 32, 2,048 neurons | 0.53M | -0.0026 / -0.0032 / +0.0010 |
| Stacks of 32, 8,192 neurons | 2.11M | -0.0046 / -0.0050 / +0.0055 |
| Every 32nd token alone, 8,192 neurons | 2.11M | -0.0029 / -0.0019 / +0.0116 |
| Control: random stacks, 8,192 neurons | 2.11M | +0.0015 / +0.0095 / +0.0446 |

The cores, trained from scratch. Token tables are counted separately: 17.4M for the wide core, 8.7M for the others.

| Version | Stored weights | Used per token | Tokens | Bits per byte (test file) | ns per token |
| --- | ---: | ---: | ---: | ---: | ---: |
| Wide core, new recipe | 0.80M | 0.80M | 60M | 1.3425 (1.3551) | 3,647 (load 42) |
| Small core, new recipe | 0.14M | 0.14M | 60M | 1.4137 (1.4266) | 1,648 (load 44) |
| Old core, old recipe | 0.14M | 0.14M | 200M | 1.3888 (1.402) | 901 |
| Small network, old recipe | 0.14M | 0.14M | 60M | 1.448 | not given |

The 60M-token training runs took 99 s (small) and 219 s (wide).

## What it means

- **Stacking:** bigger is better, but tiny (-0.0013, -0.0032, -0.0050 for 0.13M, 0.53M, 2.11M). Random stacks hurt, so the control passed. Letting the core simply learn on brought -0.0009 (measured in idea 12 with 72M tokens), so stacking barely beats it.
- A quick test before training replaced every state by the mean of its bin. With the best bins (a tree in the metric of the output) the loss rose by 0.1340 (8 per bin) and 0.1871 (32 per bin), with random bins by 0.6026 and 0.6879. A solved matrix instead of the MLP brought nothing (0.0000 to +0.0009), and more inputs (the state after layer 1, the token vector) brought no gain.
- **Why it fails:** the signal sits in fine differences between states, not in coarse ones. A check on 2 halves of the text gives an upper bound (an approximation) of 0 with 1 region, 0.0021 with 1,024 regions and 0.0188 with 65,536 regions. A stack averages exactly the fine part away. Finding it needs many small regions with their own weights, as in solved blocks.
- A forest of bin means (a probe only, it would be a table and not weights): a second-order estimate promised -0.013, the real loss rose by 0.015. The estimate underrated the curvature about 4 times, and even with curvature per bin the best change was -0.0023. The report's lesson: always check such estimates on the real loss.
- **The recipe:** small batches are the biggest cheap gain. 128 to 20 sequences per step brings 0.084 (1.5667 to 1.4831, small network, 20M tokens), fewer than 20 brings almost nothing more. Probably there were simply too few learning steps for so little text before (305 instead of 1,953 at 20M tokens), a guess of the report.
- Shared token vectors bring 0.0095, with random groups only 0.0008 (1.4670 against 1.4757 with random groups and 1.4765 without groups), so this control passed too.
- More weights help: 0.14M, 0.40M and 0.80M reach 1.4670, 1.4226 and 1.4063 at 20M tokens. The token tables grow with them, and their share was not measured separately. Width brings 0.057 to 0.061, the small batch 0.028 to 0.032, and both add up.
- The gain of the recipe shrinks with more text: small network, old against new recipe, 0.100 at 20M tokens (1.5667 to 1.4670) and 0.034 at 60M (1.448 to 1.4137).
- At equal time (30 s of learning each) all shapes lie close, from 1.4453 to 1.4622, with width 192 and MLP 384 slightly ahead. In that run the shared vectors still rewrote the whole token table every step, which slows wide networks more. This was fixed later but not measured again.
- **Speed:** a profile under load gave 2,480 ns per token for the wide core (MLP 670, attention 396, output 368, the part that copies an earlier token 200, waiting at the end of the step about 420, learning 424). It costs about 1.9 times the small one and cannot meet 1,017 ns. For the small core it is open: 893 to 1,135 ns in the 20M-token runs and 1,648 ns in the 60M-token run, always under load.
- Honesty notes from the report: the queue took 1,927 s in total (32 min, about 30 were agreed). Several probes outside the queue ran longer than the allowed 30 s. One test limit was changed at the end, from 1e-5 absolute to 1e-6 relative, for a rounding difference.

## Open

- The blocks of the germinal forest (idea 03) on the wide core.
- The speed of both cores on an idle machine, also with 24 sequences on 8 threads or 26 on 10.
- Width 192 with MLP 384 against the wide core at equal time over more than 30 s.
- The wide core with 200M tokens, to see how much of the recipe remains in long training. At 200M tokens the gain is probably smaller.
- Answering with the wide core was not tried. The stacking version that runs in one stream was only tried briefly.
