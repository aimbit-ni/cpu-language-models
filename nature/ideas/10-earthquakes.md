# 10. Earthquakes

**Result:** does not carry. Parts chosen by "earthquakes" learn no better than parts chosen at random (1.5668 against 1.5640 bits per byte) and worse than when everything learns (1.4969). 2 side findings remain: half precision on the matrix unit, and a wider state.

## The picture

A fault in the crust stays locked while stress builds up. When the stress overcomes the friction, it slips at once, and then it is quiet again. For a model: most parts only compute forward. A part learns only when its errors pull in the same direction, then with large steps until it is calm again, and it makes its neighbors more sensitive. Source: [USGS on the 1906 earthquake](https://earthquake.usgs.gov/earthquakes/events/1906calif/18april/reid.php).

## What was built

All runs used the CPU of an M1 Max only, one seed, text from ClimbMix (the data of nanochat) and nanochat's tokenizer. Numbers are bits per byte on the dev file, where the settings were also chosen, so they are a little too good. Lower is better. The [overview](../README.md) explains the setup.

The first plan measured every 16th token. If only 10% of the blocks learn, a token could use about 2.5 times as many weights in the same time. The plan also made the neighbors of a learning block more sensitive; the report does not mention this. What was really built:

- **In the dense network,** trained from scratch: the MLP is split into plates of 32 neurons. 10% of the plates compute backward and learn, every 16th sequence measures the stress everywhere. Variants: resting plates pass the error on, or learn along from every 16th or 4th sequence. Control: 10% at random.
- **In the solved blocks** behind the frozen core: up to 4 trees of blocks side by side, 31% of the blocks awake, chosen by earthquake, at random, or tree by tree in turn.
- **Half precision on the matrix unit** of the M1. It computes 32 x 32 products per instruction in 16 bit instead of 16 x 16. Apple's Accelerate does not use this for its matrix product, so the code talks to the unit directly. The weights stay in full precision, only a copy for the current step is half. Gradients are scaled by their largest value before the conversion and summed in full precision. Apple does not document these instructions, and the code ran only on this M1 Max.
- Other network shapes with half precision: wider state, wider MLP, more layers.

The code of this idea is not part of this repository.

## Results

From scratch, 2 layers, 20M tokens, 64 sequences per step, every token uses all weights. Rows 1 to 4 are 1 run, row 5 a second run, rows 6 and 7 a third, the last 2 rows a fourth. Times under load (28 to 134), compare them only within a run.

| Version | Stored weights | Used per token | Bits per byte | ns per token |
| --- | ---: | ---: | ---: | ---: |
| Width 128, MLP 256, everything learns | 0.20M | 0.20M | 1.5176 | 1,050 |
| Width 128, MLP 640, everything learns | 0.40M | 0.40M | 1.4969 | 1,946 |
| Same, earthquakes, 10% learn | 0.40M | 0.40M | 1.5668 | 1,379 |
| Same, random 10% learn | 0.40M | 0.40M | 1.5640 | 1,216 |
| Same, earthquakes, resting plates pass the error on | 0.40M | 0.40M | 1.5458 | 1,640 |
| Width 128, MLP 640, full precision | 0.40M | 0.40M | 1.4972 | 2,296 |
| Same, half precision | 0.40M | 0.40M | 1.4964 | 1,437 |
| Width 128, MLP 1,280, half precision | 0.73M | 0.73M | 1.4952 | 1,956 |
| Width 256, MLP 640, half precision | 0.80M | 0.80M | 1.4504 | 2,412 |

Solved blocks behind the frozen core (1.3888), 8M tokens, 128 sequences per step, 31% awake. Times are reading plus solving:

| Version | Stored weights | Used per token | Bits per byte | ns per token |
| --- | ---: | ---: | ---: | ---: |
| 4 trees of 16 blocks, earthquakes | 1.06M | not given | 1.3921 | 1,151 + 18 |
| 4 trees of 16 blocks, random | 1.06M | not given | 1.3920 | 1,341 + 20 |
| 4 trees of 64 blocks, earthquakes | 4.23M | not given | 1.4009 | 1,240 + 38 |
| 4 trees of 64 blocks, random | 4.23M | not given | 1.4040 | 1,099 + 31 |

## What it means

- Earthquakes do not beat chance, and they are worse than the smaller network in which everything learns (1.5176).
- Of the gap to 1.4969, about 0.018 comes from the Muon optimizer working on each plate alone, about 0.021 from the error that resting plates do not pass on (passing it on gave 1.5458). The rest, about 0.03, stays even when the error is passed on, probably because each plate learns too rarely.
- In the solved blocks, earthquakes and chance are equal at 1.06M weights, earthquakes are 0.003 better at 4.23M, and both are worse than the core without blocks. The runs where all blocks were awake used strength 0.25 instead of 0.5, so they differ in 2 things. 4 trees instead of 1 bring nothing at the same number of weights.
- Why choosing cannot pay much: the strongest 10% of the blocks carry only 18% to 25% of the possible gain, the strongest 20% carry 31% to 42%. The cheap stress measure follows the real signal well (correlation 0.80 and 0.73), so it was probably not the cause.
- The 4 checks of the task, for earthquakes: better than the small network at equal tokens: no. More weights clearly better: no (4M worse than 1M). Control clearly worse: no. At most 1,017 ns per token: not reached (width 256: 2,412 ns; MLP 640 at width 128: 1,116 ns at best, both under load).
- **Half precision** keeps the quality (1.4972 and 1.4964 in the same run; 1.4969 in an earlier run in full precision, so the difference is noise). A whole step with MLP 640 on 10 threads went from 1,873 to 1,209 ns per token on average, the MLP forward plus backward from 359 + 619 to 112 + 262 ns, about 2.6 times faster. 3 times the weights then cost 1.17 to 1.21 times the small network. At MLP 128 there is no gain: on 1 thread the backward pass of a layer went from 232 to 292 ns per token, slower.
- At the end one test limit was loosened from 0.5% to 1%, after one seed gave 0.53%. The report traces this to rounding: this seed makes rounding 4 to 13 times as strong as 7 others, which stay at 0.05% to 0.11%. All 75 tests pass.
- **Wider state:** at width 128 more neurons or 4 layers bring almost nothing (1.4952, 1.4955), width 256 brings 0.046. The token tables grow with the width and do not count as weights; how much of the gain comes from them was not measured. The task file first gave 128 sequences per step for these runs. It was 64, which matters, because smaller batches alone help a lot.

## Open

- Half precision for the first stage of the output: only checked for correctness, speed and quality not measured.
- 60M tokens with half precision, so the comparison with the small network at equal tokens (1.448).
- Width 256 with MLP 256, width 256 with 1 layer and MLP 512, width 192 with MLP 384, the split of the time at width 256, width 256 under 1,017 ns.
- Earthquakes with 10M, 100M and 735M weights, times without load, more seeds, the test file.
- Attention and the copy mechanism in half precision were not built.
