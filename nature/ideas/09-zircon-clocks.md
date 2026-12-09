# 09. Zircon clocks

**Result:** does not carry, the gain is not proven. At nearly the same size the clocks match attention but do not beat it: 1.470 against 1.473 and 1.451 against 1.458 bits per byte, gaps smaller than the spread between 2 seeds.

## The picture

A zircon crystal takes in uranium when it forms, but almost no lead. Uranium decays to lead along 2 chains at different speeds, so every crystal carries 2 clocks. If both clocks give the same age, the crystal was left undisturbed. For text: clocks that tell when something appeared and whether once or more often, at a cost that does not grow with the length of the text. Source: [uranium-lead dating](https://en.wikipedia.org/wiki/Uranium%E2%80%93lead_dating).

## What was built

All runs used the CPU of an M1 Max only, one seed, text from ClimbMix (the data of nanochat) and nanochat's tokenizer. Numbers are bits per byte on the dev file, where the settings were also chosen, so they are a little too good. Lower is better. The [overview](../README.md) explains the setup.

The first plan: 32,768 "mineral types", each with its own write and read matrix, 3 fading sums per type with half-lives of 8, 64 and 512 tokens, plus counters, 2 types to write and 2 to read per token, 537M weights in all. What was really built:

- Clocks in place of attention in the small network (2 layers, width 128), trained from scratch: 3 sums that fade at different speeds, the age of what they hold, and types that sort the tokens.
- **Form 1:** what the clocks read is written into the state.
- **Form 2:** the MLP sees what the clocks read directly, as a second input.
- Every token uses all stored weights. Beside them there are 8.7 million entries in tables, which do not count as weights.
- Clocks attached afterwards to the frozen core, with read matrices solved once (10.2M weights each, 20M tokens).
- The part with many weights, types with their own read matrix, was built and checked, but ran only as a function test (0.9M weights, 0.4M tokens, dev +0.0004).
- A context gain: how much the full row helps against at most 32 tokens of context.

The owner ended this idea early. The small first tests ran in part, the step with 3 sizes did not. The code of this idea is not part of this repository.

## Results

From scratch, 20M tokens. The first 4 rows used 128 sequences per step. Rows 1 and 2 are 1 run, rows 3 and 4 another, so their times compare only within each pair. The last 4 rows are the fair comparison added later: 1 run, 20 sequences per step, 32 bit, load about 38.

| Version | Stored weights | Used per token | Bits per byte | ns per token |
| --- | ---: | ---: | ---: | ---: |
| Attention alone, MLP 128 (the small network) | 0.14M | 0.14M | 1.567 | 861 |
| Clocks only, Form 1, MLP 128 | 0.18M | 0.18M | 1.574 | 1,213 |
| Clocks only, Form 2, MLP 128 | 0.21M | 0.21M | 1.540 | 1,180 |
| Clocks only, Form 2, MLP 256 | 0.36M | 0.36M | 1.526 | 1,490 |
| Fair: attention, MLP 256 | 0.20M | 0.20M | 1.473 | 1,322 |
| Fair: clocks, Form 2, MLP 128 | 0.21M | 0.21M | 1.470 | 1,313 |
| Fair: attention, MLP 512 | 0.33M | 0.33M | 1.458 | 1,920 |
| Fair: clocks, Form 2, MLP 256 | 0.36M | 0.36M | 1.451 | 1,733 |

Controls on Form 1 (1.574): 1 clock (half-life 64) instead of 3 gives 1.614, random types 1.594, 3 clocks without the age 1.582. Attention and clocks together: 1.566 in Form 1, 1.558 in Form 2, so in Form 2 worse than the clocks alone. Context gain in the fair comparison: clocks 0.1555 and 0.1563, attention 0.1514 and 0.1517.

## What it means

- The clocks can replace attention. 3 clocks, the age and fitting types each help: 1 clock costs +0.040, random types +0.020, no age +0.008.
- A gain over the small network is not proven. With 128 sequences per step Form 2 was 0.027 better (1.540 against 1.567), but with 50% more weights, and it was slower.
- In the fair comparison the gaps are 0.003 and 0.007, at the same or a slightly shorter time. That is below the spread between 2 seeds, 0.0175 in idea 05 (there with 128 sequences per step). So the clocks equal attention, no clear win.
- Smaller batches help the existing attention much more than the clocks do: 1.567 to 1.483 with 20 instead of 128 sequences per step (measured in idea 07).
- Attached afterwards to the frozen core, the clocks do not carry: from -0.0005 to +0.0854 at strength 0.5 and 1.0, where a solved block on the plain state gave -0.0063 at 0.5. The report concludes that the clocks must learn from the start.
- A trap: an early try at the frozen core showed -0.022 to -0.031. That was a look into the future. A gradient taken from the frozen core holds later targets through its copy mechanism, and it was used as an input to the clocks. With a clean error at most -0.0008 remained. Such a gradient may only be a learning signal, never an input. A test against this leak was added.
- The 4 checks of the task: better than the small network at equal tokens: not proven. More weights clearly better at 3 sizes: not measured (only MLP 128 to 256: 1.540 to 1.526). Control clearly worse: yes for Form 1, not measured for Form 2. At most 1,017 ns per token: no, 1,180 ns at 0.21M and 1,490 ns at 0.36M weights, under load, without half precision.
- Half precision on the matrix unit, 1 thread, load about 100 to 117: the MLP forward and backward went from 3,459 to 1,935 ns (MLP 128) and from 13,772 to 6,990 ns (MLP 512). But with it 1 test of the training step fails (a gradient off by 5.8%, 5% allowed), even after the agent had widened the limits for half precision. Do not take this version; the one from idea 10 passes its tests.

## Open

- Clocks against attention with the same MLP 256, the same small batch and half precision. The report named this the decisive comparison. The fair comparison added later used nearly equal weights in 32 bit instead.
- 60M tokens, 3 sizes of types, types with their own read matrices at a real size, and random types with them.
- Controls and single clock families for Form 2, context beyond 512 tokens, the large run with about 730M weights.
- Half precision with 10 threads, and whether the network learns as well in half precision.
- A second seed. The test file was never used.
