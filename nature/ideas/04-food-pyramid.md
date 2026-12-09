# 04. Food pyramid

**Result:** does not carry. A tower for the most uncertain third of the tokens reaches 1.5487 bits per byte, against 1.5454 without it from the same start and 1.5477 for a random third, at about twice the time.

## The picture

In a food pyramid, only a small part of the energy of one level reaches the level above it. So each level up can feed far fewer animals than the one below. For text, the idea takes surprise as the food: a bigger network should only compute where enough surprise has gathered below it. Source: [Eddy 2021](https://repository.library.noaa.gov/view/noaa/57926).

## What was built

All runs used the CPU of an M1 Max only, one seed, text from ClimbMix (the data of nanochat) and nanochat's tokenizer. Numbers are bits per byte on the dev file, where the settings were also chosen, so they are a little too good. Lower is better. The [overview](../README.md) explains the setup.

The first plan: 5 levels from 67,000 to 670M weights, 744M in all. Each higher level collects surprise and computes only above a threshold, on average a tenth as often as the level below, and its result is added to all later states. This was never built. Only 1 extra level was built, in 2 versions:

1. **Stage** (first version, later replaced): a wide MLP eats the states of the last tokens as soon as enough surprise has gathered. Its result goes to the later tokens, weighted by age.
2. **Tower** (second version): only the selected tokens run, as a shorter text, through extra layers of attention and wide MLP. They are selected by the uncertainty of a cheap head about the next token ("hunger"). Controls: random tokens and a fixed clock.
3. Matrix multiplication in half precision on the CPU's matrix unit, to make the tower affordable.

The trigger is never a token that has not been read yet. Both versions are written in C and checked against PyTorch (values and gradients). A test changes all tokens from position 30 on and checks that neither the selection nor the losses before it change. The code of this idea is not part of this repository.

## Results

Dev, times under load from other runs, valid at most as ratios within a run. "Seq." is the number of sequences of 512 tokens per training step.

| Version | Tokens | Seq. | Stored weights | Used per token | Bits per byte | ns per token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Run 1: stage on the core** (2 layers, width 128, trained on 200M tokens, keeps learning at 0.2 times the learning rate) | | | | | | |
| Without stage | 20M | 128 | 0.14M | 0.137M | 1.3889 | 881 |
| Stage, triggered by surprise | 20M | 128 | 0.50M | 0.254M | 1.3873 | 1,435 |
| Stage at random | 20M | 128 | 0.50M | 0.254M | 1.3880 | 1,359 |
| Stage, triggered by hunger (uncertainty) | 20M | 128 | 0.50M | 0.254M | 1.3871 | 1,395 |
| **Run 3: tower from scratch** (width 128, tower of 2 layers with 512 neurons, half precision) | | | | | | |
| No tower, usual start | 16M | 64 | 0.14M | 0.137M | 1.5352 | 1,011 |
| No tower, quiet start | 16M | 64 | 0.14M | 0.137M | 1.5454 | 1,162 |
| Tower for the most uncertain third, quiet start | 16M | 64 | 0.46M | 0.269M | 1.5487 | 2,036 |
| Tower for a random third, quiet start | 16M | 64 | 0.46M | 0.269M | 1.5477 | 1,725 |
| Tower for all tokens, quiet start | 16M | 64 | 0.46M | 0.461M | 1.5383 | 3,203 |

In run 1 the stage has one meal per 4 tokens, eats 4 states per meal and has 512 neurons. "Quiet start" means that the 2 normal layers change nothing at the start. All queued runs together took 312 s of about 30 min.

## What it means

- **Run 1:** at most 0.0018 better than without the stage, at about 1.6 times the time. The gap to random is only 0.0007 to 0.0009. With one seed this is not secured.
- **Run 3:** the tower is 0.0033 worse than the network with the same start, and 0.0135 worse than the usual start. Selection by uncertainty is not better than random.
- Even when all tokens go through the tower, with 3.4 times as many used weights, it gains only 0.0071 against the same start and nothing against the usual start.
- The quiet start was a mistake, in the report's own words. In probes with 0.8M tokens it helped, at 16M tokens it costs 0.010. The tower with the usual start was never measured.
- **Measured cause:** at width 128, 16M tokens and 64 sequences per step, the extra weights barely help even when every token uses them. Then a good selection cannot gain much either.
- **A guess, not checked:** the state of 128 numbers is the bottleneck. This fits the finding of idea 10 that width 256 brings more than a wider MLP.
- The 4 checks of the task: better than the small network at equal tokens: no. More weights clearly better (3 sizes): not measured, 3 sizes existed only in probes with 3M tokens, where size did not help. Control clearly worse: no. At most 1,017 ns per token: no (2,036 ns under load, the small network 1,011 in the same run).
- A probe on the states of the core (solved, not trained, little text): a linear layer on the token's own state -0.0003 nats per token, a random ReLU layer -0.0032, a window over 8 states -0.0025. States from the last meal (one meal per 4 tokens) brought practically 0. There was too little text for more.
- Side result: the 16-bit matrix multiplication on the matrix unit is 1.49 to 1.84 times as fast as Apple's Accelerate with 32 bit on 10 threads (multiplication alone, not training). On 1 thread it is slower in 4 of 5 sizes (0.61 to 0.95 times) and faster only at 512 x 1,024 (1.30 times). It uses instructions that Apple has not documented and was checked on this machine only.
- The owner stopped this idea on December 8, 2026. It ended after the first, tiny step of the task; the step with 3 sizes never happened.

## Open

- Run 4: the tower at width 256, with 1,024 neurons, 40 sequences per step and 12M tokens, against random and against a dense network. It was prepared and waiting in the queue, and was ended before it started. The report's next step: if the tower does not clearly beat random there, the idea is done even with a wide state.
- The tower with the usual start, and the tower on the finished core.
- A fixed clock with the same number of meals in a queued run. Only a probe with 4M tokens exists: without 1.6658, surprise 1.6679, fixed clock 1.6664.
- 3 sizes with 60M tokens, several seeds, the test file, times alone on the machine.
- The speed of the whole training with and without half precision.
- A probe with solved blocks picked by the state of the last meal: built and checked, never run with enough text.
