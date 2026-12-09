# Notes on the market

For those who want to know more than the [README](README.md) says: [how it works in detail](#how-it-works-in-detail) and
[what was tried](#what-was-tried), with the failures.

## How it works in detail

The code speaks the language of the market, not that of machine learning. This page explains both. A token is called an ID in the code.

### Glossary

| In the code | Usual name |
| --- | --- |
| Place | Position in the text |
| Thought (`h`), 128 qualities | Hidden state with 128 numbers |
| Face (`attend.rs`) | Input embedding of a token |
| Round | Layer: attention, then traders, then an office |
| Trader (`traders.rs`) | A learned row of 128 numbers in a large hash table, with an account |
| Signal (`signals.rs`) | The key under which a trader is looked up |
| Office (`office.rs`) | Gated feed-forward layer |
| Profile (`prices.rs`) | Output embedding |
| Price | Probability from a softmax |
| Trust | Learned scale |
| Topic (`topic.rs`) | Sums over the text that fade exponentially |
| Notebook (`notebook.rs`) | Small gated recurrent layer with 64 numbers, 2 rounds |
| Hands (`hands.rs`) | State of 8 learned counters modulo 1, with a search for the last time they stood like this |
| Offers (`points.rs`) | Copy mechanism: where the attention points gets extra score |
| Aims ahead (`ahead.rs`) | Auxiliary losses |
| Trading pause, school (`rules.rs`) | Dropout of all traders at some places, and its schedule |
| Even steps (`even_steps.rs`) | The optimizer [Muon](https://kellerjordan.github.io/posts/muon/) |
| Counted meaning (`meaning.rs`) | Word vectors from counts of neighbours |

### The way of a text

`desk.rs` holds the whole way. Nothing is learned while a text is being read, only after it. So nobody earns with a text that they are just learning from.

**1. The thought begins** with the face of the token. 3 parts add what they know about the whole text so far:

- The **topic**: every token has a row of 64 numbers. They are added up at 3 speeds, so that a token counts half after 24, 100 or 700 others.
- The **notebook**: 64 accounts. Every token decides how much of each account is kept and what is written into it. A second round does the same and reads what
  the first one has written.
- The **hands**: every token turns 8 hands by a learned part of a circle. A token that opens something can turn them away, and the one that closes it turns
  them back. The place then asks: when did the hands stand like this the last time, and what came next?

**2. Attention.** Every place asks all places before it, at least 512 and at most 1,024, with 4 heads of 32 numbers. 2 of the 4 heads know how far away a place is (rotary
positions). A head can also find nobody. Two details decided whether it learned at all:

- The key of a place is made from its own thought *and* from that of the place before it. So the question "what came after a place like this?" needs 1
  round instead of 2.
- Questions and keys start with the same random matrix. So like finds like from the first step on.

**3. Traders.** For every head the place that counts most gives 4 signals, if it has at least 5% of the attention: the token that stood there, the one that came after it, and the class of both (groups of 16
similar tokens). Every signal has at most 1 trader. If it is there, its row is added to the thought, scaled by the trust in traders of this kind and
experience.

- **Pairs:** of the class signals at a place, the 5 best earners combine theirs to up to 8 new signals, each with a trader of its own. 30% of the profit
  of a pair counts for the reputation of its 2 sellers, so whoever sells good signals is chosen more often. It is not taken from the account of the pair.
- **Watchers:** after the first round the market already has an expectation. The 2 and the 3 most probable branches of the output are signals too.
- No signal is made from a fixed sequence of the last tokens. What stood earlier is known only through the attention and the 3 parts of step 1. A test checks
  this (`only_the_attention_knows_what_stood_before`).

**4. The office** multiplies two views of the thought with each other (128 to 2 x 256 to 128 numbers). Then the next round begins. A new round starts with a last
matrix of zeros, so it says nothing at first and what was learned before stays (`growth.rs`). With `GROW=0.03` a round is added when the loss has fallen by less than
0.03 over the last 2 million tokens.

**5. The prices.** All tokens stand in a tree with 64, 32 and 32 branches. Similar tokens stand close to each other, by the counted meanings. Every branch has
a profile, and a price is the softmax over the products of thought and profiles. The probability of a token is the product of 3 prices. That needs 128 products instead of 50,257.
Before the prices the face is subtracted from the thought.

### Money

After a text the gradient `g` of the loss at the thought is known for every place. The row of a trader is `r`, its trust `t`. Its profit at this place is

```
x      = -t * (r . g)        what a little more of this trader would have brought
profit = x + x * x / 2       what would be missed without it
```

The first line alone would be about 0 for a trader that has learned exactly the right opinion, because then a little more or less changes nothing. The second
part is an estimate of what it has already brought into the price.

| Event | Account |
| --- | --- |
| A trader opens | +0.2 |
| It speaks | + profit - 0.0001 rent |
| A newcomer looks for room in its group of 4 places | -0.0002 |
| It is the poorest of the 4 and below 0 | bankrupt: its row is deleted and the newcomer gets the place |

A newcomer must have been asked for 4 times before it may open. There is room for 2^21 = 2.1 million traders (`ROOM=21`). The money only decides who stays, and the mean profit
whose signals are combined. The rows themselves learn from the gradient, with a step that gets smaller the more a row has moved (AdaGrad with 1 number per row).

### What keeps it from learning by heart

Traders learn fast and take the easy cases. Then nothing is left to learn for the shared part, and that is the part that generalizes. So:

- **Trading pause:** while learning, all traders except the one who is always there sleep at 30% of the places.
- **School:** in the first 20% of the run the traders come in slowly. At the start they sleep everywhere.
- **Aims ahead:** the thought also has to tell what the next 4, 32 and 256 tokens are about, as the sum of their counted meanings. Everyone who has spoken is
  paid for that too.
- Documents that mostly repeat earlier ones are left out of the training text (`text.rs`).

### Where the numbers are

| Part | Numbers |
| --- | ---: |
| Rows of the traders, 2.1M x 128 | 268.4M |
| Accounts and names of the traders | 16.8M |
| What every token says when the hands find it | 16.8M |
| Profiles of the output | 8.7M |
| Faces | 8.4M |
| Rows of topic and notebook | 8.4M |
| All dense matrices together (4 rounds) | 0.8M |

The rest, about 0.7M, are the turns of the hands and kinds of trust.

### Speed

- 8 threads read different texts and share all numbers without locks. A change can get lost, which does no harm here.
- Large products use 16-bit numbers on the matrix unit of the CPU (`half.rs`). Sums that do not fit into 16 bits are found, added again with 32 bits and counted
  (`too_large_for_16_bits` in the log). These instructions are not documented by Apple. Others have described them, for example
  [corsix/amx](https://github.com/corsix/amx).
- While answering, most dense matrices have 8 bits (`eight.rs`).

### Related ideas

This is not the first economy of this kind, and no claim is made that any single part is new. Some relatives:

- John Holland's classifier systems with the *bucket brigade*, where rules pay each other (1980s)
- Eric Baum's *Hayek machine*: "Toward a Model of Intelligence as an Economy of Agents" (1999)
- Amos Storkey, "Machine Learning Markets" (2011), and Adrian Barbu and Nathan Lay, "An Introduction to Artificial Prediction Markets for Classification" (2012)
- Large memories of which a token uses only a few rows, for example "Large Memory Layers with Product Keys" (2019)

## What was tried

The market was built in 28 steps on 7 December 2026. This is the short version, with the failures.

**How to read the numbers.** Unless it says otherwise, the loss is measured on 128 windows of 1,024 tokens from the validation part of OpenWebText, in nats per token. Every number
is **1 run**. The same 128 windows were used to choose what to keep, so the numbers are a little too good. Two runs with the same settings differ by about 0.01. Smaller differences mean nothing. For
comparison: the released GPT-2 (124M) has 3.621 on the first 32 of these windows.

**Only the last version is in this folder.** Sections 1 to 6 are about earlier versions of the program. They also had traders for the last 1 to 4
tokens, which work like a table of frequent word sequences. Section 7 explains why they are gone.

### 1. A market without a network

Traders with shares in single tokens, no layers, no gradient through several rounds.

- It learns: 5.441 after 30 s, 5.082 after 104 s. An ordinary small network of ours had 4.906 after 114 s.
- The trade of signals, which was the point of it, brought only 0.039.

### 2. Shares in qualities

A trader no longer holds shares in tokens, but in 128 qualities that similar tokens share. Offices, a topic and traders who watch the price came with it.

- **4.700 after 101 s.** This was the largest step of all, and the market was now better than our small network in the same time.

### 3. Does it grow?

| Room for traders, 15M tokens | 16k | 66k | 262k | 1.0M | 2.1M |
| --- | ---: | ---: | ---: | ---: | ---: |
| Loss | 5.055 | 5.013 | 4.981 | 4.932 | 4.925 |

| Training text, 2.1M traders | 1M | 4M | 15M | 60M | 240M |
| --- | ---: | ---: | ---: | ---: | ---: |
| Loss | 5.606 | 5.229 | 4.925 | 4.672 | **4.469** |

- More text helps, but less and less: doubling it brings 0.22 at first and about 0.10 at the end.
- 128 times as many traders bring 0.13.
- **Most traders are not needed.** After a run with 60M tokens the poorest can be sent away: 2.1M traders 4.672, 524k 4.675, 210k 4.696, 105k 4.739. So money is a
  good measure of who matters.
- 4.469 is the best loss the market ever reached on web text (465 s).

### 4. Rules of the economy

All with 262k places and 15M tokens. Without any new rule: 4.981 and 4.972 in 2 runs.

| Rule | Loss |
| --- | ---: |
| The poorest 30% leave every 3M tokens | 4.965 |
| A newcomer may only ask where the market was badly wrong | 4.965 |
| A wealth tax of 10% / 50% per 1M tokens | 4.969 / 4.986 |
| A start budget of 0.05 / 0.8 instead of 0.2 | 4.970 / 4.972 |
| Sellers have to pay for the new traders they found | 4.975 |
| A newcomer may open after 1 request / after 9 | 4.988 / 4.972 |
| The market starts with little room that grows by 25% per 1M tokens | 4.998 |

**None of it matters.** Rich traders who hire helpers for certain topics did not help either (4.924, with 2.1M places and 4.925 without them).

### 5. Only plus and minus

Can the market do without multiplications? 15M tokens, 4.925 with them.

| | Loss |
| --- | ---: |
| In the offices numbers go round like a clock (modulo) instead of being multiplied | 4.936 |
| Office weights are only +1, 0 and -1 | 4.965 |
| Everything is only +1, 0 and -1 | 5.162 |

It costs little in the offices and a lot everywhere. It also saved no time, because no fast routine for it was written. The switches still exist
(`WRAP=1`, `PLUS=1` to `PLUS=7`).

### 6. Learning by heart

The same 15M tokens, read 4 times:

| After reading | 1 time | 2 times | 3 times | 4 times |
| --- | ---: | ---: | ---: | ---: |
| Loss on the text that is being read | 4.852 | 4.369 | 3.980 | 3.700 |
| Loss on unseen text | 4.942 | 4.909 | 5.052 | 5.204 |

**The market memorizes.** The traders take what is easy to look up, and the shared part has nothing left to learn. To see it better, 3 artificial tests
were added: finding something again (recall), applying a rule to new cases (rule) and matching brackets (nesting). The numbers are the loss above the best possible
one, so 0 is perfect.

| | Recall | Rule | Nesting |
| --- | ---: | ---: | ---: |
| Market of section 2 | 0.620 | 0.465 | 0.803 |
| + notebook, aims ahead and trading pause | 0.618 | 0.018 | 0.388 |
| + questions to the earlier text | 0.010 | 0.029 | 0.681 |
| + hands that go round | **0.018** | **0.019** | **0.057** |

The pause is what solved the rule. The hands are what solved the nesting, but only after they started almost still. On web text all of this together brought only
0.04 (4.882 instead of 4.925 at 15M tokens).

### 7. Attention instead of the last words

- **First attempt:** attention between the thoughts of all places brought 0.009. Tested alone, it could not even find the same symbol again (0% right).
- **The cause was the start.** From random matrices it has to discover several things at once. Since questions and keys start with the same matrix, and a key also
  knows the place before it, it solves the test after 7 seconds (100% right). 4 things were changed together, so which of them decided is not known.
- **The traders have to come later.** If they are there from the start, the attention has too little to learn. With the school: 4.821 at 15M tokens, 4.882
  without attention. The optimizer of the matrices was changed too, and its part of the gain was not measured.
- **Everything that looks at the last 1 to 4 tokens was removed.** They are a table of word sequences, not understanding. The price was high: 5.061 instead of 4.821
  at 15M tokens. This is the version in this folder. The traders are now worth only 0.04 to 0.05 on web text.
- **Start small and grow:** 5.013 after 30M tokens and 193 s. With 4 rounds from the start it was 5.061 after 15M tokens and 187 s. ([Log](results/openwebtext-30M.log))

### 8. Runs that broke

2 long runs on web text ended in numbers that were no numbers any more, after about 28M and 40M tokens. The likely cause: sums in products with 16-bit
numbers end at 65,504, and a text that repeats itself can get above that. Such sums are now found and added again with 32 bits. In the next run this happened
twice, and it went on. That run was planned for 120M tokens and stopped itself at 30M tokens, because with 5.247 it missed the bound that had been set before.

### 9. TinyStories

The same version on simple stories, with settings that were not changed for them, 4 rounds at most:

| | Loss | `alone` | Seconds |
| --- | ---: | ---: | ---: |
| 15M tokens | 2.050 | 2.135 | 64 |
| The same 15M tokens 3 times | 1.846 | 1.928 | 298 |
| 45M different tokens | 1.855 | 1.939 | 294 |
| **80M different tokens** ([log](results/tinystories-80M.log)) | **1.776** | 1.865 | 545 |

With 8-bit weights, as used for answering, the last one has 1.777. From the start of the program to the saved model it took 549 s. `alone` is the loss while all traders sleep.

More tests of this model, beside the released TinyStories-1M. The programs for them belong to a larger project and are **not** in this repository, so you cannot repeat them here:

| | TinyStories-1M | Market |
| --- | ---: | ---: |
| A word is replaced earlier in the story: how much the loss rises where it comes again, 8 to 32 tokens later | 4.34 | **5.10** |
| 33 to 128 tokens later | 2.44 | **3.51** |
| More than 128 tokens later | 0.62 | **1.98** |
| Reaction to a replaced passage, 118 pairs | **0.830** | 0.411 |
| Reaction to a replaced passage, all 534 pairs | 0.094 | **0.147** |
| Repeated runs of 4 tokens, always the most probable token | **6.9%** | 11.8% |

Higher is better in all rows but the last.

### What we take from it

1. A market can select. Money finds the traders that matter, and 9 of 10 can leave.
2. The rules of the economy hardly matter. Taxes, budgets and waves of newcomers all ended at the same loss.
3. Looking things up is not generalizing. What the shared part learns decides, and the traders can even keep it from learning.
4. How attention starts can decide whether it learns at all.
