# Logs from ClimbMix

These runs come from the earlier project, on ClimbMix (the web text of [nanochat](https://github.com/karpathy/nanochat)) with nanochat's tokenizer. They
back the web text numbers in the [nature README](../../README.md#more-weights-on-web-text). The logs are in German, like the code: `dev` is the dev file,
`PRÜFTEXT` the test file, both in bits per byte. `feste Gewichte` are the stored weights, `je Token benutzt` the weights used per token, and
`mit allem ... ns je Token` the time per token for everything.

| Log | What it shows |
| --- | --- |
| [small-core-sizes.log](small-core-sizes.log) | Small core: forests of 9.9, 94.5 and 619 million weights, and the control with a random block |
| [small-core-300M.log](small-core-300M.log) | Small core: 642 million weights from 300 million tokens at 896 ns per token, test file 1.2931 |
| [wide-core-sizes.log](wide-core-sizes.log) | Wide core: 95.5, 266 and 621 million weights. The 95.5 million run is the 4th in the file, with the same plan as the larger ones |
| [large-core.log](large-core.log) | Large core: the core itself (1 billion tokens in 7,155 s), then a forest of 698 million weights. Test file 1.178, the core alone 1.196 |
| [granule-cells.log](granule-cells.log) | Idea 1: a memory of 537 million weights learned in gradient steps behind the small core, dev 1.3744 |

The code of the wide and the large core and of the granule cells is not in this repository, and the data is not part of `shared/prepare.py`. So these
runs cannot be repeated from here. What can be repeated is on [TinyStories](../../README.md#run-it).
