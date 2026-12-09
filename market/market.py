#!/usr/bin/env python3
"""Answers of a trained market, through the library of `cargo build --release`.

    python3 market.py MODEL "Once upon a time there was a little fox"      goes on with the text
    python3 market.py MODEL --heldout                                      loss on the 64 test stories

MODEL is the file of SAVE=, beside it lies MODEL.shape. It runs on 1 thread.
"""

import argparse
import ctypes as C
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
LIBRARY = HERE / "target/release/libmarket_lib.dylib"
BETWEEN = 50256  # the ID of GPT-2 between 2 documents
ALL = 0xFFFFFFFF


class Market:
    """Here an ID is the one of GPT-2. A document starts with `BETWEEN`."""

    def __init__(self, path, library=LIBRARY):
        P, N, dll = C.c_void_p, C.c_size_t, C.CDLL(str(library))
        for name, args, result in (("open", [C.c_char_p], P), ("weights", [P], C.c_uint64), ("probabilities", [P, P, N, C.c_uint32, P], None),
                                   ("distribution", [P, P, N, P], None), ("answer", [P, P, N, P, N, P, C.POINTER(C.c_double)], N)):
            call = getattr(dll, "mk_" + name)
            call.argtypes, call.restype = args, result
            setattr(self, "_" + name, call)
        if not Path(path).exists():
            raise FileNotFoundError(path)
        self.handle = self._open(os.fsencode(path))
        self.weights = self._weights(self.handle)

    @staticmethod
    def ids(values):
        x = np.ascontiguousarray(values, dtype=np.uint32)
        assert x.ndim == 1 and len(x) and x.max() <= BETWEEN
        return x

    def losses(self, ids):
        """The loss of every ID but the first."""
        x = self.ids(ids)
        out = np.empty(len(x) - 1)
        self._probabilities(self.handle, x.ctypes.data, len(x), ALL, out.ctypes.data)
        return -np.log(np.maximum(out, 1e-300))

    def distribution(self, ids):
        """The probabilities of all 50,257 IDs after the last one."""
        x, out = self.ids(ids), np.empty(BETWEEN + 1)
        self._distribution(self.handle, x.ctypes.data, len(x), out.ctypes.data)
        return out

    def answer(self, ids, most, seed=None):
        """Up to `most` new IDs, drawn by chance, or the most probable ones without a seed. Ends at the end of a document."""
        x, out, first = self.ids(ids), np.empty(most, dtype=np.uint32), C.c_double()
        chance = None if seed is None else np.random.default_rng(seed).random(most)
        n = self._answer(self.handle, x.ctypes.data, len(x), None if chance is None else chance.ctypes.data, most, out.ctypes.data, C.byref(first))
        return out[:n].tolist()


def heldout(market, panel):
    ids, offsets = np.fromfile(panel / "heldout.u32", dtype="<u4").astype(np.int64), np.fromfile(panel / "heldout.offsets", dtype="<u8").astype(int)
    stories = [ids[a:b] for a, b in zip(offsets[:-1], offsets[1:])]
    losses = np.concatenate([market.losses(np.where(s < 2, BETWEEN, s - 2)) for s in stories])
    print(f"loss {losses.mean():.4f} on {len(losses):,} IDs of {len(stories)} stories")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model")
    parser.add_argument("text", nargs="?", help="the beginning of a story")
    parser.add_argument("--most", type=int, default=200, help="at most so many new IDs")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--greedy", action="store_true", help="always the most probable ID")
    parser.add_argument("--heldout", action="store_true", help="the loss on the test stories")
    parser.add_argument("--panel", type=Path, default=HERE.parent / "data/panel")
    args = parser.parse_args()
    if not args.heldout and not args.text:
        parser.error("give the beginning of a story, or --heldout")
    market = Market(args.model)
    if args.heldout:
        return heldout(market, args.panel)
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_pretrained("gpt2")
    prompt = [BETWEEN] + tokenizer.encode("\n" + args.text).ids
    start = time.perf_counter()
    new = market.answer(prompt, args.most, None if args.greedy else args.seed)
    seconds = time.perf_counter() - start
    print(args.text + tokenizer.decode([y for y in new if y != BETWEEN]))
    print(f"[{len(new)} new IDs in {seconds:.2f} s on 1 thread]", file=sys.stderr)


if __name__ == "__main__":
    main()
