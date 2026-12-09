"""Schreibt eine Geschichte weiter, mit einem gespeicherten Modell (Kern, Keimwald oder Brutreaktor). 1 Thread.

    python3 -m training.schreiben wald "Once upon a time there was a little fox who"
"""
import argparse
import os
import sys
import time

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("text")
    ap.add_argument("--tokens", type=int, default=200, help="höchstens so viele neue Tokens")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--gierig", action="store_true", help="immer das wahrscheinlichste Token")
    a = ap.parse_args()
    from ablage import lade, oeffne
    w = oeffne(a.name)
    import numpy as np
    import torch
    from tokenizers import Tokenizer

    from training.stufen import ENDE
    torch.set_num_threads(1)
    m, rang = lade(a.name, w)
    tok, r, zufall = Tokenizer.from_pretrained("gpt2"), torch.from_numpy(rang), np.random.default_rng(a.seed)
    x, neu, start = r[[ENDE] + tok.encode("\n" + a.text).ids], [], time.perf_counter()   # wie im Trainingstext: jede Geschichte beginnt mit ENDE und einem Zeilenumbruch
    with torch.no_grad():
        for _ in range(a.tokens):
            p = m.verteilung(x[None])[0, r].double()
            y = int(p.argmax()) if a.gierig else int(min(np.searchsorted(c := p.cumsum(0).numpy(), zufall.random() * c[-1]), len(c) - 1))
            if y == ENDE:
                break
            neu.append(y)
            x = torch.cat([x, r[[y]]])
    print(a.text + tok.decode(neu))
    print(f"[{len(neu)} neue Tokens in {time.perf_counter() - start:.2f} s auf 1 Thread]", file=sys.stderr)
