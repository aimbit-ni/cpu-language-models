"""Die Lernschleife des Kerns und ihre Einstellungen."""
import math
import time

import torch


def lernrate(anteil):
    return min(anteil / 0.03 + 0.02, 0.5 * (1 + math.cos(math.pi * min(anteil, 1))) * 0.98 + 0.02)


def schleife(t, st, a, plan=lernrate, merke=None, ab=(0, 0.0)):
    """Trainiert a.sek Sekunden oder, wenn gesetzt, a.tokens Tokens. plan: Anteil davon -> Anteil der Lernraten. Gibt gelesene Tokens und Sekunden zurück.
    merke(n, sek): wird alle a.sichern Sekunden (Standard 600) aufgerufen und sichert den Stand. ab: von dort geht es weiter (Tokens, Sekunden)."""
    tokens, fol = getattr(a, "tokens", 0), dict(lr_fol=a.lr_fol) if hasattr(a, "lr_fol") else {}
    n, start, meldungen, lauf = ab[0], time.time() - ab[1], getattr(a, "meldungen", 6), 0.0
    marke, gesichert = int(n / tokens * meldungen) + 1 if tokens else 1, time.time()
    while (f := n / tokens if tokens else (time.time() - start) / a.sek) < 1:
        k, s = plan(f), st.hole(a.batch)
        if isinstance(s, tuple):                         # Datenstrom: der Text wechselt von Datei zu Datei
            t.text, s = torch.from_numpy(s[0]), s[1]
        l = t.schritt(s, a.lr * k, a.lr_ein * k, a.lr_aus * k, lr_muon=a.lr_muon * k, **{q: w * k for q, w in fol.items()}, **(dict(lr_blk=a.lr_blk * k, rate_z=max(0.02 * k, 1 / (t.nr + 1))) if t.blk else {}))
        if not math.isfinite(l):
            raise SystemExit(f"Loss ist {l} nach {n / 1e6:.1f} Mio. Tokens")
        lauf = l if not lauf else 0.99 * lauf + 0.01 * l
        n += a.batch * a.ctx
        if f > marke / meldungen:
            print(f"    {f:4.0%}  {n / 1e6:6.1f} Mio. Tokens  Trainings-Loss {lauf:.3f}  {time.time() - start:5.0f} s", flush=True)
            marke += 1
        if merke and time.time() - gesichert > getattr(a, "sichern", 600):
            merke(n, time.time() - start)
            gesichert = time.time()
    return n, time.time() - start


def optionen(ap):
    ap.add_argument("--sek", type=float, default=60)
    ap.add_argument("--schichten", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=6e-3)
    ap.add_argument("--lr-ein", type=float, default=3e-2)
    ap.add_argument("--lr-aus", type=float, default=3e-3)
    ap.add_argument("--lr-muon", type=float, default=0.0, help="> 0: Matrizen der Schichten lernen mit Muon")
    ap.add_argument("--streuung", type=float, default=0.02)
    ap.add_argument("--kerne", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ausrichten", action="store_true", help="Stücke beginnen am Anfang einer Geschichte")
    ap.add_argument("--ids", type=int, default=250_000_000, help="so viele Tokens vom Anfang des Trainingstexts stehen zur Auswahl. Was danach kommt, lesen erst Keimwald und Brutreaktor")
    ap.add_argument("--name", default="versuch")
    return ap
