"""Schritt 2b, Brutreaktor (netz/reaktor.c): Kern eingefroren, dahinter ein Wald aus ausgerechneten Blöcken, von denen jeder für sich reift. Nur CPU.
Gemessen wird auf dev (Stücke vom Ende des Trainingstexts), mit --name am Ende auch auf den 64 Testgeschichten.

    python3 -m training.brutreaktor --tokens 60e6 --name reaktor "wald=zustand:zustand:39,39+paar:vor:39,39+paar:zustand:39,39+zustand:vor:39,39 kraft=0.5 kraft1=0.5 kraft0=0.5 streck=0.5 lern=1 k=1e4"

Jedes Argument ohne -- ist eine Variante auf demselben Text: Einstellungen mit Leerzeichen getrennt, siehe VORGABE. wald: Bäume mit + getrennt, je Merkmal zum Wählen : Merkmal zum Rechnen : Verzweigung.
"""
import argparse
import ctypes
import os
import time

VORGABE = dict(wald="zustand:zustand:211,211", cap=128, genug=1500, ks=500.0, daempfung=0.3, grat=0, streck=0.0, lern=0.0, krumm=1.5, prior=10.0, raum="weiss", senken=0.0, takt=0,    # takt: Gegenprobe, alle Blöcke werden gemeinsam zu festen Zeiten ausgerechnet, so oft im ganzen Lauf. Plätze im Puffer, Vorwissen über Streuung und Krümmung, Dämpfung, Raum der Wahl (Reaktor.raum, nur für Zustände), Schrittweiten sinken bis zum Ende um diesen Anteil
               k=3.5e4, kraft=1.0, erste=512.0, wachs=0.5,                                  # Blöcke: gedachte Tokens, Schrittweite, reif ab so vielen neuen Tokens und ab so viel mal mehr neuen wie bei der letzten Reife
               k1=1e5, kraft1=1.0, erste1=2048.0, wachs1=0.5,                               # dasselbe für die Obergruppen
               k0=4e5, kraft0=1.0, erste0=2048.0, wachs0=0.5)                               # und für die groben Gruppen (nur bei drei Zahlen im Baum)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("varianten", nargs="*", default=[""])
    ap.add_argument("--kern", default="kern")
    ap.add_argument("--tokens", type=float, default=60e6)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--ordnen", type=int, default=20, help="Schritte zu 262.144 Tokens, in denen nur die Gruppen gebildet werden (zählen nicht mit)")
    ap.add_argument("--ab", type=int, default=250_000_000, help="erste Stelle des Trainingstexts, den der Kern nie gelesen hat")
    ap.add_argument("--alle", type=float, default=0, help="alle so viele Tokens auf dev messen, 0: nur am Ende")
    ap.add_argument("--kerne", type=int, default=10)
    ap.add_argument("--name", default="", help="Modell am Ende speichern (models/NAME.pt, als Keimwald), nur mit einer einzigen Variante")
    a = ap.parse_args()
    assert not a.name or len(a.varianten) == 1 and a.name != a.kern
    from ablage import lade, oeffne, sichere
    w = oeffne(a.kern)
    import numpy as np
    import torch

    from attention.merkmale import merkmal, tafel
    from modell import Brutwald
    from netz.reaktor import Reaktor
    from training.nano_token import C, TokenTrainer
    from training.stufen import Strom, dev, geschichten, leere_plaetze, verlust

    torch.set_num_threads(a.kerne)
    m, rang = lade(a.kern, w)
    st = Strom(rang, a.ab, int(1.6 * (a.tokens * max(1, len(a.varianten) > 1) + a.ordnen * 512 * 512)))
    t = TokenTrainer(st.text, a.kerne, 0, w["schichten"], 512, leere_plaetze(rang), 0.02, gelernt=m.state_dict())
    m, N, schritte, M = t.modell, a.batch * 512, max(1, round(a.tokens / (a.batch * 512))), 512 * 512
    dev, taf = dev(rang), tafel(m.ein.data, torch.bincount(torch.from_numpy(st.text[:5_000_000].astype(np.int64)), minlength=len(m.ein)).float() + 0.01)
    n, y, g = (torch.empty(max(N, M), m.D) for _ in range(3))
    uhr, baeume = (ctypes.c_double * 6).in_dll(C, "sam_uhr"), {}

    def miss(z, wald=None):
        m.bloecke = wald
        e = verlust(m, rang, z)
        m.bloecke = None
        return e

    def lies(stueck):
        t.text = torch.from_numpy(stueck[0])
        return stueck[1]
    d0, ordnen = miss(dev), [st.hole(512) for _ in range(a.ordnen)]
    vorrat = [st.hole(a.batch) for _ in range(schritte)] if len(a.varianten) > 1 else None     # mehrere Varianten lesen denselben Text
    print(f"NETZ ALLEIN, {vars(a)}\nKern: {m.feste_gewichte() / 1e6:.2f} Mio. feste Gewichte, dev {d0[0]:.4f}", flush=True)
    for v in a.varianten:
        o = argparse.Namespace(**VORGABE | {q: type(VORGABE[q])(z) for q, z in (x.split("=") for x in v.split())})
        stufen = [{q: getattr(o, q + e) for q in ("k", "kraft", "erste", "wachs")} | (dict(erste=1e18) if o.takt else {}) for e in ("0", "1", "")]
        wald = Brutwald([(ruf, ein, Reaktor(*map(int, f.split(",")), stufen=stufen, cap=o.cap, genug=o.genug, ks=o.ks, daempfung=o.daempfung, grat=o.grat, streck=o.streck, lern=o.lern, krumm=o.krumm, prior=o.prior)) for ruf, ein, f in (b.split(":") for b in o.wald.split("+"))], taf)
        neu = [(ruf, r, (j, ruf, r.f, o.raum)) for j, (ruf, _, r) in enumerate(wald.baeume)]           # gleiche Bäume an gleicher Stelle werden nur einmal gebildet
        fehlt = [x for x in neu if x[2] not in baeume]
        for i, q in enumerate(ordnen if fehlt else ()):
            anf = lies(q)
            t.sammle(anf, n[:M], y.view(-1)[:M], g[:M])
            tok = torch.from_numpy(np.stack([q[0][s:s + 512] for s in anf]))
            for j, (ruf, r, _) in enumerate(fehlt):
                x = merkmal(ruf, tok, taf, n[:M])[j * 997:].contiguous()                       # verschiedene Anfänge, damit gleiche Merkmale verschiedene Bäume geben
                if i == 0:
                    r.raum(o.raum if ruf in ("zustand", "vor", "vor2") else "gleich", x, g[:M])
                r.ordne(x, i)
        for _, r, _ in fehlt:
            r.gruppiere()
        baeume |= {s: [q.clone() for q in r.baum()] for _, r, s in fehlt}
        for _, r, s in neu:
            for q, z in zip(r.baum(), baeume[s]):
                q.copy_(z)
            r.bereit()
        print(f"== {v or 'Vorgabe'} | dazu {wald.gewichte()[0] / 1e6:.1f} Mio. feste Gewichte, je Token benutzt {(wald.gewichte()[1] + m.gewichte_je_token()) / 1e6:.3f} Mio. (mit Kern)", flush=True)
        ctypes.memset(uhr, 0, ctypes.sizeof(uhr))
        t0, messen, l, seit, naechste = time.time(), 0.0, 0.0, 0, a.alle or 1e18
        for i in range(1, schritte + 1):
            for _, _, r in wald.baeume if o.senken else ():                                    # Schrittweiten sinken gleichmäßig bis auf 1 - senken
                for s, q in zip(r.rea.s, (o.kraft0, o.kraft1, o.kraft)):
                    s.kraft = q * (1 - o.senken * (i - 1) / max(1, schritte - 1))
            l += t.brueten(lies(vorrat[i - 1] if vorrat else st.hole(a.batch)), n, y, g, wald)
            seit += 1
            if o.takt and i * o.takt // schritte > (i - 1) * o.takt // schritte and i < schritte:
                wald.schluss()
            if i * N >= naechste:
                q = time.time()
                print(f"  {i * N / 1e6:6.1f} Mio. Tokens, Trainings-Loss {l / seit:.4f} | dev {miss(dev, wald)[0]:.4f}", flush=True)
                messen, l, seit, naechste = messen + time.time() - q, 0.0, 0, naechste + a.alle
        q = time.time()
        wald.schluss()
        q, dauer = time.time() - q, time.time() - t0 - messen
        e, je, r = miss(dev, wald), 1e9 / (schritte * N), [b[2] for b in wald.baeume]
        print(f"dev {e[0]:.4f} (Kern {d0[0]:.4f}) | {schritte * N / 1e6:.1f} Mio. Tokens, Trainings-Loss zuletzt {l / max(1, seit):.4f}, {dauer * je:.0f} ns je Token mit allem außer der Messung | gereift je Block "
              + " ".join(f"{x.rea.reife[2] / x.E:.1f}" for x in r) + ", je Obergruppe " + " ".join(f"{x.rea.reife[1] / x.n[1]:.1f}" for x in r) + f", gescheitert {sum(x.rea.kaputt for x in r)}" + ("" if not o.lern + o.streck else ", k gelernt auf " + " ".join(f"{np.exp(x.rea.s[1].mk):.2f}/{np.exp(x.rea.s[2].mk):.2f}" for x in r) + ", Verlängerung zuletzt " + " ".join(f"{x.rea.s[1].mv:+.2f}/{x.rea.s[2].mv:+.2f}" for x in r)))
        print("  Zeit, ns je Token (Wand): " + ", ".join(f"{z} {u * je:.0f}" for z, u in zip(("Kern und Merkmale", "Wahl und Blöcke anwenden", "Ausgabe", "Einlagern und Reifen"), (uhr[0], uhr[1], uhr[3], uhr[4]))) + f", Schluss {q * je:.0f}, Rest {(dauer - sum(uhr) - q) * je:.0f} | Last {os.getloadavg()[0]:.1f}", flush=True)
        del r, neu, fehlt
        assert st.stand() <= st.st.n, "der Text reichte nicht, Stücke kamen doppelt"
        if a.name:
            x = miss(geschichten(), wald)
            print(f"TESTGESCHICHTEN: Loss {x[0]:.4f} auf {x[1]:,} Zielen", flush=True)
            wald = wald.als_wald()
            z = miss(geschichten(), wald)[0]
            m.bloecke, tokens = wald, schritte * N
            print(f"als Keimwald: Testgeschichten {z:.4f}, {m.feste_gewichte() / 1e6:.1f} Mio. feste Gewichte, je Token benutzt {m.gewichte_je_token() / 1e6:.3f} Mio.", flush=True)
            sichere(a.name, m, rang, w | dict(name=a.name, kern=a.kern, art="Brutreaktor", wald=v, tokens=w["tokens"] + tokens, tokens_kern=w["tokens"], sekunden=w["sekunden"] + dauer, sekunden_kern=w["sekunden"],
                                              loss_64=z, loss_64_vor_dem_umwandeln=x[0], ziele_64=x[1], loss_dev=e[0], gewichte_fest=m.feste_gewichte(), gewichte_je_token=round(m.gewichte_je_token()), ab=a.ab, stuecke=st.stand()))
            m.bloecke = None
            print(f"gespeichert als {a.name}", flush=True)
        del wald
