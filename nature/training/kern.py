"""Schritt 1: der kleine Kern lernt Sprache auf TinyStories, von Zufallszahlen an. Nur CPU.

    python3 -m training.kern --tokens 200e6 --name kern

Die Einstellungen sind die des Kerns aus den ursprünglichen Versuchen auf ClimbMix, unverändert. Gemessen wird am Ende auf den 64 Testgeschichten.
"""
import argparse
import os
import time

ap = argparse.ArgumentParser()
ap.add_argument("--breite", type=int, default=128)
ap.add_argument("--mlp", type=int, default=128)
ap.add_argument("--ausgabe", default="512,512,98", help="häufige Tokens, Gruppen, Plätze je Gruppe")

if __name__ == "__main__":
    b, rest = ap.parse_known_args()
    os.environ |= {"BREITE": str(b.breite), "MLP_BREITE": str(b.mlp), "AUSGABE": b.ausgabe}
    import torch

    from ablage import sichere
    from training.lernen import optionen, schleife
    from training.nano_token import TokenTrainer
    from training.stufen import ENDE, Stuecke, geschichten, leere_plaetze, raenge, text, verlust

    p = optionen(argparse.ArgumentParser())
    p.add_argument("--tokens", type=float, default=200e6, help="so viele Tokens lesen")
    p.add_argument("--meldungen", type=int, default=10)
    p.set_defaults(ctx=512, batch=128, kerne=10, schichten=2, lr_muon=0.015, name="kern", ausrichten=True)
    a = p.parse_args(rest)
    torch.set_num_threads(a.kerne)
    t0 = time.time()
    rang = raenge()
    tx = text(rang, a.ids)
    t = TokenTrainer(tx, a.kerne, a.seed, a.schichten, a.ctx, leere_plaetze(rang), a.streuung)
    st = Stuecke(len(tx), a.ctx, a.seed, tx, int(rang[ENDE]) if a.ausrichten else None)
    print(f"KERN, bereit nach {time.time() - t0:.0f} s, {vars(b) | vars(a)}", flush=True)
    n, sek = schleife(t, st, a)
    m = t.als_modell().eval()
    loss, ziele = verlust(m, rang, geschichten())
    w = dict(vars(a), **vars(b), tokens=n, sekunden=sek, sekunden_gesamt=time.time() - t0, gewichte_fest=m.feste_gewichte(), gewichte_je_token=m.gewichte_je_token(),
             gewichte_alle=sum(q.numel() for q in m.parameters()), loss_64=loss, ziele_64=ziele)
    sichere(a.name, m, rang, w)
    print(f"{a.name}: {n / 1e6:.1f} Mio. Tokens in {sek:.0f} s ({sek / n * 1e9:.0f} ns je Token), {w['gewichte_fest'] / 1e6:.2f} Mio. feste Gewichte, {w['gewichte_alle'] / 1e6:.1f} Mio. mit den Tabellen"
          f" | Loss auf den 64 Testgeschichten {loss:.4f} ({ziele:,} Ziele)", flush=True)
