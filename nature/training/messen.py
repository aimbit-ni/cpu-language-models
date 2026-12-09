"""Misst ein gespeichertes Modell (Kern, Keimwald oder Brutreaktor) auf den 64 Testgeschichten.

    python3 -m training.messen wald
"""
import argparse

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    a = ap.parse_args()
    from ablage import lade, oeffne
    w = oeffne(a.name)
    from training.stufen import geschichten, verlust
    m, rang = lade(a.name, w)
    loss, ziele = verlust(m, rang, geschichten())
    print(f"{a.name}: Loss {loss:.4f} auf {ziele:,} Zielen der 64 Testgeschichten, {m.feste_gewichte() / 1e6:.1f} Mio. feste Gewichte, je Token benutzt {m.gewichte_je_token() / 1e6:.3f} Mio.")
