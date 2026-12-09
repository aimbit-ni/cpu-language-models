"""Schritt 2a, Keimwald (netz/keim.c, modell.Wald): mehrere Bäume aus Blöcken am eingefrorenen Kern. Jeder Baum wählt nach einer anderen Größe, jede Änderung wird auf frischem Text geprüft. Nur CPU.

    python3 -m training.keimwald --tokens 60e6 --name wald "n0:13,13+v0>1:13,13+v1:13,13+n0>1:13,13;ziel=6084;teilen=4,6,8,9;plan=2,2,3,4,5,6,8,10,14,18,20,22,26,28,30,30"

Eine Variante sind Bäume mit +, je Größe:grobe Gruppen,Blöcke je Gruppe. Größe n: Endzustand, v: Vektor des gelesenen Tokens, dahinter wie viele Stellen davor,
>1: die Matrix rechnet mit dem Endzustand eine Stelle davor (v0>1). Nach ; folgen Einstellungen (VOREIN).
Wachsen: ziel=Blöcke am Ende, teilen=Runden, wahl=gewinn|zufall|gross. plan=1,1,2,4: Verhältnis der Längen der Runden. top=2: je Baum rechnen die zwei nächsten Blöcke.
mit=0.3: Der Kern lernt mit, seine Lernraten fangen bei 0,3 mal den üblichen an und fallen auf 0. batch=128: dafür kleinere Stapel. netz;mit=0.3: nur der Kern lernt weiter, ohne Bäume. alt:78,78: die früheren ausgerechneten Blöcke ohne Bäume (netz/geloest.c) zum Vergleich im selben Lauf. Alle Varianten lesen denselben Text.
wuerfel=1: Gegenprobe, jedes Token kommt in irgendeinen Block statt in den nächsten.
"""
import argparse
import ctypes
import math
import resource
import time

VOREIN = dict(k="1e5", kn="2000", d="0.3", kraft="0", hoch="0.25", lern="1", streck="0.5", krumm="1.5", prior="10", zweige="2", wahl="gewinn", erbe="5000", teilen="", ziel="0", teil="1", runden="0", plan="", top="1", tau="1", mit="0", batch="0", wuerfel="0")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("varianten", nargs="+")
    ap.add_argument("--kern", default="kern")
    ap.add_argument("--tokens", type=float, default=60e6)
    ap.add_argument("--ab", type=int, default=250_000_000, help="erste Stelle des Trainingstexts. Der Kern darf den Text nicht kennen, sonst ist die Prüfung der Blöcke zu freundlich")
    ap.add_argument("--runden", type=int, default=12)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--ordnen", type=int, default=20)
    ap.add_argument("--korb", type=int, default=4, help="so viele Stapel, bis die Summen gebildet werden")
    ap.add_argument("--messen", type=int, default=3, help="so oft auf dev messen (Stücke vom Ende des Trainingstexts)")
    ap.add_argument("--kerne", type=int, default=10)
    ap.add_argument("--name", default="", help="Modell am Ende speichern (models/NAME.pt), nur mit einer einzigen Variante")
    a = ap.parse_args()
    assert not a.name or len(a.varianten) == 1 and a.varianten[0].startswith(("n", "v")) and not a.varianten[0].startswith("netz") and a.name != a.kern
    from ablage import lade, oeffne, sichere
    w = oeffne(a.kern)
    import numpy as np
    import torch

    import ckern
    from modell import Wald
    from netz.geloest import Geloest
    from training.nano_token import C, TokenTrainer
    from training.stufen import Strom, dev, geschichten, leere_plaetze, verlust

    torch.set_num_threads(a.kerne)
    m, rang = lade(a.kern, w)
    D, uhren, gross = ckern.D, (ctypes.c_double * 4).in_dll(C, "sam_uhr"), a.batch
    dev = dev(rang)
    rate = lambda f: min(1, f * 50 + 0.02) * (1 + math.cos(math.pi * f)) / 2
    for v in a.varianten:
        baum, *eig = v.split(";")
        e = VOREIN | dict(z.split("=") for z in eig)
        z = {x: float(y) for x, y in e.items() if x not in ("wahl", "teilen", "plan")}
        a.batch = int(z["batch"]) or gross
        N, korb = a.batch * 512, a.korb * gross // a.batch
        teilen, runden = [int(x) for x in e["teilen"].split(",") if x], int(z["runden"]) or a.runden
        st = Strom(rang, a.ab, int(1.6 * (a.tokens + a.ordnen * gross * 512)))      # jede Stelle höchstens einmal: Neuer Text ist auch der Prüftext der Blöcke
        t = TokenTrainer(st.text, a.kerne, 0, w["schichten"], 512, leere_plaetze(rang), 0.02, gelernt=m.state_dict())
        modell = t.modell
        alt = baum.startswith("alt")
        if baum == "netz":                                             # Vergleich: dasselbe kleine Netz liest denselben Text und lernt einfach weiter
            start, schritte, ges = time.time(), int(a.tokens / N), 0.0
            for i in range(a.ordnen * gross // a.batch):
                st.hole(a.batch)                                       # denselben Anfang überspringen, den die anderen zum Ordnen brauchen
            t.nr = 0
            for i in range(schritte):
                q, (text, anf) = time.perf_counter(), st.hole(a.batch)
                t.text = torch.from_numpy(text); k = rate(i / schritte) * z["mit"]
                t.schritt(anf, w["lr"] * k, w["lr_ein"] * k, w["lr_aus"] * k, lr_muon=w["lr_muon"] * k)
                ges += time.perf_counter() - q
                if (i + 1) % max(1, schritte // a.messen) == 0 or i == schritte - 1:
                    d = verlust(t.als_modell(), rang, dev)[0]
                    print(f"  {(i + 1) * N / 1e6:5.0f} Mio. Tokens, dev {d:.4f}", flush=True)
            print(f"  FERTIG {v}: dev {d:.4f}, {modell.feste_gewichte() / 1e6:.2f} Mio. feste Gewichte, alle je Token benutzt | {ges / schritte / N * 1e9:.0f} ns je Token", flush=True)
            st.faden.join()
            continue
        teile = [x.split(":") for x in baum.split("+")]
        groessen = [tuple(map(int, g.split(","))) for _, g in teile]
        T, anfang = len(teile), sum(x[0] * x[1] for x in groessen)
        kraft = z["kraft"] or (0.5 if T == 1 else 0.8 / T)
        if alt:
            wald = b = Geloest(*groessen[0])
        else:
            platz = int(z["ziel"])
            assert not (z["wuerfel"] and z["top"] > 1)
            wald = Wald([x for x, _ in teile], [(*g, g[0] * g[1] + max(0, platz - anfang)) for g in groessen], modell.ein.detach(), int(z["zweige"]), int(z["top"]), z["tau"])
            for b in wald.baeume:
                b.wuerfel = int(z["wuerfel"])
        kn, ky, kg, kw = torch.empty(korb, N, D), torch.empty(N, D), torch.empty(korb, N, D), torch.empty(T, korb, int(z["top"]), N, dtype=torch.int32)
        kp = torch.empty(kw.shape)
        ks, kx, plan = torch.empty(N), torch.empty(korb, N, dtype=torch.int64), [int(x) for x in e["plan"].split(",") if x]

        def lies(i=0, **q):
            text, anf = st.hole(a.batch)
            t.text = torch.from_numpy(text)
            if mit and "keim" in q:
                k = mit * rate(getan / ges_s)
                l = t.schritt(anf, w["lr"] * k, w["lr_ein"] * k, w["lr_aus"] * k, lr_muon=w["lr_muon"] * k, sammeln=(kn[i], ky, kg[i]), **q)
            else:
                l = t.sammle(anf, kn[i], ky if "keim" in q else ks, kg[i], **q)
            if not alt and (i == 0 or wachsen):
                kx[i] = torch.from_numpy(text[(np.asarray(anf)[:, None] + np.arange(512)).reshape(-1)].astype(np.int64))
            return l
        start, wachsen, mit, getan = time.time(), False, z["mit"], 0
        for i in range(a.ordnen * gross // a.batch):
            lies()
            if alt:
                b.ordne(kn[0], i)
                continue
            for j, b in enumerate(wald.baeume):
                if i == 0 and wald.arten[j][0] == "n":
                    b.mass(kg[0].T @ kg[0] / N, z["hoch"])
                b.ordne(wald.groesse(j, kn[0], kx[0]).contiguous(), i)
        if alt:
            b.w = torch.zeros(b.E, D, D)
        else:
            for j, b in enumerate(wald.baeume):
                b.fertig(); wald.richte(j, wald.groesse(j, kn[0], kx[0])[:20000].contiguous())
                if wald.arten[j][2] in [x[2] for x in wald.arten[:j]]:
                    b.lk[b.platz] = 30.0                               # nur der erste Baum mit derselben Eingabe ändert etwas für alle Tokens gemeinsam
        ges_s = max(1, int(a.tokens / N))                               # plan: Verhältnis der Längen der Runden, sonst alle gleich lang
        plan = np.diff(np.round(np.cumsum([0] + (plan or [1] * runden)) / sum(plan or [1] * runden) * ges_s)).astype(int).tolist()
        runden, gelesen, t.nr = len(plan), 0, 0
        g = wald.gewichte()
        print(f"== {v}\n  {g[0] / 1e6:.1f} Mio. feste Gewichte am Anfang, je Token benutzt {(modell.feste_gewichte() + g[1]) / 1e6:.3f} Mio. (mit Kern), {runden} Runden, Kraft {kraft:.2f}, geordnet in {time.time() - start:.0f} s", flush=True)
        uhr, start, l = dict(lesen=0.0, summen=0.0, rechnen=0.0, messen=0.0), time.time(), 0.0
        for i in range(4):
            uhren[i] = 0
        for r, je in enumerate(plan, 1):
            l, wachsen, gelesen = 0.0, r in teilen, gelesen + je
            for j in range(je):
                q = time.perf_counter()
                if alt:
                    l += lies(gel=b.c()) / je
                    b.F += (kg[0][::8].T @ kg[0][::8]).double(); b.N += len(kg[0][::8])
                else:
                    i = j % korb
                    l += lies(i, keim=wald.c(kw[:, i], kp[:, i])) / je
                p, getan = time.perf_counter(), getan + 1
                uhr["lesen"] += p - q
                if not alt and (i == korb - 1 or j == je - 1):
                    for b, x, y, art in zip(wald.baeume, kw, kp, wald.arten):
                        b.sammle(kn[: i + 1], kg[: i + 1], x[: i + 1], y[: i + 1], int(z["teil"]), 512, art[2])
                    uhr["summen"] += time.perf_counter() - p
            q, s = time.perf_counter(), 0
            if alt:
                s = b.runde(3000, 1.0, 0.0, 0.5)
            else:
                for b in wald.baeume:
                    b.pruefe()
                    streck = b.auslese(z["lern"], z["streck"], z["krumm"], z["prior"]) if r > 1 else None
                    s += b.runde(z["k"], z["kn"], z["d"], kraft, streck)
                    b.leere()
                K = i + 1                                              # so viele Stapel liegen im Korb
                if r in teilen:                                        # Blöcke vermehren sich: wer auf frischem Text am meisten bringt, egal in welchem Baum
                    ist, soll = sum(b.E for b in wald.baeume), round(anfang * (z["ziel"] / anfang) ** ((teilen.index(r) + 1) / len(teilen)))
                    wert = torch.cat([b.ruf[: b.E] * b.na[: b.E] if e["wahl"] == "gewinn" else torch.rand(b.E, dtype=torch.double) if e["wahl"] == "zufall" else b.na[: b.E].double() for b in wald.baeume])
                    wen, ab = wert.argsort(descending=True)[: min(soll - ist, ist)], 0
                    for j, b in enumerate(wald.baeume):
                        x, ab = wen[(wen >= ab) & (wen < ab + b.E)] - ab, ab + b.E
                        if len(x):
                            b.vermehre(x, kw[j, :K, 0].reshape(-1), kn[:K].view(-1, D) if wald.arten[j][0] == "n" else wald.v, wald.zeilen(j, kx[:K].view(-1, 512)), z["erbe"]); wald.richte(j, wald.groesse(j, kn[0], kx[0])[:20000].contiguous())
            p = time.perf_counter()
            uhr["rechnen"] += p - q
            if r % max(1, runden // a.messen) == 0 or r == runden:
                if mit:
                    t.als_modell()                                     # gelernte dichte Gewichte ins Modell
                modell.bloecke = wald
                d = verlust(modell, rang, dev)[0]
                modell.bloecke = None
                print(f"  Runde {r:3}, {gelesen * N / 1e6:5.0f} Mio. Tokens, Trainings-Loss {l:.4f}, gescheitert {s} | dev {d:.4f}" + ("" if alt else f", Blöcke {'+'.join(str(b.E) for b in wald.baeume)}, Gewinn der Blöcke gegen ihre Mütter (nats je Token) "
                      + " ".join(f"{b.gesamt / je / N:.4f}" for b in wald.baeume if r > 1)), flush=True)
                uhr["messen"] += time.perf_counter() - p
        ges, n = time.time() - start - uhr["messen"], gelesen * N
        g = wald.gewichte()
        print(f"  FERTIG {v}: dev {d:.4f}, {g[0] / 1e6:.1f} Mio. feste Gewichte, je Token benutzt {(modell.feste_gewichte() + g[1]) / 1e6:.3f} Mio. | mit allem {ges / n * 1e9:.0f} ns je Token (lesen {uhr['lesen'] / n * 1e9:.0f}"
              + ("" if alt else " = " + " + ".join(f"{x} {y / n * 1e9:.0f}" for x, y in zip(("Kern", "Wahl", "Anwenden", "Ausgabe"), uhren)))
              + f", Summen {uhr['summen'] / n * 1e9:.0f}, ausrechnen {uhr['rechnen'] / n * 1e9:.0f}; ohne Zwischenmessung, ohne Ordnen), Speicher bisher höchstens {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.1f} GB", flush=True)
        assert st.stand() <= st.st.n, "der Text reichte nicht, Stücke kamen doppelt"
        if a.name:
            modell.bloecke = wald
            x = verlust(modell, rang, geschichten())
            print(f"  TESTGESCHICHTEN {v}: Loss {x[0]:.4f} auf {x[1]:,} Zielen", flush=True)
            sichere(a.name, modell, rang, w | dict(name=a.name, kern=a.kern, art="Keimwald", wald=v, tokens=w["tokens"] + n, tokens_kern=w["tokens"], sekunden=w["sekunden"] + ges, sekunden_kern=w["sekunden"],
                                                   loss_64=x[0], ziele_64=x[1], loss_dev=d, gewichte_fest=modell.feste_gewichte(), gewichte_je_token=round(modell.gewichte_je_token()), ab=a.ab, stuecke=st.stand()))
            modell.bloecke = None
            print(f"  gespeichert als {a.name}", flush=True)
        st.faden.join()
        del b, wald, kn, kg, kw, kp, t
