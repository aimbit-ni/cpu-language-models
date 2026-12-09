"""Brutreaktor: dieselben Matrizen wie die Formel in numpy, egal in welchen Häppchen die Tokens kommen, und angewendet wird, was gerade gilt."""
from math import prod

import numpy as np
import pytest
import torch

from ckern import D
from netz.reaktor import Reaktor
from netz.test_geloest import zustaende

voll = lambda M: np.triu(M) + np.triu(M, 1).T                      # im Kern steht nur das obere Dreieck
K, KRAFT = (40.0, 60.0, 50.0), (0.8, 0.9, 0.7)


def gewaehlt(r, n):
    """Welchen Block die schnelle Wahl jedem Token gibt. Bei fast gleichem Abstand entscheidet die Rundung, dann weicht r.wer ab."""
    z = torch.empty(len(n), dtype=torch.long)
    r.wende_an(n)
    z[r.liste.long()] = torch.repeat_interleave(torch.arange(r.E), (r.ab[1:] - r.ab[:-1]).long())
    return z


def baue(*baum, erste=(1e9, 1e9, 1e9), **kw):
    n = zustaende(6000)
    g = (n @ torch.randn(D, D, generator=torch.Generator().manual_seed(1)) * 0.1 + torch.randn(6000, D, generator=torch.Generator().manual_seed(2))).contiguous()
    r = Reaktor(*baum, stufen=[dict(k=k, kraft=f, erste=e, wachs=1.0) for k, f, e in zip(K, KRAFT, erste)], **kw)
    for i in range(5):
        r.ordne(n, i)
    return n, g, r


@pytest.mark.parametrize("baum,grat", [((2, 3), 0), ((2, 2, 2), 0), ((2, 3), 1)])
def test_wie_formel(baum, grat):
    """Alle Tokens warten bis zum Schluss: dann muss genau die Formel herauskommen. Puffer und Summen rechnen mit 16 Bit, deshalb etwas ungenauer."""
    n, g, r = baue(*baum, cap=600, ks=300.0, daempfung=0.2, grat=grat)
    for a in range(0, 6000, 1000):
        r.fuettere(n[a:a + 1000].contiguous(), g[a:a + 1000].contiguous())
    assert int(r.voll.sum()) > 0 and r.rea.reife[2] == 0
    r.schluss()
    assert r.rea.kaputt == 0 and r.rea.reife[2] == r.E and int(r.t[2]["nw"].sum()) == 6000 == int(r.t[2]["na"].sum())
    N, G, schritt, zahl, mit, ridge = n.double().numpy(), g.double().numpy(), {}, {}, {}, lambda M, d: M + d * np.trace(M) / D * np.eye(D)
    anfang = 0 if len(baum) == 3 else 1
    blatt = gewaehlt(r, n).numpy()
    for t in range(anfang, 3):
        w = blatt // prod(r.f[t + 1:])
        for e in range(r.n[t]):
            i, o = w == e, w == e
            if t == 2:
                o = w // r.f[2] == e // r.f[2]                      # Vorwissen über Streuung und Krümmung: alle Tokens der Obergruppe
            z = zahl[t, e] = i.sum()
            S, F = ((X[i].T @ X[i] + 300 * X[o].T @ X[o] / o.sum()) / (z + 300) for X in (N, G))
            assert np.abs(voll(r.t[t]["A"][e].numpy()) - N[i].T @ N[i]).max() < 1e-3 * np.abs(N[i].T @ N[i]).max()
            mit[t, e] = K[t] / (z + K[t]) * np.eye(D)
            if grat and t == 2:                                     # jede Richtung für sich gebremst
                M = K[t] * N[o].T @ N[o] / o.sum()
                B = np.linalg.inv(ridge(N[i].T @ N[i] + M, 1e-3))
                mit[t, e], schritt[t, e] = M @ B, -KRAFT[t] * np.linalg.inv(ridge(F, 0.2)) @ (G[i].T @ N[i]) @ B
                continue
            schritt[t, e] = -KRAFT[t] / (z + K[t]) * np.linalg.inv(ridge(F, 0.2)) @ (G[i].T @ N[i]) @ np.linalg.inv(ridge(S, 1e-3))
    for t in range(anfang, 3):
        for e in range(r.n[t]):
            soll, anteil, q, u = 0, np.eye(D), t, e
            while q >= anfang:                                      # der Schritt der Gruppe darüber kommt im Verhältnis k / (k + Tokens) an
                soll, anteil, q, u = soll + schritt[q, u] @ anteil, mit[q, u] @ anteil, q - 1, u // r.f[q]
            assert np.linalg.norm(r.t[t]["w"][e].numpy() - soll) < 1e-2 * np.linalg.norm(soll)


def test_reift_fuer_sich():
    """Gruppen reifen, sobald sie genug eigene Tokens haben, danach erst wieder bei doppelt so vielen. Kein Token geht verloren."""
    n, g, r = baue(2, 2, 3, cap=32, genug=200, erste=(600, 300, 100))
    for a in range(0, 6000, 100):
        r.fuettere(n[a:a + 100].contiguous(), g[a:a + 100].contiguous())
    assert 2 <= r.rea.reife[0] <= 10 and 4 <= r.rea.reife[1] <= 20 and 10 <= r.rea.reife[2] < 12 * 6 and r.rea.kaputt == 0
    assert int(r.t[2]["nw"].sum()) == int(r.t[1]["nw"].sum()) == int(r.t[0]["nw"].sum()) == 6000 - int(r.voll.sum())
    for na, nw, A in zip(*(r.t[2][q] for q in ("na", "nw", "A"))):      # Streuung aus einem Teil der Tokens, aber richtig gemittelt (jeder Zustand hat die Länge D)
        assert 200 <= na < nw and abs(A.trace() / na / D - 1) < 1e-2


def test_geht_mit():
    """Reift eine grobe Gruppe, gehen Obergruppen und reife Blöcke im Verhältnis k / (k + Tokens) mit, unreife Blöcke behalten keine eigene Matrix."""
    n, g, r = baue(2, 2, 2, grat=0)
    r.fuettere(n, g)
    t0, t1, t2 = r.t
    t1["w"].normal_(); t2["w"].normal_()
    t1["nc"][0] -= 1; t2["nc"][1] -= 1                             # Obergruppe 0 und Block 1 gelten als schon einmal gereift
    vorher = [t["w"].clone() for t in r.t]
    r.rea.s[0].erste = 1
    r.fuettere(n[:1].contiguous(), g[:1].contiguous())             # wartet im Puffer, aber die groben Gruppen sind jetzt dran
    d = t0["w"] - vorher[0]
    q = [K[1] / (K[1] + int(t1["nw"][0])), 1.0, 1.0, 1.0]
    assert r.rea.reife[0] == 2 and d.abs().max() > 0
    for u in range(4):
        assert (t1["w"][u] - vorher[1][u] - q[u] * d[u // 2]).abs().max() < 1e-4
        for e in (2 * u, 2 * u + 1):
            f = q[u] * K[2] / (K[2] + int(t2["nw"][e])) if e == 1 else 0.0
            assert (t2["w"][e] - vorher[2][e] - f * d[u // 2]).abs().max() < 1e-4


@pytest.mark.parametrize("baum", [(19, 37), (5, 6, 18)])
def test_wahl_und_anwenden(baum):
    """Viele Tokens, viele Blöcke, mehrere Kerne: gleiche Wahl wie Token für Token, und jedes Token bekommt seine Matrix oder die der Obergruppe."""
    n, r = zustaende(5000, 3), Reaktor(*baum)
    r.ordne(n, 0); r.ordne(n, 1)
    for t in r.t[1:]:
        t["w"].normal_(0, 0.05)
    r.t[1]["nw"][:] = 5
    r.t[2]["nw"][::3] = 5                                          # alle Obergruppen und jeder dritte Block sind reif
    r.bereit()
    x, z = 3 * n.view(50, 100, D), torch.empty(5000, dtype=torch.long)
    aus = r(x).view(-1, D) / 3
    z[r.liste.long()] = torch.repeat_interleave(torch.arange(r.E), (r.ab[1:] - r.ab[:-1]).long())
    W = torch.where((z % 3 == 0)[:, None, None], r.t[2]["w"][z], r.t[1]["w"][z // r.f[2]])
    y = torch.einsum("nod,nd->no", W, n)
    assert sorted(r.liste.tolist()) == list(range(5000)) and (aus - n - y).norm() < 5e-3 * y.norm()                # halbe Genauigkeit
    assert (z == r.wer(n)).float().mean() > 0.995 and len(z.unique()) > 400      # bei fast gleichem Abstand darf die Wahl durch Rundung anders ausfallen


@pytest.mark.parametrize("art", ["gleich", "weiss", "krumm"])
def test_raum(art):
    """Gewählt wird der Mittelpunkt mit dem kleinsten Abstand im verlangten Raum."""
    n, r = zustaende(3000, 4) * torch.linspace(0.2, 2, D), Reaktor(7, 5)
    n = n.contiguous()
    r.raum(art, n, n * torch.linspace(1, 3, D))
    for i in range(3):
        r.ordne(n, i)
    d = n[:, None] - r.t[0]["mz"][None]
    a = torch.einsum("nkd,de,nke->nk", d, r.q, d) / 2 - r.t[0]["mb"]
    assert (a.argmin(1) == r.wer(n, 1)).float().mean() > 0.995 and abs((r.q * (n.T @ n)).sum() / 3000 / (D if art != "gleich" else (n * n).sum() / 3000) - 1) < 1e-3


def test_probe():
    """Verlängerung und gelerntes k nach der Formel. Ist eine Matrix absichtlich doppelt so groß, wie sie sein sollte, verkürzt die Probe sie und hält sie künftig näher an der Obergruppe."""
    n, g, r = baue(2, 3, cap=2000, erste=(1e9, 1e9, 1e9), streck=0.5, lern=1.0, krumm=1.0, prior=2.0)
    r.fuettere(n, g); r.schluss()
    u0, o, e = r.t[2]["w"][1] - r.t[1]["w"][0], r.t[1]["w"][0].clone(), 1
    r.t[2]["w"][e] = o + 2 * u0
    alt = {q: r.t[2][q][e].clone() for q in ("w", "A", "F", "na", "nw", "lk")}
    r.fuettere(n, g)
    r.rea.s[2].kraft = r.rea.s[1].kraft = 0.0                      # nur die Probe
    r.schluss()
    u, C, z = (alt["w"] - o).double().numpy(), (g[gewaehlt(r, n) == e].T @ n[gewaehlt(r, n) == e]).double().numpy(), int(r.t[2]["nw"][e] - alt["nw"])
    A, F, na = voll(r.t[2]["A"][e].double().numpy()), voll(r.t[2]["F"][e].double().numpy()), int(r.t[2]["na"][e])
    lin, quad = (u * C).sum(), (u * (F @ u @ A)).sum() / na / na * z
    b = float(np.clip(-lin / (quad + 2.0), -1, 1))                 # noch keine Probe vorher, also kein Mittel der Stufe
    assert abs(float(r.t[2]["quad"][e]) / quad - 1) < 1e-2 and abs(float(r.t[2]["lin"][e]) - lin) < 1e-2 * abs(lin) + 1e-2
    assert abs(float(r.t[2]["lk"][e] - alt["lk"]) + b) < 1e-2 and np.linalg.norm(r.t[2]["w"][e].numpy() - alt["w"].numpy() - 0.5 * b * u) < 1e-2 * np.linalg.norm(u)


def test_gruppiere():
    """Obergruppen aus benachbarten Blöcken: Die Wahl bleibt dieselbe (nur umnummeriert), und in einer Obergruppe liegen die Mittelpunkte näher beieinander als vorher."""
    n, r = zustaende(6000, 5), Reaktor(3, 4, 5)
    for i in range(4):
        r.ordne(n, i)
    weit = lambda: r.t[2]["mz"].view(12, 5, D).var(1).sum()
    wer, alt, v = gewaehlt(r, n), r.t[2]["mz"].clone(), weit()
    r.gruppiere()
    neu = gewaehlt(r, n)
    assert (alt[wer] - r.t[2]["mz"][neu]).abs().max(1)[0].lt(1e-6).float().mean() > 0.995 and (neu // 20 == wer // 20).float().mean() > 0.995 and weit() < v
    assert sorted(map(tuple, alt.tolist())) == sorted(map(tuple, r.t[2]["mz"].tolist()))


def test_geht_mit_je_richtung():
    """Wie test_geht_mit, aber jede Richtung für sich: Der Schritt b der groben Gruppe kommt in Obergruppe und Block als b k Mo (A + k Mo)^-1 an."""
    n, g, r = baue(2, 2, 2, grat=1)
    r.fuettere(n, g); r.schluss()
    r.fuettere(n, g)
    vorher, gr = [t["w"].clone() for t in r.t], lambda M: M + 1e-3 * np.trace(M) / D * np.eye(D)
    r.rea.s[0].erste = 1; r.rea.s[0].wachs = 0
    r.fuettere(n[:1].contiguous(), g[:1].contiguous())
    S = lambda t, e: voll(r.t[t]["A"][e].double().numpy()) / float(r.t[t]["na"][e])
    for e in range(8):
        soll = (r.t[0]["w"] - vorher[0])[e // 4].double().numpy()
        for t, i, o in ((1, e // 2, e // 4), (2, e, e // 2)):
            M = K[t] * S(t - 1, o)
            soll = soll @ M @ np.linalg.inv(gr(float(r.t[t]["nw"][i]) * S(t, i) + M))
            assert np.linalg.norm((r.t[t]["w"] - vorher[t])[i].numpy() - soll) < 2e-2 * np.linalg.norm(soll)
