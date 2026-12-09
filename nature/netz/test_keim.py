"""Keimzentrum: Wahl, Summen, Lösung und Prüfung in C wie die Formeln in numpy, Teilen und Sterben lassen alles stimmig."""
import numpy as np
import torch

from ckern import D
from netz.keim import Keim
from netz.test_geloest import zustaende


def baue(e1=3, e2=4, platz=20, N=5000, top=1, zweige=2):
    n, b = zustaende(N), Keim(e1, e2, platz, zweige, top)
    g = (n @ torch.randn(D, D) * 0.1 + torch.randn_like(n)).contiguous()
    b.mass(g.T @ g / N)
    for i in range(4):
        b.ordne(n, i)
    b.fertig()
    return n, g, b


def test_wahl_und_summen():
    n, g, b = baue()
    b.gruppe[:12] = torch.tensor([0, 1, 2, 0, 1, 2, 0, 0, 0, 0, 1, 2]); b.richte()      # ungleich viele Blöcke je Gruppe
    wer, p = b.waehle(n); w, wer = wer, wer[0].long()
    x = (n @ b.Q.T).double()
    grob = (b.km.b1 - (x[:, None] - b.km.z1).square().sum(-1) / 2).argmax(-1)
    d = b.b2[:12] - (x[:, None] - b.c2[:12]).square().sum(-1) / 2
    d[b.gruppe[:12][None] != grob[:, None]] = -1e30
    assert (d.argmax(-1) == wer).float().mean() > 0.99                                # Gleichstände dürfen anders ausgehen
    assert (p == 1).all()
    b.sammle(n, g, w, p)
    for e in range(12):
        X, G = n[wer == e], g[wer == e]
        for ist, soll in ((b.A[e], X.T @ X), (b.C[e], G.T @ X), (b.F[e], G.T @ G)):
            assert (ist - soll).abs().max() < 1e-2 * soll.abs().max()
        assert b.na[e] == b.nr[e] == len(X)


def test_loesung_wie_formel():
    n, g, b = baue()
    b.sammle(n, g, *b.waehle(n))
    P, K = b.platz, len(b.kind)
    k = torch.rand(P + K).double() * 50 + 30
    b.lk[: P + K] = k.log()
    b.alt[2] = 500.0
    b.pruefe()
    assert b.runde(1.0, 30.0, 0.1, 0.7) == 0
    I, A, c, F, na = np.eye(D), {}, {}, {}, {}
    def summe(x):
        if x < P:
            A[x], c[x], F[x], na[x] = b.A[x].double().numpy(), b.C[x].double().numpy(), b.F[x].double().numpy(), int(b.na[x])
        else:
            q = b.kind[x - P]
            for y in q:
                summe(y)
            na[x], c[x] = sum(na[y] for y in q) + float(b.alt[x - P]), sum(c[y] for y in q)
            f = na[x] / sum(na[y] for y in q)
            A[x], F[x] = f * sum(A[y] for y in q), f * sum(F[y] for y in q)
    def loese(x, xo, mo, fo):
        H = (F[x] + 30 * fo) / (na[x] + 30); H = H + 0.1 * np.trace(H) / D * I
        M = A[x] + float(k[x]) * mo; M = M + 1e-2 * np.trace(M) / D * I
        s = (-np.linalg.inv(H) @ c[x] + float(k[x]) * xo @ mo) @ np.linalg.inv(M)
        assert np.abs(b.w[x].numpy() - 0.7 * s).max() < 5e-3 * np.abs(s).max()
        for y in b.kind[x - P] if x >= P else ():
            loese(y, s, A[x] / na[x], F[x] / na[x])
    summe(P)
    assert abs(na[P] - 5500) < 2
    loese(P, 0 * I, A[P] / na[P], F[P] / na[P])


def test_pruefung():
    n, g, b = baue()
    wer, p = b.waehle(n)
    b.sammle(n, g, wer, p)
    wer = wer[0]
    b.w.normal_(std=0.01)
    lin, quad = b.pruefe()
    for e in (0, 7):
        i = wer == e
        u = (b.w[e] - b.w[b.mutter[e]]).double(); s = ((n[i].double() @ u.T) * g[i]).sum(-1)
        assert abs(s.sum() - lin[e]) < 1e-3 * s.abs().sum()
        q = torch.trace(b.F[e].double() @ u @ b.A[e].double() @ u.T) / int(i.sum())
        assert abs(q - quad[e]) < 1e-3 * q


def test_teilen():
    n, g, b = baue()
    w, eins = b.waehle(n)
    b.sammle(n, g, w, eins); b.pruefe(); b.runde(100.0); b.leere()
    wer = w[0]
    vorher, alt, zahl = b.dazu(n, w, eins, n.clone()), b.A[5].clone(), int(b.na[5])
    ich = torch.arange(len(n), dtype=torch.int32)
    assert b.vermehre(torch.tensor([5, 2]), wer, n, ich, erbe=10**9) == 2
    assert b.E == 14 and torch.allclose(b.A[5] + b.A[12], alt, rtol=1e-4) and b.gruppe[12] == b.gruppe[5] and b.mutter[5] == b.mutter[12] != b.mutter[2]
    neu = b.waehle(n)[0][0]
    assert 0.2 < ((neu == 12) & (wer == 5)).sum() / (wer == 5).sum() < 0.8                # ein guter Teil geht zum zweiten Kind
    x, i = n @ b.Q.T, wer == 5                                                             # und die Kinder liegen näher an ihren Tokens als die Mutter
    assert (x[i][:, None] - b.c2[[5, 12]]).square().sum(-1).min(-1)[0].mean() < (x[i] - x[i].mean(0)).square().sum(-1).mean() * 0.999
    gleich = (wer == neu) | ((neu == 12) & (wer == 5)) | ((neu == 13) & (wer == 2))
    assert torch.allclose(b.dazu(n, neu, eins, n.clone())[gleich], vorher[gleich], atol=1e-3)                        # Kinder rechnen zuerst wie die Mutter
    assert b.vermehre(torch.tensor([12]), neu, n, ich, erbe=10) == 1
    assert b.vermehre(torch.tensor([1]), neu, n, ich * 0) == 0                             # lauter gleiche Tokens: nicht teilbar
    b.pruefe()
    assert abs(int(b.na[b.mutter[5]]) - zahl) < 4                                         # die Mutter hat nichts vergessen


def test_mehrere_bloecke_je_token():
    """top=3: die nächsten drei Blöcke der Gruppe mit Softmax-Gewichten, Anwenden und Summen wie in PyTorch. A und F nur aus dem ersten Viertel jedes Stapels."""
    n, g, b = baue(top=3)
    b.gruppe[:12] = torch.tensor([0, 1, 2, 0, 1, 2, 0, 0, 0, 0, 1, 1]); b.richte()         # Gruppe 2 hat nur zwei Blöcke
    b.waerme(n)
    wer, p = b.waehle(n)
    x = (n @ b.Q.T).double()
    grob = (b.km.b1 - (x[:, None] - b.km.z1).square().sum(-1) / 2).argmax(-1)
    d = b.b2[:12] - (x[:, None] - b.c2[:12]).square().sum(-1) / 2
    d[b.gruppe[:12][None] != grob[:, None]] = -1e30
    soll = torch.zeros(len(n), 12, dtype=torch.double).scatter_(1, (o := d.topk(3, -1)).indices, (o.values / b.tau).softmax(-1))
    ist = torch.zeros(len(n), 12, dtype=torch.double).scatter_add_(1, wer.T.long(), p.T.double())
    assert (ist - soll).abs().mean() < 2e-3 and 0.5 < p[0].mean() < 0.95 and torch.allclose(p.sum(0), torch.ones(len(n)))
    b.w.normal_(std=0.1); b.halb()
    for T, ein in ((1 << 40, 0), (100, 2)):                                               # auch mit dem Zustand zwei Stellen davor, Sequenzen zu 100
        m = n[torch.arange(5000) - (torch.arange(5000) % T).clamp(max=ein)]
        assert torch.allclose(b.dazu(n, wer, p, n.clone(), T, ein), n + torch.einsum("ne,eij,nj->ni", ist.float(), b.w[:12], m), atol=5e-2)
        b.leere(); b.A.zero_(); b.F.zero_(); b.na.zero_()
        s = lambda t: t.view(*t.shape[:-1], 2, 2500).movedim(-2, 0).contiguous()            # zwei Stapel zu 2500
        b.sammle(n.view(2, 2500, D), g.view(2, 2500, D), s(wer), s(p), 4, T, ein)
        vorn = (torch.arange(5000) % 2500 < 625).float()[:, None]
        q = ist.float()
        for e in (1, 2, 8):
            for a, c in ((b.C[e], (g * q[:, e:e + 1]).T @ m), (b.A[e], 4 * (m * q[:, e:e + 1] * vorn).T @ m), (b.F[e], 4 * (g * q[:, e:e + 1] * vorn).T @ g)):
                assert (a - c).abs().max() < 1e-2 * c.abs().max()
            assert abs(b.nr[e] - q[:, e].sum()) < 1e-2 and abs(b.na[e] - 4 * (q[:, e] * vorn[:, 0]).sum()) < 1e-2


def test_fast_gleiche_zustaende():
    """Ein Block, dessen Zustände fast gleich sind: Die Streuung um die Mitte bleibt genau, auch wenn die Matrix-Einheit nur halbe Genauigkeit hat."""
    n, g, b = baue()
    n = (n[:1] * 3 + 0.02 * n).contiguous()
    wer = torch.full((1, len(n)), 4, dtype=torch.int32)
    b.sammle(n, g, wer, torch.ones(wer.shape), 2)
    vorn = n[:2500].double()
    m = vorn.mean(0)
    soll, ist = (vorn - m).T @ (vorn - m), b.A[4].double() / 2 - 2500 * torch.outer(m, m)
    assert (ist - soll).norm() < 0.05 * soll.norm() and (b.C[4] - g.T @ n).norm() < 1e-2 * (g.T @ n).norm() and b.na[4] == b.nr[4] == 5000


def test_teilen_flach():
    """Mit zweige=8 werden die Kinder eines geteilten Blocks Geschwister unter derselben Mutter, solange sie Platz hat. Es geht kein Text verloren."""
    n, g, b = baue(zweige=8)
    w, eins = b.waehle(n)
    b.sammle(n, g, w, eins); b.pruefe(); b.runde(100.0); b.leere()
    mutter, K, alles, alt = int(b.mutter[5]) - b.platz, len(b.kind), float(b.na[int(b.platz)]), b.alt.sum()
    kinder = len(b.kind[mutter])
    ich = torch.arange(len(n), dtype=torch.int32)
    assert b.vermehre(torch.tensor([5]), w[0], n, ich, erbe=10) == 1
    if kinder < 8:
        assert len(b.kind) == K and 12 in b.kind[mutter] and len(b.kind[mutter]) == kinder + 1 and b.mutter[12] == b.mutter[5]
    else:
        assert len(b.kind) == K + 1 and 12 in b.kind[-1]
    assert b.alt.sum() > alt
    b.pruefe(); assert abs(float(b.na[b.platz]) - alles) < 2 * len(n) * 0.01 + 1
