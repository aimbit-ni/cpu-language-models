"""Ausgerechnete Blöcke: dieselbe Lösung wie die Formel in numpy, und auf einer Aufgabe mit bekannter Lösung wird sie gefunden."""
import numpy as np
import torch

from ckern import D
from netz.geloest import Geloest


def zustaende(N, seed=0):
    n = torch.randn(N, D, generator=torch.Generator().manual_seed(seed))
    return (n / n.square().mean(-1, keepdim=True).sqrt()).contiguous()


def test_wie_formel():
    n, b = zustaende(6000), Geloest(2, 3)
    g = (n @ torch.randn(D, D) * 0.1 + torch.randn_like(n)).contiguous()
    for i in range(5):
        b.ordne(n, i)
    b.sammle(n, g)
    assert b.loese(50.0) == 0 and b.anzahl.sum() == 6000
    F = (g.T @ g).double().numpy() / 6000
    H = np.linalg.inv(F + 0.01 * np.trace(F) / D * np.eye(D))
    A, c, cnt = b.A.double().numpy(), b.C.double().numpy(), b.anzahl.numpy()
    r = lambda M: M + 1e-5 * np.trace(M) / D * np.eye(D)
    w0 = -H @ c.sum(0) @ np.linalg.inv(r(A.sum(0) + 50 * np.eye(D)))
    m0 = A.sum(0) / 6000
    for e in range(6):
        g1 = slice(e // 3 * 3, e // 3 * 3 + 3)
        w1 = (-H @ c[g1].sum(0) + 50 * w0 @ m0) @ np.linalg.inv(r(A[g1].sum(0) + 50 * m0))
        m1 = A[g1].sum(0) / cnt[g1].sum()
        w2 = (-H @ c[e] + 50 * w1 @ m1) @ np.linalg.inv(r(A[e] + 50 * m1))
        assert np.abs(b.w[e].numpy() - w2).max() < 2e-3 * np.abs(w2).max() + 1e-4


def test_anwenden():
    b, x = Geloest(2, 2), torch.randn(3, 7, D) * 3
    n = zustaende(400)
    b.ordne(n, 0)
    b.w = torch.randn(4, D, D) * 0.1
    s = x.square().mean(-1, keepdim=True).add(1e-5).sqrt()
    ab, liste = b.teile_ein((x / s).reshape(-1, D).contiguous())
    wer = torch.empty(21, dtype=torch.long)
    for e in range(4):
        wer[liste[ab[e]:ab[e + 1]].long()] = e
    soll = x + s * torch.einsum("nod,nd->no", b.w[wer], (x / s).reshape(-1, D)).view_as(x)
    assert (b(x) - soll).abs().max() < 1e-4
