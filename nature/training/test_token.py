"""Der Token-Schritt in C muss denselben Loss und dieselben Ableitungen liefern wie PyTorch, und er muss lernen."""
import numpy as np
import pytest
import torch

import ckern
from attention.folgen import zeilen
from training.nano_token import C, TokenTrainer


def text(n=4000):
    r = np.random.default_rng(0)
    return np.where(r.random(n) < 0.5, r.integers(0, 40, n), ckern.K0 + r.integers(0, 30, n) * ckern.S + r.integers(0, 40, n)).astype(np.uint16)


@pytest.mark.parametrize("kerne,ctx,maskiert", [(1, 48, False), (3, 48, False), (3, 600, False), (3, 48, True)])
def test_gleich_pytorch(kerne, ctx, maskiert):
    maske = (np.random.default_rng(5).random(4000) < 0.3).astype(np.uint8) if maskiert else None
    t = TokenTrainer(text(), kerne, schichten=2, ctx=ctx, maske=maske)
    m = t.modell
    for q in (t.p, m.p1.data, m.w2.data, m.b2.data):
        q += torch.randn_like(q) * 0.05
    m = t.als_modell()
    start = np.array([0, 100, 333, 1200, 2500])
    g = [torch.empty_like(t.p), torch.empty_like(m.ein), torch.empty_like(m.w2), torch.empty_like(m.b2)]
    loss = t.schritt(start, 0.0, g=g)
    x = torch.from_numpy(np.stack([t.text.numpy()[s:s + ctx + 1] for s in start]).astype(np.int64))
    l = m.verluste(x[:, :-1], x[:, 1:])
    l = l[torch.from_numpy(np.stack([maske[s + 1:s + ctx + 1] for s in start])) > 0].mean() if maskiert else l.mean()
    assert abs(l.item() - loss) < 1e-4
    soll = torch.autograd.grad(l, [*m.schichten.parameters(), m.p1, *m.kopie.parameters(), m.ein, m.w2, m.b2])
    dicht = torch.cat([s.flatten() for s in soll[:-3]])
    for ist, s in zip(g, (dicht, *soll[-3:])):
        assert s.norm() > 0 and (ist - s).norm() < 3e-3 * s.norm()


def test_bloecke_gleich_pytorch():
    """Blockschicht: gleiche Wahl, gleicher Loss, gleiche Ableitungen wie PyTorch, auch durch sie hindurch."""
    t = TokenTrainer(text(), 3, schichten=2, ctx=48, bloecke=(4, 5))
    m, start = t.modell, np.array([0, 100, 333, 1200, 2500])
    for q in (t.p, m.p1.data, m.w2.data, m.b2.data, m.bloecke.w.data):
        q += torch.randn_like(q) * 0.05
    m.bloecke.z1.normal_(); m.bloecke.z2.normal_(); m.bloecke.b1.normal_(); m.bloecke.b2.normal_()
    m = t.als_modell()
    g = [torch.empty_like(t.p), torch.empty_like(m.ein), torch.empty_like(m.w2), torch.empty_like(m.b2), torch.zeros_like(m.bloecke.w)]
    loss = t.schritt(start, 0.0, g=g)
    x = torch.from_numpy(np.stack([t.text.numpy()[s:s + 49] for s in start]).astype(np.int64))
    l = m.verluste(x[:, :-1], x[:, 1:]).mean()
    assert abs(l.item() - loss) < 1e-4
    with torch.no_grad():
        assert abs(m.verluste(x[:, :-1], x[:, 1:]).mean() - l) < 1e-4
    soll = torch.autograd.grad(l, [*m.schichten.parameters(), m.p1, *m.kopie.parameters(), m.ein, m.w2, m.b2, m.bloecke.w])
    dicht = torch.cat([s.flatten() for s in soll[:-4]])
    for ist, s in zip(g, (dicht, *soll[-4:])):
        assert s.norm() > 0 and (ist - s).norm() < 3e-3 * s.norm()


def test_bloecke_lernen():
    wort = np.random.default_rng(1).integers(0, ckern.K0 + ckern.GR * ckern.S, 25).astype(np.uint16)
    t, r = TokenTrainer(np.tile(wort, 100), 2, schichten=1, ctx=48, bloecke=(4, 4)), np.random.default_rng(0)
    vorher = t.modell.bloecke.w.data.clone()
    verlauf = [t.schritt(r.integers(0, 2400, 8), 3e-3, lr_blk=0.01, rate_z=0.1) for _ in range(80)]
    assert verlauf[-1] < 0.5 and (t.modell.bloecke.w.data != vorher).any()


def test_sammeln_gleich_pytorch():
    """Endzustände und ihre Ableitungen je Token, aus denen Blöcke ausgerechnet werden (netz/geloest.c)."""
    t = TokenTrainer(text(), 3, schichten=2, ctx=48)
    for q in (t.p, t.modell.p1.data, t.modell.w2.data, t.modell.b2.data):
        q += torch.randn_like(q) * 0.05
    m, start = t.als_modell(), np.array([0, 100, 333, 1200, 2500])
    n, s, g = torch.empty(240, ckern.D), torch.empty(240), torch.empty(240, ckern.D)
    loss = t.sammle(start, n, s, g)
    x = torch.from_numpy(np.stack([t.text.numpy()[q:q + 49] for q in start]).astype(np.int64))
    u, gesehen = torch.zeros(5, 48, ckern.D, requires_grad=True), []

    class Schub(torch.nn.Module):
        def forward(self, h):
            e = (h.square().mean(-1, keepdim=True) + 1e-5).sqrt()
            gesehen.append((h / e).detach())
            return h + e * u
    m.bloecke = Schub()
    l = m.verluste(x[:, :-1], x[:, 1:])
    assert abs(l.mean().item() - loss) < 1e-4
    soll, = torch.autograd.grad(l.sum(), u)
    assert (n - gesehen[0].view(-1, ckern.D)).abs().max() < 1e-3 and (g - soll.view(-1, ckern.D)).norm() < 3e-3 * soll.norm()


def test_sammeln_mit_bloecken():
    """Mit geltenden Blöcken: gleicher Loss wie PyTorch, und die Summe C ist die Ableitung des Loss nach den Matrizen."""
    from netz.geloest import Geloest
    t = TokenTrainer(text(), 3, schichten=1, ctx=48)
    for q in (t.p, t.modell.p1.data, t.modell.w2.data, t.modell.b2.data):
        q += torch.randn_like(q) * 0.05
    m, start, b = t.als_modell(), np.array([0, 100, 333, 1200, 2500]), Geloest(2, 3)
    b.z1.normal_(); b.z2.normal_(); b.b2.normal_()
    b.w = torch.randn(6, ckern.D, ckern.D) * 0.02
    n, s, g = torch.empty(240, ckern.D), torch.empty(240), torch.empty(240, ckern.D)
    loss = t.sammle(start, n, s, g, b.c())
    x, w, bl = torch.from_numpy(np.stack([t.text.numpy()[q:q + 49] for q in start]).astype(np.int64)), b.w.clone().requires_grad_(), b.blk

    class Schicht(torch.nn.Module):
        def forward(self, h):
            e = (h.square().mean(-1, keepdim=True) + 1e-5).sqrt()
            v = (h / e).reshape(-1, ckern.D)
            ab, liste = b.teile_ein(v.detach().contiguous())
            wer = torch.empty(len(v), dtype=torch.long)
            for i in range(6):
                wer[liste[ab[i]:ab[i + 1]].long()] = i
            return h + e * torch.einsum("nod,nd->no", w[wer], v).view_as(h)
    m.bloecke = Schicht()
    l = m.verluste(x[:, :-1], x[:, 1:])
    assert abs(l.mean().item() - loss) < 1e-4
    soll, = torch.autograd.grad(l.sum(), w)
    assert (b.C - soll).norm() < 3e-3 * soll.norm() and b.anzahl.sum() == 240
    m.bloecke = b
    with torch.no_grad():
        assert abs(m.verluste(x[:, :-1], x[:, 1:]).mean().item() - loss) < 1e-4


def test_verteilung():
    m = TokenTrainer(text(), schichten=1, ctx=48).als_modell()
    for q in (m.p1, m.w2, m.b2):
        q.data += torch.randn_like(q) * 0.1
    x = torch.from_numpy(text(30).astype(np.int64))[None]
    with torch.no_grad():
        l = m.verluste(x[:, :-1], x[:, 1:])[0]
        for t in (1, 5, 29):
            v = m.verteilung(x[:, :t])[0]
            assert abs(v.sum() - 1) < 1e-4 and abs(-v[x[0, t]].log() - l[t - 1]) < 1e-3


@pytest.mark.parametrize("muon", [0.0, 0.02])
def test_lernt(muon):
    wort = np.random.default_rng(1).integers(0, ckern.K0 + ckern.GR * ckern.S, 25).astype(np.uint16)
    t, r = TokenTrainer(np.tile(wort, 100), 2, schichten=2, ctx=48), np.random.default_rng(0)
    verlauf = [t.schritt(r.integers(0, 2400, 8), 3e-3, lr_muon=muon) for _ in range(80)]
    assert verlauf[0] > 6 and verlauf[-1] < 0.5


def test_muon_richtet_aus():
    """Ein Muon-Schritt ändert jede Matrix in alle Richtungen etwa gleich stark, egal welche Seite länger ist."""
    t = TokenTrainer(text(), 2, schichten=1, ctx=48)
    t.p += torch.randn_like(t.p) * 0.02
    vorher = t.p.clone()
    t.schritt(np.arange(8) * 300, 0.0, lr_muon=0.01)
    d = (t.p - vorher) / 0.01
    a, n = C.att_groesse(), ckern.BREITE
    for m in (d[a - 32 * ckern.D - 64 * ckern.D:a - 32 * ckern.D].view(64, ckern.D), d[a:a + n * ckern.D].view(n, ckern.D)):
        s = torch.linalg.svdvals(m)[: min(m.shape) // 2]
        assert 0.5 < s.min() and s.max() < 1.4


def test_folgen_lernen_wie_pytorch():
    """Kurzer Blick: gleicher Loss wie PyTorch, und jede Zeile lernt aus der Ableitung am Eingang (Nachbau der Regel in folgen.c)."""
    n, bits, start, ctx = 3, 10, np.array([0, 100, 333]), 48
    t = TokenTrainer(text(), 3, schichten=1, ctx=ctx, folgen=(n, bits))
    for q in (t.p, t.modell.p1.data, t.modell.w2.data, t.modell.folgen.data):
        q += torch.randn_like(q) * 0.05
    m = t.als_modell()
    x = torch.from_numpy(np.stack([t.text.numpy()[s:s + ctx + 1] for s in start]).astype(np.int64))
    e = m.eingang(x[:, :-1]).detach().requires_grad_()
    m.eingang = lambda _: e
    l = m.verluste(x[:, :-1], x[:, 1:]).mean()
    g, = torch.autograd.grad(l, e)
    soll, v = m.folgen.data.clone(), torch.zeros(n << bits)
    f = zeilen(x[:, :-1], n, bits).view(-1, n)
    for k in range(n):
        for i, gi in enumerate(g.view(-1, ckern.D)):
            z = (k << bits) + int(f[i, k])
            v[z] += gi.square().mean()
            soll[z] -= 0.1 * gi / v[z].sqrt()
    assert abs(t.schritt(start, 0.0, lr_fol=0.1) - l.item()) < 1e-4
    assert (m.folgen.data - soll).abs().max() < 2e-3 and (soll - m.folgen.data).norm() < 1e-2 * 0.1 * len(f) ** 0.5 * ckern.D**0.5


def test_wald_gleich_pytorch():
    """Keimzentren: Trainingsschritt und Modell wählen gleich, gleicher Loss, und die Ableitung am Ausgang der Blöcke ist die von PyTorch."""
    from modell import Wald
    D = ckern.D
    t = TokenTrainer(text(), 3, schichten=2, ctx=48)
    for q in (t.p, t.modell.p1.data, t.modell.w2.data, t.modell.b2.data):
        q += torch.randn_like(q) * 0.05
    m, start = t.als_modell(), np.array([0, 100, 333, 1200, 2500])
    x = torch.from_numpy(np.stack([t.text.numpy()[s:s + 49] for s in start]).astype(np.int64))
    w = Wald(["n0", "n2", "v0>1", "v1"], [(3, 3), (2, 4), (3, 2), (2, 2)], m.ein.detach(), top=2)
    with torch.no_grad():
        n = m.zustand(x[:, :-1]).reshape(-1, D).contiguous()
        for j, b in enumerate(w.baeume):
            q = w.groesse(j, n, x[:, :-1].reshape(-1)).contiguous()
            b.ordne(q, 0); b.fertig(); w.richte(j, q)
            b.w.normal_(std=0.02); b.halb()
    N = 5 * 48
    kn, ky, kg, kw = torch.empty(N, D), torch.empty(N, D), torch.empty(N, D), torch.empty(4, 2, N, dtype=torch.int32)
    kp = torch.empty(kw.shape)
    loss = t.sammle(start, kn, ky, kg, keim=w.c(kw, kp))
    with torch.no_grad():
        gleich = (w(kn.view(5, 48, D), x[:, :-1]).reshape(-1, D) - ky).abs().amax(-1) < 1e-2
        assert gleich.float().mean() > 0.97                                             # an der Grenze zwischen zwei Blöcken entscheidet die letzte Stelle
        for j in range(4):
            a, b = w.wahl(j, kn.view(5, 48, D), x[:, :-1])
            assert (a == kw[j]).all() and torch.allclose(b, kp[j])
        assert ((kn - n).norm(dim=-1) / n.norm(dim=-1)).median() < 1e-2                  # der Kern rechnet dabei in halber Genauigkeit. Selten liest seine Attention deshalb ein anderes Fach, dann weicht der Zustand weiter ab
    y = ky.clone().view(5, 48, D).requires_grad_()
    m.bloecke = None; m.zustand = lambda _: y / (y.square().mean(-1, keepdim=True) + 1e-5).sqrt()
    verluste = m.verluste(x[:, :-1], x[:, 1:])
    assert abs(verluste.mean() - loss) < 1e-3
    soll = torch.autograd.grad(verluste.sum(), y)[0].reshape(-1, D)
    assert soll.norm() > 0 and (kg - soll).norm() < 1e-2 * soll.norm()


def test_kern_lernt_mit_wald():
    """Keimzentren am lernenden Kern: Ableitungen der dichten Gewichte und der Token-Vektoren wie in PyTorch, wenn die Blöcke dort als feste Verschiebung zählen."""
    from modell import Wald
    D = ckern.D
    t = TokenTrainer(text(), 3, schichten=2, ctx=48)
    for q in (t.p, t.modell.p1.data, t.modell.w2.data, t.modell.b2.data):
        q += torch.randn_like(q) * 0.05
    m, start = t.als_modell(), np.array([0, 100, 333, 1200, 2500])
    x = torch.from_numpy(np.stack([t.text.numpy()[s:s + 49] for s in start]).astype(np.int64))
    w = Wald(["n0", "v1"], [(3, 3), (2, 4)], m.ein.detach())
    with torch.no_grad():
        n = m.zustand(x[:, :-1]).reshape(-1, D).contiguous()
        for j, b in enumerate(w.baeume):
            q = w.groesse(j, n, x[:, :-1].reshape(-1)).contiguous()
            b.ordne(q, 0); b.fertig(); w.richte(j, q)
            b.w.normal_(std=0.02); b.halb()
    N = 5 * 48
    kn, ky, kg, kw = torch.empty(N, D), torch.empty(N, D), torch.empty(N, D), torch.empty(2, 1, N, dtype=torch.int32)
    kp, g = torch.empty(kw.shape), [torch.zeros_like(q) for q in (t.p, m.ein, m.w2, m.b2)]
    loss = t.schritt(start, 0.0, g=g, sammeln=(kn, ky, kg), keim=w.c(kw, kp))
    roh, z = m.zustand, (ky - kn).view(5, 48, D)
    def zustand(x):
        h = roh(x) + z
        return h / (h.square().mean(-1, keepdim=True) + 1e-5).sqrt()
    m.zustand = zustand
    for q in m.parameters():
        q.requires_grad_(True)
    l = m.verluste(x[:, :-1], x[:, 1:]).mean()
    l.backward()
    assert abs(float(l) - loss) < 1e-4 and z.norm() > 1
    soll = [torch.cat([q.grad.flatten() for q in (*m.schichten.parameters(), m.p1, *m.kopie.parameters())]), m.ein.grad, m.w2.grad, m.b2.grad]
    for a, b in zip(g, soll):
        assert b.norm() > 0 and (a - b).norm() < 1e-2 * b.norm()


def test_wald_sieht_keine_zukunft():
    """Ändert sich ein Token, bleiben alle Ausgänge der Blöcke davor gleich."""
    from modell import Wald
    D = ckern.D
    t = TokenTrainer(text(), 1, schichten=2, ctx=64)
    t.p += torch.randn_like(t.p) * 0.05
    m = t.als_modell()
    w = Wald(["n0", "n1", "v0>1", "v1"], [(3, 3)] * 4, m.ein.detach(), top=2)
    x = torch.from_numpy(t.text.numpy()[:8 * 64].astype(np.int64)).view(8, 64)
    with torch.no_grad():
        n = m.zustand(x).reshape(-1, D).contiguous()
        for j, b in enumerate(w.baeume):
            q = w.groesse(j, n, x.reshape(-1)).contiguous()
            b.ordne(q, 0); b.fertig(); w.richte(j, q)
            b.w.normal_(std=0.05); b.halb()
        m.bloecke = w
        a, z = m.zustand(x), x.clone()
        z[:, 40] = (z[:, 40] + 7) % 200
        c = m.zustand(z)
    assert torch.equal(a[:, :40], c[:, :40]) and (a[:, 40:] - c[:, 40:]).abs().max() > 0.1


def test_wuerfeln():
    """Gegenprobe: Jedes Token kommt in irgendeinen Block, gleichmäßig verteilt und jedes Mal neu, im Trainingsschritt wie beim Messen. Sonst rechnet alles wie immer."""
    from modell import Wald
    D = ckern.D
    t = TokenTrainer(text(), 3, schichten=1, ctx=48)
    start = np.array([0, 100, 333, 1200, 2500] * 20)
    x, N = torch.from_numpy(np.stack([t.text.numpy()[s:s + 48] for s in start]).astype(np.int64)), 100 * 48
    w = Wald(["n0", "v1"], [(3, 3), (2, 4)], t.modell.ein.detach())
    with torch.no_grad():
        n = t.modell.zustand(x).reshape(-1, D).contiguous()
        for j, b in enumerate(w.baeume):
            q = w.groesse(j, n, x.reshape(-1)).contiguous()
            b.ordne(q, 0); b.fertig(); w.richte(j, q)
            b.w.normal_(std=0.02); b.halb(); b.wuerfel = 1
    kn, ky, kg = (torch.empty(N, D) for _ in range(3))
    a, b, p = torch.empty(2, 1, N, dtype=torch.int32), torch.empty(2, 1, N, dtype=torch.int32), torch.empty(2, 1, N)
    t.sammle(start, kn, ky, kg, keim=w.c(a, p)); t.sammle(start, kn, ky, kg, keim=w.c(b, p))
    for j, E in ((0, 9), (1, 8)):
        for q in (a[j, 0], b[j, 0], w.wahl(j, kn.view(100, 48, D), x)[0][0]):
            z = torch.bincount(q.long(), minlength=E)
            assert len(z) == E and z.min() > 0.8 * N / E and z.max() < 1.2 * N / E
        assert 0.5 / E < (a[j] == b[j]).float().mean() < 2 / E and (p == 1).all()
    y = kn.clone()
    for j, k in enumerate(w.baeume):
        k.dazu(kn, b[j], p[j], y, 48, w.arten[j][2])
    assert (y - ky).abs().median() < 1e-3


def test_brueten_gleich_pytorch():
    """Brutreaktor im Trainingsschritt: gleicher Loss wie PyTorch mit denselben Blöcken (mehrere Bäume, alle Merkmale), und die Fehler sind die Ableitung nach ihrem Ausgang."""
    from attention.merkmale import ARTEN, tafel
    from modell import Brutwald
    from netz.reaktor import Reaktor
    t = TokenTrainer(text(), 3, schichten=2, ctx=48)
    for q in (t.p, t.modell.p1.data, t.modell.w2.data, t.modell.b2.data):
        q += torch.randn_like(q) * 0.05
    m, start, r = t.als_modell(), np.array([0, 100, 333, 1200, 2500]), [Reaktor(*b, stufen=[dict(erste=1e9)] * 3, cap=1000) for b in ((2, 3), (2, 2, 2), (3, 2), (2, 2), (2, 2))]
    for x in r:
        for q in (*x.baum(), x.t[1]["w"]):
            q.normal_(0, 0.02)
        x.t[1]["nw"][:] = 1                                        # Obergruppen gelten als gereift
        x.bereit()
    n, y, g = (torch.empty(240, ckern.D) for _ in range(3))
    w = Brutwald([(a, b, q) for a, b, q in zip(ARTEN, ARTEN[1:] + ARTEN[:1], r)], tafel(m.ein.data, torch.ones(len(m.ein))))
    loss = t.brueten(start, n, y, g, w)
    x = torch.from_numpy(np.stack([t.text.numpy()[q:q + 49] for q in start]).astype(np.int64))
    m.bloecke = w
    with torch.no_grad():
        assert abs(m.verluste(x[:, :-1], x[:, 1:]).mean().item() - loss) < 1e-2                # der Kern rechnet im Trainingsschritt in halber Genauigkeit, an der Grenze zwischen zwei Blöcken fällt die Wahl dann manchmal anders aus
    u = y.clone().view(5, 48, ckern.D).requires_grad_()
    m.bloecke, m.zustand = None, lambda _: u / (u.square().mean(-1, keepdim=True) + 1e-5).sqrt()
    v = m.verluste(x[:, :-1], x[:, 1:])
    assert abs(v.mean().item() - loss) < 1e-4                                                  # derselbe Ausgang der Blöcke: genau gleich
    soll, = torch.autograd.grad(v.sum(), u)
    assert (g - soll.view(-1, ckern.D)).norm() < 1e-2 * soll.norm() and all(int(q.voll.sum()) == 240 for q in r)


def test_brutwald_als_wald():
    """Umgewandelt rechnet der Brutwald dasselbe wie vorher: im Modell, im Trainingsschritt, gespeichert und geladen. Auch Blöcke, die nie reif wurden."""
    from attention.merkmale import tafel
    from modell import Brutwald, Wald
    from netz.reaktor import Reaktor
    D, r = ckern.D, np.random.default_rng(0)
    t = TokenTrainer(text(), 3, schichten=2, ctx=48)
    for q in (t.p, t.modell.p1.data, t.modell.w2.data, t.modell.b2.data):
        q += torch.randn_like(q) * 0.05
    m, taf = t.als_modell(), tafel(t.modell.ein.data, torch.ones(len(t.modell.ein)))
    arten = [("zustand", "zustand"), ("paar", "vor"), ("paar", "zustand"), ("zustand", "vor")]
    w = Brutwald([(a, b, Reaktor(5, 6, stufen=[dict(erste=64.0, k=50.0)] * 3, cap=32)) for a, b in arten], taf)
    n, y, g = (torch.empty(40 * 48, D) for _ in range(3))
    for j, (_, _, x) in enumerate(w.baeume):
        for q in (x.t[0], x.t[2]):
            q["mz"].normal_(); q["mb"].normal_(0, 0.1)
        if j % 2 == 0:
            x.q[:] = torch.eye(D) + 0.1 * (lambda a: a @ a.T / D)(torch.randn(D, D))
        for q in (x.t[0], x.t[2]):
            q["z"][:] = q["mz"] @ x.q; q["b"][:] = q["mb"] - 0.5 * (q["mz"] * q["z"]).sum(1)
        x.bereit()
    for _ in range(4):
        t.brueten(r.integers(0, len(t.text) - 50, 40), n, y, g, w)
    for _, _, x in w.baeume:                                       # ein paar Blöcke bleiben für immer unreif
        x.schluss()
    assert all(0 < int((x.t[2]["nw"] > x.t[2]["nc"]).sum()) for _, _, x in w.baeume) and any((x.t[2]["nw"] == 0).any() for _, _, x in w.baeume)
    start = np.array([0, 100, 333, 1200, 2500])
    x = torch.from_numpy(np.stack([t.text.numpy()[s:s + 48] for s in start]).astype(np.int64))
    with torch.no_grad():
        h = m.zustand(x)
        alt, gr = w(h, x), w.gewichte()[0]
        alt = alt / (alt.square().mean(-1, keepdim=True) + 1e-5).sqrt()
        neu = w.als_wald()
        assert not w.baeume and gr - neu.gewichte()[0] == 4 * 5 * D * D                         # die Matrizen der Obergruppen braucht nur noch das Lernen
        nah = lambda a, b: ((a - b).norm(dim=-1) < 2e-2 * b.norm(dim=-1)).float().mean() > 0.98                            # an der Grenze zwischen zwei Blöcken entscheidet die letzte Stelle
        norm = lambda a: a / (a.square().mean(-1, keepdim=True) + 1e-5).sqrt()
        assert (alt - norm(h)).norm() > 0.05 * alt.norm() and nah(norm(neu(h, x)), alt)
        assert nah(norm(neu(h, x))[:, :1], alt[:, :1])                                          # erste Stelle: Bäume, die mit dem Zustand davor rechnen, schweigen
        kn, ky, kg, kw = torch.empty(240, D), torch.empty(240, D), torch.empty(240, D), torch.empty(4, 1, 240, dtype=torch.int32)
        t.sammle(start, kn, ky, kg, keim=neu.c(kw, torch.empty(kw.shape)))
        assert nah(norm(ky).view(5, 48, D), alt)
        m.bloecke = Wald.aus(neu.fest())
        assert torch.equal(m.bloecke(h, x), neu(h, x))
    s = [b.lernstand() for b in neu.baeume]
    assert all(torch.allclose(q["A"], q["A"].transpose(1, 2)) and q["na"].sum() > 0 for q in s)


def test_mitte_aendert_das_modell_nicht():
    """Der gemeinsame Teil aller Zeilen der Stufe 1 fällt beim Laden weg, der Loss bleibt gleich."""
    m = TokenTrainer(text(), 1, schichten=1, ctx=64).modell
    k = m.p1.numel() // (ckern.D + 1)
    m.p1.data += torch.randn_like(m.p1) * 0.05
    m.p1.data[: k * ckern.D].view(k, ckern.D).add_(5 * torch.randn(ckern.D))
    x = torch.from_numpy(text()[:4 * 65].astype(np.int64)).view(4, 65)
    with torch.no_grad():
        a = m.verluste(x[:, :-1], x[:, 1:]).mean()
        t = TokenTrainer(text(), 1, schichten=1, ctx=64, gelernt=m.state_dict())
        b = t.als_modell().verluste(x[:, :-1], x[:, 1:]).mean()
    assert abs(a - b) < 1e-3 and t.modell.p1.data[: k * ckern.D].view(k, ckern.D).mean(0).abs().max() < 1e-4
