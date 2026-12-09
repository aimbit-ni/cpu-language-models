"""Merkmale des Kontexts: gleiche Werte wie ein einfacher Nachbau, und kein Blick in die Zukunft."""
import torch

from attention.merkmale import ARTEN, merkmal, tafel
from ckern import D


def test_merkmale():
    r = torch.Generator().manual_seed(0)
    tok, n, ein = torch.randint(0, 50, (3, 20), generator=r), torch.randn(60, D, generator=r), torch.randn(50, D, generator=r)
    taf, z = tafel(ein, torch.rand(50, generator=r) + 0.1), n.view(3, 20, D)
    null = lambda a, v: torch.cat([torch.zeros_like(a[:, :v]), a[:, :a.shape[1] - v]], 1)
    e = taf[tok]
    paar, drei = torch.cat([e[..., :64], null(e, 1)[..., :64]], -1), torch.cat([e[..., :56], null(e, 1)[..., :40], null(e, 2)[..., :32]], -1)
    paar[..., -1] = drei[..., -1] = 1
    lang = torch.stack([sum(0.97 ** (t - i) * z[:, i] for i in range(t + 1)) for t in range(20)], 1)
    soll = dict(zustand=z, paar=paar, drei=drei, lang=lang / lang.square().mean(-1, keepdim=True).sqrt(), vor=null(z, 1), token=e, token1=torch.cat([e[:, :1], e[:, :-1]], 1), vor2=null(z, 2))
    for a in ARTEN:
        ist = merkmal(a, tok, taf, n).view(3, 20, D)
        if a == "zufall":
            assert (ist.abs() == 1).all() and ist.mean().abs() < 0.05 and (ist.view(-1, D) @ ist.view(-1, D).T / D - torch.eye(60)).abs().max() < 0.6
        else:
            assert (ist - soll[a]).abs().max() < (2e-2 if a == "lang" else 1e-5), a
        tok2, n2 = tok.clone(), n.clone()
        tok2[:, 11:], n2.view(3, 20, D)[:, 11:] = 7, 0.3
        assert (merkmal(a, tok2, taf, n2).view(3, 20, D)[:, :11] == ist[:, :11]).all()
