"""Kopierblick in PyTorch, zum Auswerten und als Vergleich für kopie.c. Gelernt wird in C."""
import torch
import torch.nn as nn

from ckern import D

KD, DB = 32, 24


class Kopierblick(nn.Module):
    def __init__(self):
        super().__init__()
        q = torch.randn(KD * D) * D ** -0.5                      # Q = Schlüssel des Zustands davor: gleiche Lagen finden sich von Anfang an
        self.p = nn.Parameter(torch.cat([q, q, torch.randn(KD * D) * 0.02, torch.zeros(D), torch.zeros(DB), torch.tensor([7.0])]))

    def forward(self, n, nur_letzte=False):
        """n: normierte Zustände (B, T, D). Gibt das Gewicht von "nichts kopieren" (B, T) und die Gewichte aller Stellen (B, T, T) zurück."""
        T = n.shape[1]
        q, ka, kb, w0, dist, b0 = self.p.split([KD * D, KD * D, KD * D, D, DB, 1])
        k = n @ kb.view(KD, D).T + torch.cat([torch.zeros_like(n[:, :1]), n[:, :-1]], 1) @ ka.view(KD, D).T
        t = torch.arange(T)[-1:] if nur_letzte else torch.arange(T)
        m = n[:, t]
        ab = t[:, None] - torch.arange(T)
        fach = (2 * (ab.clamp(min=0) + 1.0).log2() + 1e-4).long().clamp(max=DB - 1)
        s = (m @ q.view(KD, D).T) @ k.mT * KD ** -0.5 + dist[fach]
        a = torch.cat([(m @ w0 + b0)[..., None], s.masked_fill(ab < 0, -1e9)], -1).softmax(-1)
        return a[..., 0], a[..., 1:]
