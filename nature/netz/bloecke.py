"""NETZ, Blockschicht (bloecke.c) in PyTorch: Startwerte, Auswerten und Prüfen. Trainiert wird in C (training/schritt_token.c)."""
import ctypes

import torch
import torch.nn as nn

from ckern import D, lade, ptr, zahlen

C = lade(__file__, "bloecke")
BH = C.blk_neuronen()


class Blk(ctypes.Structure):                                       # wie in bloecke.h
    _fields_ = [("E1", ctypes.c_long), ("E2", ctypes.c_long)] + [(n, ctypes.c_void_p) for n in ("z1", "b1", "z2", "b2", "w", "v")]


class Bloecke(nn.Module):
    def __init__(self, e1, e2):
        super().__init__()
        self.e1, self.e2, E = e1, e2, e1 * e2
        self.gezaehlt = torch.zeros(E, dtype=torch.long)            # beim Auswerten: wie oft jeder Block dran war
        w = torch.empty(E, 2, BH, D)
        w[:, 0].normal_(std=D**-0.5); w[:, 1].zero_()               # am Anfang ändert die Schicht nichts
        self.w = nn.Parameter(w)
        for n, f in (("z1", (e1, D)), ("b1", (e1,)), ("z2", (E, D)), ("b2", (E,)), ("v", (E, 2 * BH))):
            self.register_buffer(n, torch.zeros(f))

    def gewichte(self):
        """Feste Gewichte (Blöcke und Zentren) und wie viele davon ein Token benutzt."""
        return self.w.numel() + self.z1.numel() + self.z2.numel(), 2 * BH * D + (self.e1 + self.e2) * D

    def auslastung(self):
        """Anteil der Blöcke, die je etwas gelernt haben, und beim Auswerten: Anteil benutzter und wirksame Zahl (exp der Entropie, gleichmäßig = alle)."""
        p = self.gezaehlt[self.gezaehlt > 0].double() / self.gezaehlt.sum().clamp(min=1)
        return dict(gelernt=float((self.v.sum(-1) > 0).double().mean()), benutzt=float((self.gezaehlt > 0).double().mean()), wirksam=float((-(p * p.log()).sum()).exp()))

    def c(self):
        return Blk(self.e1, self.e2, *(t.data_ptr() for t in (self.z1, self.b1, self.z2, self.b2, self.w.data, self.v)))

    def waehle(self, n):
        """Block jedes Zustands n (N, D)."""
        g = (n @ self.z1.T + self.b1 - self.z1.square().sum(-1) / 2).argmax(-1)
        z, b = self.z2.view(self.e1, self.e2, D), (self.b2 - self.z2.square().sum(-1) / 2).view(self.e1, self.e2)
        return g * self.e2 + (torch.einsum("nd,ned->ne", n, z[g]) + b[g]).argmax(-1)

    def forward(self, x):
        n = x / (x.square().mean(-1, keepdim=True) + 1e-5).sqrt()
        if not torch.is_grad_enabled():
            return self.schnell(x, n)
        f, y = n.flatten(0, -2), []
        e = self.waehle(f.detach())
        w = self.w[e]
        h = torch.einsum("nd,nhd->nh", f, w[:, 0]).relu()
        return x + torch.einsum("nh,nhd->nd", h, w[:, 1]).view_as(x)

    def schnell(self, x, n):
        n, aus, (N, P, E) = n.reshape(-1, D).contiguous(), x.reshape(-1, D).clone(), (x.numel() // D, torch.get_num_threads(), self.e1 * self.e2)
        wer, liste, ab, h, k = torch.empty(N, dtype=torch.int32), torch.empty(N, dtype=torch.int32), torch.empty(E + 1, dtype=torch.int32), torch.empty(N, BH), self.c()
        C.blk_waehle(*zahlen(P, N), ptr(n), ctypes.byref(k), ptr(wer))
        C.blk_sortiere(*zahlen(N), ptr(wer), *zahlen(E), ptr(ab), ptr(liste))
        self.gezaehlt += torch.bincount(wer, minlength=E)
        C.blk_vor(*zahlen(P, E), ptr(n), ctypes.c_void_p(k.w), *map(ptr, (ab, liste, aus, h)))
        return aus.view_as(x)
