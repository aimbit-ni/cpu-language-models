"""Bindet nano.c (kleines MLP) und ausgabe.c (Loss) ein. Alle Parameter je Baustein in einem Vektor."""
import ctypes

import torch
import torch.nn as nn
import torch.nn.functional as F

from ckern import D, lade, ptr, stuecke, zahlen

C, A = lade(__file__, "nano"), lade(__file__, "ausgabe")
A.aus_schritt.restype = ctypes.c_float
H = C.netz_breite()


def summe(gp):
    return gp.sum(0) if len(gp) > 1 else gp[0]


class NetzKern(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, p):
        B, T, d = x.shape
        x, o, n, s, h = x.contiguous(), torch.empty(B, T, d), torch.empty(B, T, d), torch.empty(B, T), torch.empty(B, T, H)
        C.netz_vor(*zahlen(stuecke(B), B, T), *map(ptr, (x, p, o, n, s, h)))
        ctx.save_for_backward(p, n, s, h)
        return o

    @staticmethod
    def backward(ctx, g):
        B, T, d = g.shape
        g, gx, gp = g.contiguous(), torch.empty(B, T, d), torch.zeros(stuecke(B), ctx.saved_tensors[0].numel())
        C.netz_rueck(*zahlen(stuecke(B), B, T), *map(ptr, (*ctx.saved_tensors, g, gx, gp)))
        return gx, summe(gp)


class AusgabeKern(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, p, y):
        B, T, d = x.shape
        x, gx, gp = x.contiguous(), torch.empty(B, T, d), torch.zeros(stuecke(B), p.numel())
        loss = A.aus_schritt(*zahlen(stuecke(B), B, T), *map(ptr, (x, y, p, gx, gp)), ctypes.c_float(1 / (B * T)))
        ctx.save_for_backward(gx, summe(gp))
        return torch.tensor(loss)

    @staticmethod
    def backward(ctx, g):
        gx, gp = ctx.saved_tensors
        return gx * g, gp * g, None


class NanoNetz(nn.Module):
    def __init__(self):
        super().__init__()
        self.p = nn.Parameter(torch.cat([torch.randn(H * D) * D ** -0.5, torch.zeros(H), torch.randn(H * D) * 0.02]))
        assert self.p.numel() == C.netz_groesse()

    def forward(self, x):
        return NetzKern.apply(x, self.p)


class NanoAusgabe(nn.Module):
    def __init__(self):
        super().__init__()
        self.p = nn.Parameter(torch.zeros(A.aus_groesse()))

    def loss(self, x, y):
        """y: (B, T) uint8"""
        return AusgabeKern.apply(x, self.p, y.contiguous())

    def forward(self, x):
        """Log-Wahrscheinlichkeiten aller 256 Bytes, nur zum Auswerten."""
        n = x / (x.square().mean(-1, keepdim=True) + 1e-5).sqrt()
        w, b = self.p.split([256 * D, 256])
        return F.log_softmax(n @ w.view(256, D).T + b, -1)
