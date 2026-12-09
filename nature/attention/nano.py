"""Bindet nano.c ein. Eingang x (B, T, D), Ausgang x + Attention(norm(x)). Alle Parameter in einem Vektor."""
import ctypes
import math

import torch
import torch.nn as nn

from ckern import D, lade, ptr, stuecke, zahlen

C = lade(__file__, "nano")
C.att_platz.restype = ctypes.c_long
G, J, EIGEN, Q, W = D // 16, 12, 4, 16, 32
AUFBAU = [("key", D), ("kb", G), ("ga", D), ("gb", D), ("os", D), ("aw", 96), ("ab", J), ("bias", EIGEN + J), ("lam", 1),
          ("qkv", (2 * Q + W) * D), ("aus", W * D)]


class Kern(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, p, decay):
        B, T, d = x.shape
        x, o, platz = x.contiguous(), torch.empty(B, T, d), torch.empty(B, C.att_platz(*zahlen(T)))
        C.att_vor(*zahlen(stuecke(B), B, T), *map(ptr, (x, p, decay, o, platz)))
        ctx.save_for_backward(p, decay, platz)
        return o

    @staticmethod
    def backward(ctx, g):
        B, T, d = g.shape
        g, gx, gp = g.contiguous(), torch.empty(B, T, d), torch.zeros(stuecke(B), ctx.saved_tensors[0].numel())
        C.att_rueck(*zahlen(stuecke(B), B, T), *map(ptr, (*ctx.saved_tensors, g, gx, gp)))
        return gx, gp.sum(0) if len(gp) > 1 else gp[0], None


class NanoAttention(nn.Module):
    def __init__(self):
        super().__init__()
        q = torch.randn(Q * D) * D ** -0.5
        start = {"key": torch.zeros(D), "kb": torch.zeros(G), "ga": torch.zeros(D), "gb": torch.zeros(D), "os": torch.ones(D) * 0.5,
                 "aw": torch.randn(96), "ab": torch.zeros(J),
                 "bias": torch.full((EIGEN + J,), -6.0), "lam": torch.tensor([0.5]),          # eigenes Fach startet bei 0, Nachbarn bei -1
                 "qkv": torch.cat([q, q, torch.randn(W * D) * D ** -0.5]),                # Q = K am Anfang: gleiche Zustände finden sich
                 "aus": torch.randn(W * D) * 0.05}
        self.p = nn.Parameter(torch.cat([start[k] for k, _ in AUFBAU]))
        assert self.p.numel() == C.att_groesse()
        self.register_buffer("decay", torch.exp(-torch.logspace(0, math.log10(0.002), G)))

    def forward(self, x):
        return Kern.apply(x, self.p, self.decay)
