"""NETZ, ausgerechnete Blöcke (geloest.c): Summen sammeln, Gewichte ausrechnen, anwenden. Die Ableitungen liefert das Training."""
import ctypes

import torch
import torch.nn as nn

from ckern import D, lade, ptr, zahlen
from netz.bloecke import Blk

C = lade(__file__, "geloest", "netz/bloecke.c")
C.gel_loese.restype = ctypes.c_long


class Gel(ctypes.Structure):                                       # wie in geloest.h
    _fields_ = [("wahl", Blk)] + [(n, ctypes.c_void_p) for n in ("w", "A", "C", "anzahl")]


class Geloest(nn.Module):
    """Baum mit e1 groben und e1 * e2 feinen Gruppen. Feste Gewichte: eine Matrix D x D je feiner Gruppe (dazu die Zentren der Wahl)."""

    def __init__(self, e1, e2):
        super().__init__()
        self.e1, self.e2, self.E, self.w, self.F, self.N = e1, e2, e1 * e2, None, torch.zeros(D, D, dtype=torch.double), 0
        self.z1, self.b1, self.z2, self.b2 = torch.zeros(e1, D), torch.zeros(e1), torch.zeros(self.E, D), torch.zeros(self.E)
        self.A, self.C, self.anzahl = torch.zeros(self.E, D, D), torch.zeros(self.E, D, D), torch.zeros(self.E, dtype=torch.int64)
        self.blk = Blk(e1, e2, *(t.data_ptr() for t in (self.z1, self.b1, self.z2, self.b2)), None, None)

    def c(self):
        """Für den Trainingsschritt. Danach füllt er A, C und anzahl dieser Runde, w muss gesetzt sein."""
        return Gel(self.blk, *(t.data_ptr() for t in (self.w, self.A, self.C, self.anzahl)))

    def runde(self, k, daempfung=1.0, rund=0.0, kraft=0.25):
        """Schließt eine Runde ab: rechnet aus den Fehlern C dieser Runde (gemessen mit den geltenden w) und allen bisherigen Zuständen A eine Änderung aus und wendet sie an."""
        w, self.w = self.w, None
        schlecht = self.loese(k, daempfung, rund)
        self.w = w.add_(self.w, alpha=kraft)
        self.C.zero_()
        return schlecht

    def gewichte(self):
        return self.E * D * D + (self.e1 + self.E) * D, D * D + (self.e1 + self.e2) * D

    def teile_ein(self, n):
        """Anfang und Reihenfolge der Tokens je Block."""
        N, P = len(n), torch.get_num_threads()
        wer, liste, ab = torch.empty(N, dtype=torch.int32), torch.empty(N, dtype=torch.int32), torch.empty(self.E + 1, dtype=torch.int32)
        C.blk_waehle(*zahlen(P, N), ptr(n), ctypes.byref(self.blk), ptr(wer))
        C.blk_sortiere(*zahlen(N), ptr(wer), *zahlen(self.E), ptr(ab), ptr(liste))
        return ab, liste

    def ordne(self, n, schritt):
        """Ein Schritt k-means für die Wahl."""
        if schritt == 0:
            C.blk_anfang(*zahlen(len(n)), ptr(n), ctypes.byref(self.blk))
        ab, liste = self.teile_ein(n)
        C.blk_folge(*zahlen(torch.get_num_threads()), ptr(n), ctypes.byref(self.blk), ptr(ab), ptr(liste), ctypes.c_float(max(0.05, 1 / (schritt + 1))), ctypes.c_float(0.003))

    def sammle(self, n, g):
        """n: Zustände (N, D), g: Ableitung des Loss jedes Tokens danach."""
        ab, liste = self.teile_ein(n)
        C.gel_sammle(*zahlen(torch.get_num_threads(), self.E), *map(ptr, (n, g, ab, liste, self.A, self.C, self.anzahl)))
        self.F += (g.T @ g).double()
        self.N += len(n)

    def loese(self, k, daempfung=0.01, rund=0.0):
        """Rechnet die Gewichte aus, von der Wurzel über die groben zu den feinen Gruppen. k: gedachte Tokens für die Obergruppe. rund: 0 = die gedachten Tokens sehen aus wie die der Obergruppe,
        1 = sie streuen in alle Richtungen gleich. Dann lernt der Block vor allem dort, wo seine Zustände wirklich verschieden sind."""
        F = self.F / self.N
        hinv = torch.linalg.inv(F + daempfung * F.trace() / D * torch.eye(D, dtype=torch.double)).float().contiguous()
        A1, C1, n1 = self.A.view(self.e1, self.e2, D, D).sum(1), self.C.view(self.e1, self.e2, D, D).sum(1), self.anzahl.view(self.e1, self.e2).sum(1)
        A0, C0, n0 = A1.sum(0, keepdim=True), C1.sum(0, keepdim=True), n1.sum(0, keepdim=True)
        oben, mittel, schlecht = torch.zeros(1, D, D), torch.eye(D)[None].contiguous(), 0
        for A, c, n, kinder in ((A0, C0, n0, 1), (A1, C1, n1, self.e1), (self.A, self.C, self.anzahl, self.e2)):
            w = torch.empty_like(A)
            schlecht += C.gel_loese(*zahlen(torch.get_num_threads(), len(A), kinder), *map(ptr, (A, c, n, oben, mittel, hinv)), ctypes.c_double(k), ptr(w))
            oben = w
            if len(A) < self.E:
                mittel = A / n.clamp(min=1)[:, None, None]
                mittel = ((1 - rund) * mittel + rund * mittel.diagonal(dim1=1, dim2=2).mean(-1)[:, None, None] * torch.eye(D)).contiguous()
        self.w = oben
        return schlecht

    def forward(self, x):
        f, aus = x.reshape(-1, D), x.reshape(-1, D).clone()
        s = 1 / (f.square().mean(-1) + 1e-5).sqrt()
        n = (f * s[:, None]).contiguous()
        ab, liste = self.teile_ein(n)
        C.gel_vor(*zahlen(torch.get_num_threads(), self.E), *map(ptr, (n, s, self.w, ab, liste, aus)))
        return aus.view_as(x)
