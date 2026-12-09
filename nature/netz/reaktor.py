"""NETZ, Brutreaktor (reaktor.c): ausgerechnete Blöcke, von denen jeder für sich reift. Die Fehler liefert das Training (training/brutreaktor.py)."""
import ctypes
from math import prod

import torch
import torch.nn as nn

from ckern import D, lade, ptr, zahlen
from netz.keim import Keim

C = lade(__file__, "reaktor")
l, d, p = ctypes.c_long, ctypes.c_double, ctypes.c_void_p
REIFE = [dict(k=k, kraft=1.0, erste=e, wachs=0.5) for k, e in ((4e5, 2048.0), (1e5, 2048.0), (3.5e4, 512.0))]      # Vorgaben für grobe Gruppen, Obergruppen, Blöcke


class Stufe(ctypes.Structure):                                     # beide wie in reaktor.h
    _fields_ = [("n", l)] + [(n, p) for n in ("z", "b", "mz", "mb", "zh", "bh", "h", "w", "A", "C", "F", "na", "nc", "nw", "lk", "lin", "quad")] + [(n, d) for n in ("k", "kraft", "erste", "wachs", "mv", "mk")]


class Rea(ctypes.Structure):
    _fields_ = [("f", l * 3), ("s", Stufe * 3), ("cap", l), ("puf", p), ("voll", p), ("c0", p), ("n0", p), ("q", p), ("genug", l), ("ks", d), ("daempfung", d), ("grat", l), ("streck", d), ("lern", d), ("krumm", d), ("prior", d), ("reife", l * 3), ("verdichtet", l), ("kaputt", l)]


class Reaktor(nn.Module):
    """Baum aus groben Gruppen, Obergruppen und Blöcken, z. B. (105, 10, 11). Gewählt wird erst die grobe Gruppe, dann unter allen ihren Blöcken. Die Obergruppen dazwischen (gruppiere) glätten nur. Zwei Zahlen (211, 211): nur Obergruppen und Blöcke. Feste Gewichte: je Block und je Gruppe darüber eine Matrix D x D, dazu die Zentren der Wahl."""

    def __init__(self, *baum, stufen=({}, {}, {}), cap=128, ks=500.0, daempfung=0.3, genug=1500, grat=0, streck=0.0, lern=0.0, krumm=1.5, prior=10.0):
        """stufen: Abweichungen von REIFE für grobe Gruppen, Obergruppen, Blöcke."""
        super().__init__()
        self.f = baum if len(baum) == 3 else (baum[0], 1, baum[1])
        self.n = [prod(self.f[:t + 1]) for t in range(3)]
        self.E, z, m, i, e = self.n[2], torch.zeros, lambda n: torch.zeros(n, D, D), lambda n: torch.zeros(n, dtype=torch.int64), lambda n: torch.zeros(n, dtype=torch.double)                       # Nullen belegen erst Speicher, wenn ein Block sie anfasst
        kv = [(self.f[0] + 31) // 32 * 32, 1, (self.n[2] // self.f[0] + 31) // 32 * 32 * self.f[0]]      # Plätze für die Wahl, auf 32 aufgefüllt
        self.t = [dict(z=z(n, D), b=z(n), mz=z(n, D), mb=z(n), zh=z(v, D, dtype=torch.float16), bh=z(v), h=z(n if t else 1, D, D, dtype=torch.float16), w=m(n), A=m(n), C=m(n), F=m(n), na=i(n), nc=i(n), nw=i(n), lk=e(n), lin=e(n), quad=e(n)) for t, (n, v) in enumerate(zip(self.n, kv))]
        self.puf, self.voll, self.c0, self.n0, self.q = z(self.E * 2 * cap * D + 64, dtype=torch.float16), z(self.E, dtype=torch.int32), m(self.n[1]), i(self.n[1]), torch.eye(D)
        s = [Stufe(n, *(q.data_ptr() for q in t.values()), *(v | dict(a)).values()) for n, t, v, a in zip(self.n, self.t, REIFE, stufen)]
        self.puf = self.puf[-self.puf.data_ptr() % 128 // 2:]                                  # die Matrix-Einheit verlangt ein Vielfaches von 128 Byte
        self.rea = Rea((l * 3)(*self.f), (Stufe * 3)(*s), cap, *(q.data_ptr() for q in (self.puf, self.voll, self.c0, self.n0, self.q)), genug, ks, daempfung, grat, streck, lern, krumm, prior)

    def baum(self):
        """Alles, was zur Wahl gehört, zum Weitergeben an einen anderen Reaktor."""
        return [q for t in self.t for q in (t["z"], t["b"])]

    def bereit(self):
        """Nach jeder Änderung des Baums oder der Matrizen von außen."""
        C.rea_bereit(*zahlen(torch.get_num_threads()), ctypes.byref(self.rea))

    def gewichte(self):
        """Alle festen Gewichte und die, die ein Token davon benutzt."""
        zwischen = self.f[1] > 1
        return (self.n[2] + self.n[1] + zwischen * self.n[0]) * D * D + (self.n[2] + self.n[0]) * D, D * D + (self.f[0] + self.f[1] * self.f[2]) * D

    def wende_an(self, n, ruf=None, aus=None):
        """aus + W n (ohne aus: n + W n), dazu wer welchen Block hat (ab, liste). Gewählt wird nach ruf, sonst nach n."""
        self.ab, self.liste, aus = torch.empty(self.E + 1, dtype=torch.int32), torch.empty(len(n), dtype=torch.int32), n.clone() if aus is None else aus
        C.rea_vor(*zahlen(torch.get_num_threads(), len(n)), ptr(n if ruf is None else ruf), ptr(n), ctypes.byref(self.rea), ptr(self.ab), ptr(self.liste), ptr(aus))
        return aus

    def wer(self, n, tiefe=2):
        w = torch.empty(len(n), dtype=torch.int32)
        C.rea_wer(*zahlen(torch.get_num_threads(), len(n)), ptr(n), ctypes.byref(self.rea), *zahlen(tiefe), ptr(w))
        return w.long()

    def raum(self, art, n, g=None):
        """In welchem Raum gewählt wird (vor dem ersten ordne): gleich = wie die Merkmale sind, weiss = jede Richtung zählt gleich viel, krumm = Richtungen zählen so viel, wie der Loss von ihnen abhängt."""
        M = (n.T @ n).double() / len(n)
        if art != "gleich":
            q = torch.linalg.inv(M + 0.02 * M.trace() / D * torch.eye(D)) if art == "weiss" else (g.T @ g).double() / len(g)
            self.q[:] = (q * D / (q * M).sum()).float()

    def ordne(self, n, schritt):
        """Ein Schritt k-means für die Wahl."""
        P = torch.get_num_threads()
        if schritt == 0:
            C.rea_anfang(*zahlen(P, len(n)), ptr(n), ctypes.byref(self.rea))
        self.bereit()
        self.wende_an(n)
        C.rea_folge(*zahlen(P), ptr(n), ctypes.byref(self.rea), ptr(self.ab), ptr(self.liste), ctypes.c_float(max(0.05, 1 / (schritt + 1))), ctypes.c_float(0.003))
        self.bereit()

    def gruppiere(self):
        """Nach dem letzten ordne: Die Blöcke jeder groben Gruppe werden so umsortiert, dass benachbarte hintereinander stehen, je f[2] bilden eine Obergruppe. Immer halbieren entlang der größten Streuung ihrer Mittelpunkte."""
        _, b, c = self.f
        if b > 1:
            w, v = torch.linalg.eigh(self.q.double())
            x, K = self.t[2]["mz"].double() @ (v * w.clamp(min=0).sqrt()), b * c            # so ist der Abstand der gewöhnliche

            def teile(i, zahl):
                if zahl == 1:
                    return i
                z, m = x[i] - x[i].mean(0), zahl // 2 * c
                r = z[z.square().sum(1).argmax()]
                for _ in range(12):                                          # Richtung der größten Streuung
                    r = z.T @ (z @ r); r = r / (r.norm() + 1e-30)
                i = i[(z @ r).argsort()]
                return torch.cat([teile(i[:m], zahl // 2), teile(i[m:], zahl - zahl // 2)])
            folge = torch.cat([teile(torch.arange(g * K, (g + 1) * K), b) for g in range(self.f[0])])
            for q in ("z", "b", "mz", "mb"):
                self.t[2][q].copy_(self.t[2][q][folge])
        self.bereit()

    def fuettere(self, n, g, ruf=None):
        """n: Zustände (N, D), g: Fehler (N, D) am Ausgang. Im Training macht das schritt_token.c."""
        self.wende_an(n, ruf)
        C.rea_fuettere(*zahlen(torch.get_num_threads()), ptr(n), ptr(g), ctypes.byref(self.rea), ptr(self.ab), ptr(self.liste))

    def schluss(self):
        C.rea_schluss(*zahlen(torch.get_num_threads()), ctypes.byref(self.rea))

    def als_keim(self, k=1e5):
        """Nach schluss(): dieselbe Wahl und dieselben Matrizen als Keim samt Lernstand (netz/keim.py). Stammbaum: Wurzel (ändert nichts), Obergruppen, Blöcke. k: wie beim Weiterlernen (training/wald_lernen.py)."""
        assert self.f[1] == 1, "nur Bäume mit zwei Zahlen"
        (grob, o, b), G, E, s = self.t, self.f[0], self.E, self.rea.s
        w, V = torch.linalg.eigh(self.q.double())
        Q = ((V * w.clamp(min=0).sqrt()) @ V.T).float()                                        # Q Q = q, so sind Abstände nach Q die gewöhnlichen
        reif, u = b["nw"] > b["nc"], torch.arange(E) // self.f[2]
        voll = lambda x: (x.triu() + x.triu(1).transpose(1, 2)) * (b["nw"] / b["na"].clamp(min=1))[:, None, None].float()     # A und F: oberes Dreieck, aus na von nw Tokens
        innen = torch.cat([torch.zeros(1, D, D), o["w"]])
        lk = torch.cat([x["lk"] + torch.tensor(st.k / k, dtype=torch.double).log() for x, st in ((b, s[2]), (o, s[1]))])
        wb = torch.where(reif[:, None, None], b["w"], o["w"][u])                               # unreife Blöcke rechnen mit der Matrix ihrer Obergruppe
        stand = dict(zweige=self.f[2], Q=Q, grob=grob["mz"] @ Q, grob_b=grob["mb"], kind=[[E + 1 + g for g in range(G)]] + [list(range(g * self.f[2], (g + 1) * self.f[2])) for g in range(G)], alt=torch.zeros(1 + G, dtype=torch.double), w=torch.cat([wb, innen]),
                     lk=torch.cat([lk[:E], torch.zeros(1, dtype=torch.double), lk[E:]]), ruf=torch.zeros(E + 1 + G, dtype=torch.double), gruppe=u.int(), c2=b["mz"] @ Q, b2=b["mb"], A=voll(b["A"]), F=voll(b["F"]), na=b["nw"] * (b["na"] > 0).double())
        x = Keim.aus(dict(e1=G, E=E, top=1, tau=1.0, h=torch.zeros(E, D, D, dtype=torch.half)))
        x.lerne_weiter(stand)
        x.halb()
        return x

    def forward(self, x):
        f = x.reshape(-1, D)
        s = (f.square().mean(-1, keepdim=True) + 1e-5).sqrt()
        return (self.wende_an((f / s).contiguous()) * s).view_as(x)
