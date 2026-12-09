"""NETZ, Keimzentrum (keim.c): Blöcke ausrechnen, auf frischem Text prüfen, teilen und sterben lassen. Die Ableitungen liefert das Training."""
import ctypes
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

from ckern import D, lade, ptr, zahlen
from netz.bloecke import Blk
from netz.geloest import Geloest

C = lade(__file__, "keim", "netz/bloecke.c", "netz/geloest.c")
C.keim_loese.restype = ctypes.c_long


class KeimC(ctypes.Structure):                                     # wie in keim.h
    _fields_ = [(n, ctypes.c_long) for n in ("E1", "zahl", "top")] + [(n, ctypes.c_void_p) for n in ("ab", "blatt", "z1", "z2", "v1", "v2", "h")] + [("tau", ctypes.c_float), ("tafel", ctypes.c_void_p), ("tafel_p", ctypes.c_void_p), ("taf", ctypes.c_void_p)] \
        + [("null", ctypes.c_long)] + [("zurueck", ctypes.c_long), ("ein", ctypes.c_long), ("wuerfel", ctypes.c_long), ("wer", ctypes.c_void_p), ("p", ctypes.c_void_p)]


def leer(*n, art=np.float32):
    """Nullen, die erst Speicher kosten, wenn sie benutzt werden (für Blöcke, die es noch nicht gibt)."""
    return torch.from_numpy(np.zeros(n, art))


class StammC(ctypes.Structure):                                    # wie Stamm in keim.c
    _fields_ = [(n, ctypes.c_long) for n in "EIT"] + [(n, ctypes.c_void_p) for n in ("tab", "folge", "kab", "kinder", "w", "A", "C", "F", "innen", "na", "nr", "alt")]


class Keim(nn.Module):
    """e1 grobe Gruppen, anfangs je e2 Blöcke, Platz für `platz` Blöcke. Für jedes Token rechnen die `top` nächsten Blöcke seiner Gruppe. Feste Gewichte: eine Matrix D x D je Block und die Zentren der Wahl.
    Beim Lernen gibt es dazu einen Stammbaum: Jeder Block wird zu seiner Mutter hingezogen, jede Mutter zu ihrer. Die Matrizen der Mütter braucht nur das Lernen."""
    innen, dran = None, None                                       # Platz für die Summen der Mütter, für alle Bäume derselbe. dran: wessen Summen gerade darin stehen

    def __init__(self, e1, e2, platz=0, zweige=2, top=1):
        super().__init__()
        E, P = e1 * e2, max(platz, e1 * e2)
        self.e1, self.E, self.platz, self.zweige, self.top, self.tau = e1, E, P, zweige, top, 1.0
        self.wuerfel = 0                                                                      # 1: Gegenprobe, jedes Token kommt in irgendeinen Block
        self.km = Geloest.__new__(Geloest); nn.Module.__init__(self.km)                       # nur für die ersten Zentren (k-means), ohne dessen Summen
        self.km.e1, self.km.e2, self.km.E = e1, e2, E
        self.km.z1, self.km.b1, self.km.z2, self.km.b2 = torch.zeros(e1, D), torch.zeros(e1), torch.zeros(E, D), torch.zeros(E)
        self.km.blk = Blk(e1, e2, *(t.data_ptr() for t in (self.km.z1, self.km.b1, self.km.z2, self.km.b2)), None, None)
        self.Q = torch.eye(D)                                                                 # x = n Q', in x gelten gewöhnliche Abstände
        self.gruppe, self.c2, self.b2 = torch.zeros(P, dtype=torch.int32), torch.zeros(P, D), torch.zeros(P)

    # --- Wahl
    def mass(self, F, hoch=0.25):
        """Maß für die Abstände: x = F^hoch n."""
        w, V = torch.linalg.eigh(F.double())
        self.Q = ((V * w.clamp(min=0) ** hoch) @ V.T).float()
        self.Q /= self.Q.square().sum().div(D).sqrt()

    def ordne(self, n, schritt):
        """Ein Schritt k-means für die ersten Zentren."""
        self.km.ordne((n @ self.Q.T).contiguous(), schritt)

    def fertig(self):
        """Nach dem Ordnen: Zentren übernehmen, Stammbaum bauen, Platz für die Summen holen."""
        E, P = self.E, self.platz
        self.c2[:E], self.b2[:E] = self.km.z2, self.km.b2
        self.gruppe[:E] = torch.arange(E, dtype=torch.int32) // self.km.e2
        self.kind = [[]]                                                                      # kind[i]: Kinder des inneren Knotens i, Blöcke als Nummer, innere Knoten als platz + Nummer
        self._stamm(0, np.arange(E), self.c2[:E].numpy() @ np.linalg.eigh(np.cov(self.c2[:E].numpy().T))[1])
        n = P + len(self.kind) + P - E                                                        # jedes Teilen braucht einen Knoten mehr
        self.w, self.A, self.C, self.F = leer(n, D, D), leer(P, D, D), leer(P, D, D), leer(P, D, D)
        self.h = leer(P, D, D, art=np.float16)                                                # die Blöcke noch einmal so, wie keim_vor sie braucht
        self.na, self.nr = torch.zeros(n, dtype=torch.double), torch.zeros(n, dtype=torch.double)
        self.alt, self.lk = torch.zeros(n - P, dtype=torch.double), torch.zeros(n, dtype=torch.double)
        self.ruf = torch.zeros(P + len(self.kind), dtype=torch.double)                        # geglätteter Gewinn aus der Prüfung, danach wird ausgesucht, wer sich teilt
        self.richte()

    def _stamm(self, i, wer, c):
        """Stammbaum über die ersten Blöcke: immer an der Richtung, in der die Zentren am stärksten streuen, in `zweige` gleiche Teile."""
        teile = [wer]
        while len(teile) < self.zweige and max(map(len, teile)) > 1:
            neu = []
            for t in teile:
                if len(t) > 1:
                    o = t[np.argsort(c[t][:, c[t].var(0).argmax()], kind="stable")]
                    neu += [o[: len(o) // 2], o[len(o) // 2:]]
                else:
                    neu.append(t)
            teile = neu
        for t in teile:
            if len(t) == 1:
                self.kind[i].append(int(t[0]))
            else:
                self.kind.append([])
                self.kind[i].append(self.platz + len(self.kind) - 1)
                self._stamm(len(self.kind) - 1, t, c)

    def richte(self):
        """Baut die Tabellen der Wahl und des Stammbaums nach jeder Änderung der Blöcke neu."""
        g = self.gruppe[: self.E].long()
        self.blatt = torch.argsort(g, stable=True).int()
        self.ab = torch.cat([torch.zeros(1, dtype=torch.long), torch.bincount(g, minlength=self.e1).cumsum(0)]).int()
        c = self.c2[self.blatt.long()]
        z1, self.v1 = (self.km.z1 @ self.Q).contiguous(), self.km.b1 - self.km.z1.square().sum(-1) / 2
        z2, self.v2 = (c @ self.Q).contiguous(), self.b2[self.blatt.long()] - c.square().sum(-1) / 2
        rund, alle = lambda m: (m + 31) // 32 * 32, torch.tensor([0, self.e1], dtype=torch.int32)
        self.z1, self.z2 = torch.empty(rund(self.e1) * D, dtype=torch.half), torch.empty(int(rund(self.ab[1:] - self.ab[:-1]).sum()) * D, dtype=torch.half)
        C.keim_zentren(*zahlen(1), ptr(alle), ptr(z1), ptr(self.z1)); C.keim_zentren(*zahlen(self.e1), ptr(self.ab), ptr(z2), ptr(self.z2))
        P = self.platz
        ebene, folge, tab = [0], [], [0]
        self.mutter, self.tiefe = np.zeros(P + len(self.kind), np.int64), np.zeros(P + len(self.kind), np.int64)
        while ebene:
            folge += ebene; tab.append(len(folge)); neu = []
            for i in ebene:
                for k in self.kind[i]:
                    self.mutter[k], self.tiefe[k] = P + i, len(tab) - 1
                    if k >= P:
                        neu.append(k - P)
            ebene = neu
        t = lambda x: torch.tensor(x, dtype=torch.int32)
        self.tab, self.folge, self.kab, self.kinder = t(tab), t(folge), t(np.cumsum([0] + [len(k) for k in self.kind])), t([x for k in self.kind for x in k])

    def stamm(self):
        return StammC(self.platz, len(self.kind), len(self.tab) - 1, *(t.data_ptr() for t in (self.tab, self.folge, self.kab, self.kinder, self.w, self.A, self.C, self.F, Keim.innen, self.na, self.nr, self.alt)))

    def c(self, wer=None, p=None, tafel=None, zurueck=0, ein=0, taf=None, null=0):
        """tafel: (Blöcke, Gewichte) je Rang, wenn nach dem Token gewählt wird. taf: Vektoren der Tokens, wenn nach dem Paar gewählt wird. null: siehe keim.h. wer, p: (top, N)."""
        z = lambda t: None if t is None else t.data_ptr()
        return KeimC(self.e1, self.E, self.top, *map(z, (self.ab, self.blatt, self.z1, self.z2, self.v1, self.v2, self.h)), self.tau, *map(z, tafel or (None, None)), z(taf), null, zurueck, ein, self.wuerfel, z(wer), z(p))

    def waehle(self, n):
        """Die nächsten Blöcke jedes Tokens und ihre Gewichte, beide (top, N)."""
        wer, p, k = torch.empty(self.top, len(n), dtype=torch.int32), torch.empty(self.top, len(n)), self.c()
        C.keim_waehle(*zahlen(torch.get_num_threads(), len(n)), ptr(n), ctypes.byref(k), ptr(wer), ptr(p))
        return wer, p

    def waerme(self, x, mal=1.0):
        """Wie weich gewählt wird: tau ist der übliche Vorsprung des nächsten Blocks vor dem zweiten. x: Wahlgrößen."""
        if self.top > 1:
            self.tau = 1.0
            p = self.waehle(x)[1]
            self.tau = max(1e-6, mal * float((p[0] / p[1].clamp(min=1e-30)).log().median()))

    FEST = ("e1", "E", "top", "tau", "ab", "blatt", "z1", "z2", "v1", "v2")

    def fest(self):
        """Alles, was zum Rechnen nötig ist, zum Speichern. Zum Weiterlernen gehört lernstand() dazu."""
        return {n: getattr(self, n) for n in self.FEST} | dict(h=self.h[: self.E].clone())       # clone: sonst käme der freie Platz für weitere Blöcke mit in die Datei

    @classmethod
    def aus(cls, d):
        b = cls.__new__(cls); nn.Module.__init__(b)
        b.wuerfel = 0
        for n, w in d.items():
            setattr(b, n, w)
        return b

    def lernstand(self):
        """Was nur das Lernen braucht: Matrizen und Summen in voller Genauigkeit, Stammbaum, Zentren. Innere Knoten heißen in der Datei E + Nummer, damit sie nicht vom freien Platz abhängt."""
        E, P, K = self.E, self.platz, len(self.kind)
        ruf = torch.cat([self.ruf, torch.zeros(P + K - min(P + K, len(self.ruf)), dtype=torch.double)])
        teil = lambda t: torch.cat([t[:E], t[P : P + K]])
        return dict(zweige=self.zweige, Q=self.Q, grob=self.km.z1, grob_b=self.km.b1, kind=[[x if x < P else x - P + E for x in k] for k in self.kind], alt=self.alt[:K].clone(), w=teil(self.w), lk=teil(self.lk), ruf=teil(ruf),
                    **{n: getattr(self, n)[:E].clone() for n in ("gruppe", "c2", "b2", "A", "F", "na")})

    def lerne_weiter(self, s, platz=0, gedaechtnis=1.0):
        """Nach aus(): Lernstand dazu, dann geht es dort weiter, wo lernstand() war. platz: für so viele Blöcke. gedaechtnis: so viel zählt der bisherige Text noch, kleiner heißt neuer Text ändert mehr."""
        E, K, f = self.E, len(s["kind"]), gedaechtnis
        P = self.platz = max(platz, E)
        n = P + K + P - E
        self.zweige, self.Q, self.km = s["zweige"], s["Q"].clone(), SimpleNamespace(z1=s["grob"].clone(), b1=s["grob_b"].clone())
        self.kind = [[x if x < E else x - E + P for x in k] for k in s["kind"]]
        self.gruppe, self.c2, self.b2 = torch.zeros(P, dtype=torch.int32), torch.zeros(P, D), torch.zeros(P)
        self.w, self.A, self.C, self.F, h = leer(n, D, D), leer(P, D, D), leer(P, D, D), leer(P, D, D), leer(P, D, D, art=np.float16)
        self.na, self.nr, self.lk, self.alt, self.ruf = (torch.zeros(q, dtype=torch.double) for q in (n, n, n, n - P, P + K))
        for x, y in ((self.w, s["w"]), (self.lk, s["lk"]), (self.ruf, s["ruf"])):
            x[:E], x[P : P + K] = y[:E], y[E:]
        h[:E], self.gruppe[:E], self.c2[:E], self.b2[:E] = self.h, s["gruppe"], s["c2"], s["b2"]
        self.A[:E], self.F[:E], self.na[:E], self.alt[:K], self.h = s["A"] * f, s["F"] * f, s["na"] * f, s["alt"] * f, h
        self.richte()

    def sortiere(self, wer):
        ab, liste = torch.empty(self.E + 1, dtype=torch.int32), torch.empty(len(wer), dtype=torch.int32)
        C.blk_sortiere(*zahlen(len(wer)), ptr(wer), *zahlen(self.E), ptr(ab), ptr(liste))
        return ab, liste

    def halb(self, von=0):
        """Nach jeder Änderung von w."""
        C.keim_halb(*zahlen(torch.get_num_threads(), von, self.E - von), ptr(self.w), ptr(self.h))

    def dazu(self, n, wer, p, y, T=1 << 40, ein=0):
        """y += p W_e n für die Blöcke wer mit den Gewichten p, beide (top, N). Gerechnet wird mit dem Zustand `ein` Stellen davor, T: Länge der Sequenzen."""
        ab, liste = self.sortiere(wer.reshape(-1))
        C.keim_vor(*zahlen(torch.get_num_threads(), self.E, T, ein, len(n)), *map(ptr, (n, self.h, ab, liste, p, y)))
        return y

    def gewichte(self):
        """Alle festen Gewichte (Blöcke und Zentren) und wie viele davon ein Token im Mittel benutzt."""
        return self.E * D * D + (self.e1 + self.E) * D, self.top * D * D + (self.e1 + self.E / self.e1) * D

    # --- Lernen
    def sammle(self, n, g, wer, p, teil=1, T=1 << 40, ein=0):
        """Korb leeren: Summen aller seiner Tokens. n: Zustände, g: Ableitung des Loss nach dem Ausgang, beide (Stapel, N, D), wer und p: Blöcke und Gewichte (Stapel, top, N).
        teil: A und F nur aus dem ersten 1/teil der Tokens jedes Stapels, dafür teil-fach gezählt. T, ein: wie in dazu."""
        ab, liste = self.sortiere(wer.reshape(-1))
        C.keim_sammle(*zahlen(torch.get_num_threads(), self.E, T, ein, n.shape[-2], self.top, teil), *map(ptr, (n, g, ab, liste, p, self.A, self.C, self.F, self.na, self.nr)))

    def pruefe(self):
        """Prüfung jedes Knotens auf Text, aus dem er noch nicht gelernt hat (C dieser Runde): Was bringt seine Eigenart gegenüber der Mutter? Zurück: lin und quad aus keim.c, quad noch mit zu kleiner Krümmung."""
        n, K = self.platz + len(self.kind), len(self.kind)
        if Keim.innen is None or len(Keim.innen) < 3 * K:
            Keim.innen = None; Keim.innen = leer(3 * K, D, D)
        Keim.dran, s = self, self.stamm()
        C.keim_summen(*zahlen(torch.get_num_threads()), ctypes.byref(s))
        self.lin, self.quad = torch.zeros(n, dtype=torch.double), torch.zeros(n, dtype=torch.double)
        C.keim_pruefe(*zahlen(torch.get_num_threads()), ctypes.byref(s), ptr(self.lin), ptr(self.quad))
        return self.lin, self.quad

    def auslese(self, lern=1.0, streck=0.5, krumm=1.5, prior=10.0):
        """Zieht aus der Prüfung die Folgen (nach pruefe). Je Knoten die beste Verlängerung seiner Eigenart: -1 = ganz weg, 0 = passt, > 0 = mehr davon. Wer wenig Text hatte, richtet sich nach allen gleich tiefen
        (prior: deren Gewicht in nats). Danach wird die Eigenart ein Stück (streck) angepasst, und k lernt mit: Wer zu weit ging, bleibt künftig näher bei der Mutter.
        krumm: Die Krümmung aus A und F ist um so viel zu klein."""
        quad, t = self.quad * krumm, torch.from_numpy(self.tiefe)
        L, Q = (torch.zeros(int(t.max()) + 1, dtype=torch.double).index_add_(0, t, z) for z in (self.lin, quad))
        b = -(self.lin + prior * (L / Q.clamp(min=1e-9))[t]) / (quad + prior)
        b = torch.where(quad > 0, b.clamp(-1, 1), 0.0)
        self.lk[: len(b)] -= lern * b
        self.gesamt = float((quad / 2 - self.lin)[: self.E].sum())
        self.gewinn = (quad / 2 - self.lin) / self.nr[: len(b)].clamp(min=1)                  # nats je Token des Knotens
        n = min(len(b), len(self.ruf))
        self.ruf = torch.cat([0.5 * self.ruf[:n] + 0.5 * self.gewinn[:n], self.gewinn[n:]])
        return (streck * b).float().contiguous()

    def runde(self, k, kn=2000.0, d=0.1, kraft=0.5, streck=None):
        """Schließt eine Runde ab (nach pruefe): Änderungen aller Knoten von der Wurzel zu den Blöcken. k * exp(lk): gedachte Tokens für die Mutter. streck: aus auslese()."""
        assert Keim.dran is self
        s = self.stamm()
        k = (k * self.lk[: self.platz + len(self.kind)].exp()).contiguous()
        dw = torch.empty(len(self.kind), D, D)
        s = C.keim_loese(*zahlen(torch.get_num_threads()), ctypes.byref(s), ptr(k), *map(ctypes.c_double, (kn, d, kraft)), None if streck is None else ptr(streck), ptr(dw))
        self.halb()
        return s

    def leere(self):
        self.C[: self.E].zero_(); self.nr.zero_()

    # --- Auslese
    def vermehre(self, wen, wer, quelle, zeile, erbe=5000):
        """Jeder Block aus wen teilt sich in zwei Gruppen seiner Tokens (wer: nächster Block jedes Tokens im Korb, quelle[zeile]: ihre Wahlgröße). Das zweite Kind bekommt einen neuen Platz.
        Beide erben die Matrix, aber nur `erbe` Tokens Gedächtnis, an den Rest erinnert sich die Mutter. Hat die Mutter des Blocks noch Platz (weniger als `zweige` Kinder), werden beide ihre Kinder, sonst bekommen sie eine eigene. Zurück: so viele haben sich geteilt, die übrigen haben nur gleiche Tokens."""
        ab, liste = self.sortiere(wer)
        wen = wen.to(torch.int32).contiguous()
        z, anteil = torch.empty(len(wen), 2, D), torch.empty(len(wen))
        C.keim_teile(*zahlen(torch.get_num_threads(), len(wen)), *map(ptr, (wen, ab, liste, quelle, zeile, self.Q, z, anteil)))
        ok = anteil > 0.02
        a, z, anteil = wen[ok].long(), z[ok], anteil[ok]
        m = len(a)
        assert self.E + m <= self.platz
        b, na = torch.arange(self.E, self.E + m), self.na[a].clone()
        fa, fb = (torch.minimum(q * na, torch.tensor(float(erbe))) / na.clamp(min=1) for q in (1 - anteil, anteil))
        rest = na * (1 - fa - fb)
        for x in (self.A, self.F):
            x[b] = x[a] * fb[:, None, None].float(); x[a] *= fa[:, None, None].float()
        self.na[a], self.na[b] = na * fa, na * fb
        self.w[b], self.gruppe[b], self.b2[b], self.c2[a], self.c2[b] = self.w[a], self.gruppe[a], self.b2[a], z[:, 0], z[:, 1]
        self.lk[b] = self.lk[a]
        self.ruf[b] = self.ruf[a]
        for q, (x, y) in enumerate(zip(a.tolist(), b.tolist())):
            i = int(self.mutter[x]) - self.platz
            if len(self.kind[i]) >= max(2, self.zweige):                                      # Mutter voll: Der Block selbst bleibt als innerer Knoten im Stammbaum
                c = self.platz + len(self.kind)
                self.kind[i][self.kind[i].index(x)] = c
                self.kind.append([x, y])
                self.w[c], self.lk[c] = self.w[x], self.lk[x]
                i = c - self.platz
                self.alt[i] = 0
            else:
                self.kind[i].append(y)
            self.alt[i] += rest[q]
        self.E += m
        self.halb(self.E - m)
        self.richte()
        return m
