"""Das Sprachmodell: der kleine Kern (TokenLM) und die Wälder aus ausgerechneten Blöcken dahinter (Wald, Brutwald)."""
import ctypes

import torch
import torch.nn as nn

import ckern
from attention.folgen import zeilen
from attention.kopie import Kopierblick
from attention.merkmale import ARTEN, merkmal
from attention.nano import NanoAttention
from netz.bloecke import Bloecke
from netz.keim import Keim, KeimC
from netz.nano import NanoAusgabe, NanoNetz

class Wald(nn.Module):
    """Mehrere Keimzentren (netz/keim.c) nebeneinander am Endzustand n: n + Summe W_j n. Jeder Baum wählt seinen Block W_j nach einer anderen Größe.
    arten: je Baum "n" (Endzustand), "v" (Vektor des gelesenen Tokens) oder "p" (Paar der letzten zwei Tokens, attention/merkmale.c, nur aus Brutwald.als_wald) und wie viele Stellen davor, zum Beispiel n0, n1, v0, v1. Dahinter, womit die Matrix rechnet: >1 = Endzustand eine Stelle davor. groessen: je Baum (grobe Gruppen, Blöcke je Gruppe, Platz)."""

    def __init__(self, arten, groessen, ein, zweige=2, top=1, tau=1.0):
        super().__init__()
        self.arten = [(a[0], int(a[1:].split(">")[0]), int((a + ">0").split(">")[1])) for a in arten]                  # Größe, wie weit davor, Eingabe wie weit davor
        self.baeume = nn.ModuleList(Keim(*g, zweige=zweige, top=top) for g in groessen)
        self.tau = tau
        v = ein / (ein.square().mean(-1, keepdim=True) + 1e-5).sqrt()
        self.v, self.tafeln, self.taf, self.null = (v - v.mean(0)).contiguous(), [None] * len(arten), None, 0

    def fest(self):
        """Zum Speichern (ablage.py), nur was zum Rechnen nötig ist."""
        return dict(arten=self.arten, tafeln=self.tafeln, tau=self.tau, v=self.v, taf=self.taf, null=self.null, baeume=[b.fest() for b in self.baeume])

    @classmethod
    def aus(cls, d):
        w = cls.__new__(cls); nn.Module.__init__(w)
        w.arten, w.tafeln, w.tau, w.v, w.taf, w.null = d["arten"], d["tafeln"], d["tau"], d["v"], d.get("taf"), d.get("null", 0)
        w.baeume = nn.ModuleList(b if isinstance(b, Keim) else Keim.aus(b) for b in d["baeume"])
        return w

    def groesse(self, j, n, x):
        """Wonach Baum j wählt, ohne Verschiebung (für das Ordnen). n: (N, D), x: Ränge (N)."""
        return n if self.arten[j][0] == "n" else self.v[x]

    def richte(self, j, x):
        """Nach jeder Änderung der Zentren: Wie weich wird gewählt (x: Wahlgrößen einiger Tokens)? Bei Wahl nach dem Token steht danach für jeden Rang fest, welche Blöcke drankommen."""
        b = self.baeume[j]
        b.waerme(x, self.tau)
        if self.arten[j][0] == "v":
            self.tafeln[j] = tuple(t.T.contiguous() for t in b.waehle(self.v))                # (Ränge, top)

    def zeilen(self, j, x):
        """Für das Teilen: Tabelle und Zeile darin, nach der jedes Token wählt. x: Ränge (B, T). Bei Wahl nach dem Zustand ist die Zeile die Nummer des Tokens, sonst der Rang."""
        art, z, _ = self.arten[j]
        i = torch.arange(x.numel(), dtype=torch.int32).view(x.shape) if art == "n" else x.int()
        return torch.cat([i[:, :1].expand(-1, z), i[:, : x.shape[1] - z]], 1).reshape(-1).contiguous()

    def c(self, wer=None, p=None):
        """Für den Trainingsschritt, der die Wahl einträgt: wer (int32) und p je (Bäume, top, N). Zum Antworten ohne beide."""
        leer = [None] * len(self.arten)
        return (KeimC * len(self.arten))(*[b.c(w, q, t, a[1], a[2], self.taf if a[0] == "p" else None, self.null) for b, w, q, t, a in zip(self.baeume, leer if wer is None else wer, leer if p is None else p, self.tafeln, self.arten)])

    def wahl(self, j, n, x):
        """Blöcke jedes Tokens und ihre Gewichte, beide (top, B * T). n: (B, T, D), x: (B, T)."""
        b, (art, z, ein) = self.baeume[j], self.arten[j]
        if b.wuerfel:
            return torch.randint(b.E, (1, x.numel()), dtype=torch.int32), torch.ones(1, x.numel())
        f = n.reshape(-1, n.shape[-1]).contiguous()
        w = [t[x.reshape(-1)].T for t in self.tafeln[j]] if art == "v" else b.waehle(merkmal("paar", x, self.taf, f) if art == "p" else f)
        w = [t.reshape(b.top, *x.shape) for t in w]
        w = [torch.cat([t[..., :1].expand(-1, -1, z), t[..., : x.shape[1] - z]], -1) for t in w]
        if self.null:
            w[1][..., :ein] = 0
        return [t.reshape(b.top, -1).contiguous() for t in w]

    def forward(self, h, x):
        n = (h / (h.square().mean(-1, keepdim=True) + 1e-5).sqrt()).contiguous()
        y, f = n.reshape(-1, n.shape[-1]).clone(), n.reshape(-1, n.shape[-1])
        for j, b in enumerate(self.baeume):
            b.dazu(f, *self.wahl(j, n, x), y, x.shape[1], self.arten[j][2])
        return y.view_as(h)

    def gewichte(self):
        """Alle festen Gewichte (Blöcke und Zentren) und wie viele davon ein Token im Mittel benutzt."""
        g = [b.gewichte() for b in self.baeume]
        return sum(a for a, _ in g), sum(b for _, b in g)


class BrutC(ctypes.Structure):                                     # wie in training/schritt_token.c
    _fields_ = [("zahl", ctypes.c_long), ("r", ctypes.c_void_p * 8), ("ruf", ctypes.c_long * 8), ("ein", ctypes.c_long * 8), ("tafel", ctypes.c_void_p), ("merk", ctypes.c_void_p * len(ARTEN))]


class Brutwald(nn.Module):
    """Mehrere Bäume ausgerechneter Blöcke (netz/reaktor.py) hinter dem Kern: Endzustand + Summe der W_e * Merkmal. Jeder Baum wählt und rechnet mit seinem eigenen Merkmal des Kontexts (attention/merkmale.c)."""

    def __init__(self, baeume, tafel):
        """baeume: Liste (Merkmal zum Wählen, Merkmal zum Rechnen, Reaktor)."""
        super().__init__()
        self.baeume, self.tafel, self.arten = baeume, tafel, {a for b in baeume for a in b[:2]} - {"zustand"}

    def c(self, N):
        """Für den Trainingsschritt mit N Tokens. Die Plätze für die Merkmale gehören dem Wald."""
        if not hasattr(self, "merk") or any(len(q) < N for q in self.merk.values()):
            self.merk = {a: torch.empty(N, ckern.D) for a in self.arten}
        z, f = len(self.baeume), lambda i: (ctypes.c_long * 8)(*(ARTEN.index(b[i]) for b in self.baeume))
        return BrutC(z, (ctypes.c_void_p * 8)(*(ctypes.addressof(b[2].rea) for b in self.baeume)), f(0), f(1), self.tafel.data_ptr(), (ctypes.c_void_p * len(ARTEN))(*(self.merk[a].data_ptr() if a in self.merk else None for a in ARTEN)))

    def gewichte(self):
        return tuple(sum(z) for z in zip(*(b[2].gewichte() for b in self.baeume)))

    def schluss(self):
        for b in self.baeume:
            b[2].schluss()

    def als_wald(self):
        """Nach schluss(): dieselben Blöcke als Keimwald, der sich speichern lässt, weiterlernt und antwortet. Der Brutwald ist danach leer, weil beide zusammen oft nicht in den Speicher passen."""
        namen, arten, keime = dict(zustand="n", paar="p"), [], []
        while self.baeume:
            ruf, ein, r = self.baeume.pop(0)
            arten.append((namen[ruf], 0, dict(zustand=0, vor=1)[ein])); keime.append(r.als_keim())
            del r
        return Wald.aus(dict(arten=arten, tafeln=[None] * len(arten), tau=1.0, v=None, taf=self.tafel, null=1, baeume=keime))

    def forward(self, h, tok):
        f = h.reshape(-1, ckern.D)
        s = (f.square().mean(-1, keepdim=True) + 1e-5).sqrt()
        n = (f / s).contiguous()
        m, aus = {a: merkmal(a, tok, self.tafel, n) for a in self.arten | {"zustand"}}, n.clone()
        for ruf, ein, r in self.baeume:
            r.wende_an(m[ein], m[ruf], aus)
        return (aus * s).view_as(h)


class TokenLM(nn.Module):
    """Wie NanoLM, aber mit ganzen GPT-2-Tokens und zweistufiger Ausgabe (netz/ausgabe_token.c). Tokens sind hier Ränge, siehe training/stufen.py.
    Trainiert wird in C (training/schritt_token.c), diese Klasse liefert Startwerte und wertet aus."""

    K0, GR, S, U, D = ckern.K0, ckern.GR, ckern.S, ckern.U, ckern.D

    def __init__(self, schichten=2, leer=None, streuung=0.1, folgen=(0, 0), bloecke=(0, 0)):
        """folgen: (Anzahl Tabellen, Bits) für den kurzen Blick, bloecke: (grobe Gruppen, Blöcke je Gruppe) der Blockschicht. (0, 0) = ohne."""
        super().__init__()
        K1, D = self.K0 + self.GR, self.D
        self.fol = tuple(folgen)
        if folgen[0]:
            self.folgen = nn.Parameter(torch.zeros(folgen[0] << folgen[1], D), requires_grad=False)
            self.register_buffer("folgen_v", torch.zeros(folgen[0] << folgen[1]))        # gehört zum Lernen, wird gespeichert, damit man weiterlernen kann
        self.ein = nn.Parameter(torch.randn(self.K0 + self.GR * self.S, D) * streuung)
        self.schichten = nn.Sequential(*[m for _ in range(schichten) for m in (NanoAttention(), NanoNetz())])
        self.p1 = nn.Parameter(torch.zeros(K1 * D + K1))
        self.w2 = nn.Parameter(torch.zeros(self.GR * (self.S + self.U), D))          # hinter den Tokens stehen die Untergruppen (dritte Stufe)
        self.b2 = nn.Parameter(torch.zeros(self.GR * (self.S + self.U)))
        self.kopie = Kopierblick()
        self.bloecke = Bloecke(*bloecke) if bloecke[0] else None
        if leer is not None:                            # Plätze ohne Token
            self.b2.data[: self.GR * self.S][leer] = -30.0

    def feste_gewichte(self):
        """Nur was rechnet: Schichten, Stufe 1 der Ausgabe, Kopierblick. Tabellen (Token-Vektoren, Stufe 2, kurzer Blick) zählen nicht."""
        return self.gewichte_je_token(False)

    def gewichte_je_token(self, nur_benutzte=True):
        """Wie viele feste Gewichte ein Token wirklich benutzt. Nur in der Blockschicht ist das weniger als alle."""
        n = sum(p.numel() for p in (*self.schichten.parameters(), self.p1, *self.kopie.parameters()))
        return n + (self.bloecke.gewichte()[nur_benutzte] if self.bloecke else 0)

    def eingang(self, x):
        h, (n, bits) = self.ein[x], self.fol
        return h + self.folgen[zeilen(x, n, bits) + torch.arange(n) * 2**bits].sum(-2) if n else h

    def zustand(self, x):
        h = self.schichten(self.eingang(x))
        h = (self.bloecke(h, x) if isinstance(self.bloecke, (Wald, Brutwald)) else self.bloecke(h)) if self.bloecke else h
        return h / (h.square().mean(-1, keepdim=True) + 1e-5).sqrt()

    def stufe1(self, n):
        w, b = self.p1.split([self.p1.numel() - self.K0 - self.GR, self.K0 + self.GR])
        return (n @ w.view(-1, self.D).T + b).log_softmax(-1)

    def verluste(self, x, y):
        """Verlust jedes Ziels y nach dem Lesen von x. Formen (B, T)."""
        n = self.zustand(x)
        g, platz = (y - self.K0).div(self.S, rounding_mode="floor"), (y - self.K0) % self.S
        lp = self.stufe1(n).gather(-1, torch.where(y < self.K0, y, self.K0 + g)[..., None])[..., 0]
        selten = y >= self.K0
        def stufe(ab, anzahl, ziel):                        # log p(ziel) unter den Zeilen ab, ab+1, ... von w2
            z = ab[:, None] + torch.arange(anzahl)
            return (torch.einsum("nsd,nd->ns", self.w2[z], n[selten]) + self.b2[z]).log_softmax(-1).gather(-1, ziel[:, None])[:, 0]
        gs, ps = g[selten], platz[selten]
        if self.U:
            W = self.S // self.U
            l2 = stufe(self.GR * self.S + gs * self.U, self.U, ps // W) + stufe(gs * self.S + ps // W * W, W, ps % W)
        else:
            l2 = stufe(gs * self.S, self.S, ps)
        lp = lp.masked_scatter(selten, lp[selten] + l2)
        a0, a = self.kopie(n)
        return -(a0 * lp.exp() + (a * (x[:, None, :] == y[..., None])).sum(-1) + 1e-30).log()

    def verteilung(self, x):
        """Wahrscheinlichkeiten aller Ränge nach dem letzten Token von x (B, T)."""
        n = self.zustand(x)
        a0, a = self.kopie(n, nur_letzte=True)
        l1, n = self.stufe1(n[:, -1]), n[:, -1]
        z, u = (n @ self.w2.T + self.b2).split([self.GR * self.S, self.GR * self.U], -1)
        l2 = z.unflatten(-1, (self.GR, self.S)).log_softmax(-1) if not self.U else (z.unflatten(-1, (self.GR, self.U, -1)).log_softmax(-1) + u.unflatten(-1, (self.GR, self.U, 1)).log_softmax(-2)).flatten(-2)
        netz = torch.cat([l1[..., : self.K0], (l1[..., self.K0 :, None] + l2).flatten(-2)], -1).exp()
        return (a0 * netz).scatter_add(-1, x, a[:, 0])
