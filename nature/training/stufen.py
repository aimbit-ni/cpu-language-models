"""Text der Geschichten (TinyStories) mit GPT-2-Tokens: Trainingstext, Ränge, Stücke und die 64 Testgeschichten.

Die Dateien macht ../shared/prepare.py: ../data/train.u16 und ../data/panel/heldout.*. Gespeichert ist 0 ein Ende, 1 ein Anfang, sonst GPT-2 + 2.
Gelernt wird auf Rängen: 0..K0-1 sind die häufigsten Tokens, danach GR Gruppen zu S Plätzen (ckern.py) mit Tokens, die in ähnlicher Umgebung stehen.
Die Statistik bestimmt nur diese Anordnung. Keine gezählte Wahrscheinlichkeit geht in das Modell ein.
"""
import threading
from pathlib import Path

import numpy as np
import torch

from modell import TokenLM

HIER = Path(__file__).resolve().parent.parent
DATEN, ABLAGE = HIER.parent / "data", HIER / "models"
ENDE, V = 50256, 50257
K0, GR, S, U = TokenLM.K0, TokenLM.GR, TokenLM.S, TokenLM.U


def gpt2_ids(x):
    """Gespeicherte Nummern -> GPT-2. Der Anfang direkt hinter einem Ende entfällt."""
    x = np.asarray(x).astype(np.int64)
    weg = np.zeros(len(x), bool)
    weg[1:] = (x[1:] == 1) & (x[:-1] == 0)
    return np.where(x < 2, ENDE, x - 2)[~weg]


def halbiere(f, idx, tiefe, aus):
    """Teilt Tokens immer wieder in zwei gleich große Hälften entlang ihrer stärksten gemeinsamen Richtung."""
    if tiefe == 0:
        aus.append(idx)
        return
    z = f[idx] - f[idx].mean(0)
    r = torch.linalg.eigh(z.T @ z)[1][:, -1]
    o = idx[torch.argsort(z @ r)]
    h = (len(o) + 1) // 2
    halbiere(f, o[:h], tiefe - 1, aus)
    halbiere(f, o[h:], tiefe - 1, aus)


def ordne(x, v=V, vorne=(), umfeld=1024):
    """rang[Nummer] für v Tokens, aus einem Stück Text x. vorne: diese Nummern gehören auf jeden Fall zu den häufigen."""
    c = np.bincount(x, minlength=v)
    haeufig = np.argsort(-c, kind="stable")
    if len(vorne):
        haeufig = np.concatenate([vorne, haeufig[~np.isin(haeufig, vorne)]])
    platz = np.full(v, umfeld)
    platz[haeufig[:umfeld]] = np.arange(umfeld)
    teile = []
    for a, b in ((x[1:], x[:-1]), (x[:-1], x[1:])):      # Nachbar davor und danach
        n = np.bincount(a * (umfeld + 1) + platz[b], minlength=v * (umfeld + 1)).reshape(v, -1)[:, :umfeld].astype(np.float32)
        f = np.sqrt(n / np.maximum(n.sum(1, keepdims=True), 1))
        teile.append(f - f[c > 20].mean(0))
    f = torch.from_numpy(np.concatenate(teile, 1)) * torch.from_numpy(np.minimum(c / 20, 1).astype(np.float32))[:, None]
    torch.manual_seed(0)
    u, s, _ = torch.svd_lowrank(f, 48)
    gruppen = []
    teile = GR * max(U, 1)                                # mit dritter Stufe gleich bis zu den Untergruppen teilen
    halbiere(u * s, torch.from_numpy(haeufig[K0:].copy()), teile.bit_length() - 1, gruppen)
    rang = np.empty(v, np.int64)
    rang[haeufig[:K0]] = np.arange(K0)
    for g, idx in enumerate(gruppen):
        assert len(idx) <= S // max(U, 1)
        rang[idx.numpy()] = K0 + g * (S // max(U, 1)) + np.arange(len(idx))
    return rang


def raenge(ids=20_000_000):
    """rang[GPT-2-Nummer], aus dem Anfang des Trainingstexts. Wird gespeichert."""
    ziel = ABLAGE / f"raenge_{K0}_{GR}_{S}.npy"
    if ziel.exists():
        return np.load(ziel)
    rang = ordne(gpt2_ids(np.memmap(DATEN / "train.u16", dtype="<u2", mode="r")[:ids]))
    ABLAGE.mkdir(exist_ok=True)
    np.save(ziel, rang)
    return rang


def leere_plaetze(rang):
    voll = np.zeros(GR * S, bool)
    voll[rang[rang >= K0] - K0] = True
    return torch.from_numpy(~voll)


def text(rang, ids, ab=0):
    """`ids` Tokens des Trainingstexts ab Stelle `ab` als uint16-Ränge."""
    tab = np.concatenate([[rang[ENDE], 0], rang[:ENDE]]).astype(np.uint16)
    quelle, aus = np.memmap(DATEN / "train.u16", dtype="<u2", mode="r"), []
    assert ab + ids <= len(quelle), f"der Trainingstext hat nur {len(quelle):,} Tokens"
    for a in range(ab, ab + ids, 1 << 24):
        x = np.asarray(quelle[a:min(a + (1 << 24), ab + ids)])
        aus.append(tab[x[x != 1]])                       # ein Anfang steht immer hinter einem Ende
    return np.concatenate(aus)


class Stuecke:
    """Gibt Anfänge von Stücken aus, jedes genau einmal, bevor sich Text wiederholt.
    ende: Rang des Ende-Tokens. Dann beginnt ein Stück, wenn es geht, am Anfang einer Geschichte statt mitten darin, wie im Test.
    Stücke überlappen sich dann, rund 15 % der Stellen kommen zweimal dran. einmal: Stücke, die sich mit dem vorigen überlappen, fallen weg. Nötig, wenn neue Stücke als Prüftext für das bisher Gelernte dienen."""

    def __init__(self, laenge, ctx, seed=0, text=None, ende=None, einmal=False):
        self.ctx, self.rng, self.vorrat = ctx, np.random.default_rng(seed), np.empty(0, np.int64)
        self.start = np.arange((laenge - 1) // ctx) * ctx
        if ende is not None:
            anf = np.concatenate([[0], np.flatnonzero(text == ende)])            # das Ende der vorigen Geschichte ist der Anfang der nächsten
            vor = anf[np.searchsorted(anf, self.start, side="right") - 1]      # letzter Geschichtsanfang davor
            self.start = np.unique(np.where(self.start - vor < ctx, vor, self.start))
            self.start = self.start[self.start < laenge - ctx - 1]
            if einmal:
                behalte, bis = [], 0
                for a in self.start.tolist():
                    if a >= bis:
                        behalte.append(a); bis = a + ctx
                self.start = np.array(behalte)
        self.n = len(self.start)

    def hole(self, b):
        if len(self.vorrat) < b:
            self.vorrat = np.concatenate([self.vorrat, self.start[self.rng.permutation(self.n)]])
        a, self.vorrat = self.vorrat[:b], self.vorrat[b:]
        return a

class Strom:
    """Stücke aus einem Teil des Trainingstexts, den der Kern nie gelesen hat, jedes höchstens einmal (für Keimwald und Brutreaktor).
    Neuer Text ist dort zugleich der Prüftext der Blöcke, deshalb dürfen sich Stücke nicht überlappen."""

    def __init__(self, rang, ab, ids, ctx=512, seed=0):
        self.text = text(rang, ids, ab)
        self.st, self.faden = Stuecke(len(self.text), ctx, seed, self.text, int(rang[ENDE]), einmal=True), threading.Thread(target=lambda: None)
        self.faden.start()
        self.gegeben = 0

    def hole(self, b):
        self.gegeben += b
        return self.text, self.st.hole(b)

    def stand(self):
        """So viele Stücke wurden ausgegeben. Mehr als st.n hieße, dass sich Text wiederholt."""
        return self.gegeben


def geschichten(name="heldout"):
    """Die 64 Testgeschichten in GPT-2-Nummern, jede beginnt und endet mit ENDE."""
    i = np.fromfile(DATEN / f"panel/{name}.u32", dtype="<u4")
    o = np.fromfile(DATEN / f"panel/{name}.offsets", dtype="<u8").astype(int)
    return [gpt2_ids(i[a:b]) for a, b in zip(o[:-1], o[1:])]


@torch.no_grad()
def verlust(m, rang, texte):
    """Mittlerer Loss je Token in nats über alle Ziele, jeder Text für sich (das erste Token ist kein Ziel). texte: GPT-2-Nummern."""
    r = torch.from_numpy(rang)
    v = [m.verluste(x[None, :-1], x[None, 1:])[0].double() for x in (r[torch.as_tensor(t, dtype=torch.long)] for t in texte)]
    return float(torch.cat(v).mean()), sum(len(x) for x in v)


def dev(rang, anzahl=256, ctx=512):
    """Stücke vom Ende des Trainingstexts. Kern und Wälder lesen sie nie, sie dienen nur der Meldung während eines Laufs."""
    q = np.memmap(DATEN / "train.u16", dtype="<u2", mode="r")
    x = gpt2_ids(q[len(q) - 2 * anzahl * ctx:])
    return [x[i * ctx:(i + 1) * ctx + 1] for i in range(anzahl)]
