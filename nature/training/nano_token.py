"""TRAINING mit ganzen Tokens in C (schritt_token.c). PyTorch liefert nur die Startwerte und wertet aus."""
import ctypes

import torch

from ckern import lade, ptr, zahlen
from modell import TokenLM

C = lade(__file__, "schritt_token", "attention/nano.c", "netz/nano.c", "attention/kopie.c", "netz/ausgabe_token.c", "attention/folgen.c", "netz/bloecke.c", "netz/geloest.c", "netz/keim.c", "netz/reaktor.c", "attention/merkmale.c", "netz/fest.c")
C.schritt_token.restype = ctypes.c_float


def mitte(m):
    """Zieht den Teil ab, den alle Zeilen der Stufe 1 der Ausgabe gemeinsam haben. Im Softmax hebt er sich weg, am Modell ändert sich nichts. Bei lange trainierten Kernen ist er groß, und die Ausgabe in halber Genauigkeit (Keimwald, Brutreaktor) rechnet sonst falsch."""
    k = m.p1.numel() // (m.D + 1)
    w, b = m.p1.data[: k * m.D].view(k, m.D), m.p1.data[k * m.D:]
    w -= w.mean(0); b -= b.mean()


class TokenTrainer:
    def __init__(self, raenge, kerne=1, seed=0, schichten=6, ctx=256, leer=None, streuung=0.1, maske=None, gelernt=None, folgen=(0, 0), bloecke=(0, 0)):
        """raenge: Trainingstext als uint16-Ränge (torch oder numpy). maske: uint8 je Token, 1 = zählt als Ziel. gelernt: Gewichte eines fertigen Modells, von dort geht es weiter."""
        torch.manual_seed(seed)
        self.modell, self.kerne, self.nr, self.ctx, self.schichten = TokenLM(schichten, leer, streuung, folgen, bloecke), kerne, 0, ctx, schichten
        self.text, self.maske = torch.as_tensor(raenge), None if maske is None else torch.as_tensor(maske)
        assert self.maske is None or (self.maske.dtype == torch.uint8 and len(self.maske) == len(self.text))
        m = self.modell
        if gelernt is not None:
            m.load_state_dict(gelernt)
            mitte(m)
        self.p = torch.cat([q.detach().flatten() for q in (*m.schichten.parameters(), m.p1, *m.kopie.parameters())])
        assert self.p.numel() == C.tok_groesse(*zahlen(schichten)) and len(m.ein) == C.aust_raenge()
        self.m, self.v = torch.zeros_like(self.p), torch.zeros_like(self.p)
        tab = [m.ein.data, m.w2.data, m.b2.data]
        self.tab = [z for t in tab for z in (t, torch.zeros_like(t), torch.zeros_like(t))]
        self.zeiger = (ctypes.c_void_p * 11)(*[t.data_ptr() for t in self.tab], *([m.folgen.data_ptr(), m.folgen_v.data_ptr()] if folgen[0] else [None, None]))
        self.decay, self.blk = m.schichten[0].decay, m.bloecke.c() if m.bloecke else None

    def schritt(self, start, lr, lr_ein=None, lr_aus=None, g=None, lr_muon=0.0, lr_fol=0.0, lr_blk=0.0, rate_z=0.0, sammeln=None, gel=None, keim=None, brut=None):
        """lr_muon > 0: die Matrizen der Schichten lernen mit Muon statt Adam. g: Tensoren für die Ableitungen (dicht, Eingabe, Stufe 2, Konstanten, Blöcke). Dann wird nichts gelernt."""
        self.nr += 1
        start = torch.as_tensor(start, dtype=torch.int64)
        f = ctypes.c_float
        return C.schritt_token(*zahlen(min(self.kerne, len(start)), len(start), self.ctx, self.schichten), ptr(self.text), None if self.maske is None else ptr(self.maske), *map(ptr, (start, self.p, self.m, self.v)),
                               self.zeiger, ptr(self.decay), f(lr), f(lr if lr_ein is None else lr_ein), f(lr if lr_aus is None else lr_aus), f(lr_muon), ctypes.c_long(self.nr), *zahlen(*self.modell.fol), f(lr_fol),
                               self.blk and ctypes.byref(self.blk), f(lr_blk), f(rate_z), *[ptr(g[i]) if g and i < len(g) else None for i in range(5)], *(map(ptr, sammeln) if sammeln else [None] * 3), gel and ctypes.byref(gel), *zahlen(len(keim) if keim else 0), keim, brut and ctypes.byref(brut))

    def sammle(self, start, n, s, g, gel=None, keim=None):
        """Nur vorwärts und durch die Ausgabe zurück: füllt Endzustände n, 1 / Effektivwert s und die Ableitung g des Loss jedes Tokens nach n (netz/geloest.py). Gelernt wird nichts.
        gel: Geloest.c(), dann gelten dessen Blöcke, und ihre Summen werden gefüllt. keim: Feld von KeimC (netz/keim.py): Dann gelten deren Blöcke, s hat die Form (N, D) und ist ihr Ausgang, g die Ableitung dort."""
        return self.schritt(start, 0.0, sammeln=(n, s, g), gel=gel, keim=keim)

    def brueten(self, start, n, y, g, wald):
        """Wie sammle, aber mit Bäumen, deren Blöcke für sich reifen (modell.Brutwald): n Endzustände, y Ausgang der Blöcke, g Fehler dort (Platz für je N x D)."""
        assert self.maske is None, "der Brutreaktor kennt keine Maske"
        return self.schritt(start, 0.0, sammeln=(n, y, g), brut=wald.c(len(start) * self.ctx))

    def als_modell(self):
        m = self.modell
        torch.nn.utils.vector_to_parameters(self.p.clone(), [*m.schichten.parameters(), m.p1, *m.kopie.parameters()])
        return m                                        # ein, w2 und b2 werden an Ort und Stelle gelernt
