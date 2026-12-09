"""ATTENTION / KONTEXT, Merkmale (merkmale.c): feste Vektoren aus dem Token und seinen Vorgängern, nach denen Blöcke gewählt werden und mit denen sie rechnen."""
import torch

from ckern import D, lade, ptr, zahlen

C = lade(__file__, "merkmale")
ARTEN = ("zustand", "paar", "drei", "lang", "vor", "token", "token1", "vor2", "zufall")                 # wie in merkmale.c


def tafel(ein, gewicht):
    """Vektoren der Tokens (V, D), gedreht auf ihre Hauptachsen und auf mittlere Größe 1 in den ersten 64 Zahlen gebracht. gewicht: wie oft jedes Token vorkommt."""
    g = (gewicht / gewicht.sum())[:, None].to(ein.dtype)
    z = ein - (g * ein).sum(0)
    z = z @ torch.linalg.eigh(z.T @ (g * z))[1].flip(1)
    return (z / (g * z[:, :D // 2].square()).sum(0).mean().sqrt()).float().contiguous()


def merkmal(art, tok, taf, n):
    """art: Name aus ARTEN, tok: Ränge (B, T), n: normierte Endzustände (B * T, D)."""
    if art == "zustand":
        return n
    aus, tok = torch.empty_like(n), tok.to(torch.uint16).contiguous()
    C.mer_alle(*zahlen(torch.get_num_threads(), ARTEN.index(art), *tok.shape), ptr(tok), ptr(taf), ptr(n), ptr(aus))
    return aus
