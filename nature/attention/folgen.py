"""ATTENTION, kurzer Blick (folgen.c): welche Tabellenzeilen zu den letzten 2, 3, ... Tokens gehören. Hier zum Auswerten in PyTorch."""
import torch

M1, M2 = 0x9E3779B97F4A7C15 - 2**64, 0xD6E8FEB86659FD93 - 2**64


def zeilen(x, n, bits):
    """x: Ränge (B, T). Zeile in Tabelle k für die letzten k+2 Tokens: (B, T, n)."""
    h, aus = x.long() + 1, []
    for k in range(n):
        vor = torch.zeros_like(h)
        vor[:, k + 1:] = x[:, : x.shape[1] - k - 1] + 1
        h = (h ^ ((h >> 29) & (2**35 - 1))) * M1 + vor
        aus.append(((h * M2) >> (64 - bits)) & (2**bits - 1))
    return torch.stack(aus, -1)
