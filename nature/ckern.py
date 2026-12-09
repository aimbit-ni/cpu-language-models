"""Übersetzt und lädt C-Kerne (macOS, clang). Neu übersetzt wird nur nach Änderungen."""
import ctypes
import os
import subprocess
from pathlib import Path

import torch

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")  # auf Kerne verteilen wir selbst


D = int(os.environ.get("BREITE", "128"))                                              # Zahlen im Zustand, Vielfaches von 16
BREITE = int(os.environ.get("MLP_BREITE", "64"))                                     # Neuronen je MLP, Vielfaches von 16
K0, GR, S, U = (*(int(z) for z in os.environ.get("AUSGABE", "512,512,98").split(",")), 0)[:4]   # Ausgabe in Stufen: häufige Tokens, Gruppen, Plätze je Gruppe, Untergruppen je Gruppe (0 = keine dritte Stufe)

ADR = int(os.environ.get("ADRESSE", "0"))                                            # 1: die Adressbits der Attention lesen dieselben Kanäle wie bei Breite 128 (für Netze, die in der Breite gewachsen sind, attention/nano.c)


def lade(neben, name, *dazu):
    """Lädt name.c aus dem Ordner der Datei `neben`, zusammen übersetzt mit weiteren C-Dateien (Pfade ab Projektordner)."""
    src = Path(neben).with_name(name + ".c")
    lib = src.with_name(f"{name}_{D}_{BREITE}_{K0}_{GR}_{S}_{U}.dylib")
    flaggen = [f"-D{n}={w}" for n, w in (("D", D), ("MLP_BREITE", BREITE), ("AUS_K0", K0), ("AUS_GR", GR), ("AUS_S", S), ("AUS_U", U))]
    if ADR and D > 128:
        flaggen, lib = flaggen + ["-DADRESSE=1"], lib.with_name(lib.stem + "_adr.dylib")
    if os.environ.get("MESSEN"):                                                      # Stoppuhren im Trainingsschritt (training/profil_token.py)
        flaggen, lib = flaggen + ["-DMESSEN"], lib.with_name(lib.stem + "_messen.dylib")
    quellen = [src] + [Path(__file__).parent / d for d in dazu]
    if not lib.exists() or lib.stat().st_mtime < max(q.stat().st_mtime for q in quellen + [Path(__file__).parent / h for h in ("cgemeinsam.h", "netz/halb.h", "netz/keim.h")]):
        subprocess.run(["clang", "-O3", "-mcpu=native", "-ffast-math", "-fblocks", "-DACCELERATE_NEW_LAPACK", *flaggen, "-framework", "Accelerate", "-shared", "-o", lib, *quellen], check=True)
    return ctypes.CDLL(str(lib))


def ptr(t):
    """Nur für Tensoren, die der Aufrufer selbst festhält. Ein frisch erzeugter Tensor wäre beim C-Aufruf schon freigegeben."""
    return ctypes.c_void_p(t.data_ptr())


def kopf(*groessen):
    """Erstes Argument jedes Kerns: mehrere Kerne benutzen oder nur einen. Danach die Größen."""
    return [ctypes.c_int(torch.get_num_threads() > 1)] + [ctypes.c_long(n) for n in groessen]


def glocke(u):
    """Wie stark ein Bit mit Vorzeichen-Abstand u lernt: ähnlich der Sigmoid-Ableitung, aber viel billiger."""
    return 0.25 / (1 + 0.125 * u * u) ** 2


def zahlen(*groessen):
    return [ctypes.c_long(n) for n in groessen]


def stuecke(B):
    """Auf wie viele Kerne B Sequenzen verteilt werden."""
    return min(torch.get_num_threads(), B)
