"""Ablage der Modelle: models/NAME.pt (Gewichte und Anordnung der Tokens) und models/NAME.json (Einstellungen und Messwerte)."""
import json
import os
from pathlib import Path

ORT = Path(__file__).resolve().parent / "models"


def weg(name):
    return ORT / f"{name}.json"


def oeffne(name):
    """Liest die Einstellungen und stellt die Breiten ein. Muss vor dem Laden des Modells (ckern) laufen."""
    if not weg(name).exists():
        raise SystemExit(f"Es gibt kein Modell {name} in {ORT}.")
    w = json.loads(weg(name).read_text())
    os.environ |= {"BREITE": str(w["breite"]), "MLP_BREITE": str(w["mlp"]), "AUSGABE": w["ausgabe"]}
    return w


def lade(name, w):
    import torch
    from modell import TokenLM, Wald
    from training.stufen import leere_plaetze
    d = torch.load(weg(name).with_suffix(".pt"), weights_only=True, mmap=True)
    rang = d["rang"].numpy()
    m = TokenLM(w["schichten"], leere_plaetze(rang))
    m.load_state_dict(d["modell"], assign=True)
    if "wald" in d:
        m.bloecke = Wald.aus(d["wald"])
    return m.eval(), rang


def sichere(name, modell, rang, w):
    """Alles entsteht erst daneben und wird am Ende umbenannt: Bricht der Lauf ab, bleibt der alte Stand ganz."""
    import torch
    from modell import Wald
    ORT.mkdir(exist_ok=True)
    d = dict(modell=modell.state_dict(), rang=torch.from_numpy(rang)) | (dict(wald=modell.bloecke.fest()) if isinstance(modell.bloecke, Wald) else {})
    torch.save(d, weg(name).with_suffix(".halb"))
    weg(name).with_suffix(".halb").replace(weg(name).with_suffix(".pt"))
    weg(name).write_text(json.dumps(w, indent=1))
