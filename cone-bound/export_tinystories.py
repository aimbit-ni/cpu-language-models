#!/usr/bin/env python3
"""Export released TinyStories-{1M,3M,8M,33M} weights + GPT-2 BPE into a flat binary for story_cone."""

import argparse
import json
import struct
import unicodedata
from pathlib import Path

import numpy as np
import torch

MODELS = {
    "1m": ("roneneldan/TinyStories-1M", 64, 8),
    "3m": ("roneneldan/TinyStories-3M", 128, 8),
    "8m": ("roneneldan/TinyStories-8M", 256, 8),
    "33m": ("roneneldan/TinyStories-33M", 768, 4),
}


def resolve_source(size: str, source: Path | None) -> tuple[Path, Path]:
    repo_id, _, _ = MODELS[size]
    if source is not None and source.exists():
        tok_path = source / "tokenizer.json"
        if not tok_path.exists():
            # TinyStories-3M shares the exact GPT-2 tokenizer with 1M/8M/33M.
            sibling = source.parent / "TinyStories-1M" / "tokenizer.json"
            if sibling.exists():
                tok_path = sibling
        if tok_path.exists():
            return source, tok_path
    from huggingface_hub import hf_hub_download
    cfg_p = Path(hf_hub_download(repo_id, "config.json"))
    hf_hub_download(repo_id, "pytorch_model.bin")
    try:
        tok_p = Path(hf_hub_download(repo_id, "tokenizer.json"))
    except Exception:
        tok_p = Path(hf_hub_download("roneneldan/TinyStories-1M", "tokenizer.json"))
    return cfg_p.parent, tok_p


def build_bpe_blob(tok_path: Path) -> bytes:
    t = json.loads(tok_path.read_text())["model"]
    seen = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    decode = {chr(i): i for i in seen}
    for j, i in enumerate(sorted(set(range(256)) - set(seen))):
        decode[chr(256 + j)] = i
    vocab = t["vocab"]
    tokens = [b""] * 50257
    for k, i in vocab.items():
        if i != 50256:
            tokens[i] = bytes(decode[c] for c in k)
    assert len(tokens) == 50257 and all(tokens[:-1])

    def cls(cp: int) -> int:
        c = chr(cp)
        x = unicodedata.category(c)[0]
        return 1 if x == "L" else 2 if x == "N" else 3 if c.isspace() else 0

    parts = [bytes(map(cls, range(0x110000)))]
    for val in tokens:
        parts.append(bytes([len(val)]) + val)
    assert len(t["merges"]) == 50000
    for j, m in enumerate(t["merges"]):
        a, b = m.split()
        assert vocab[a + b] == 256 + j
        parts.append(struct.pack("<HH", vocab[a], vocab[b]))
    return b"".join(parts)


def export_one(size: str, source: Path | None, out_dir: Path) -> Path:
    _, exp_d, exp_l = MODELS[size]
    src_dir, tok_path = resolve_source(size, source)
    cfg = json.loads((src_dir / "config.json").read_text())
    d, l = int(cfg["hidden_size"]), int(cfg["num_layers"])
    assert (d, l) == (exp_d, exp_l), f"unexpected shape {(d, l)} vs {(exp_d, exp_l)}"
    assert cfg["vocab_size"] == 50257 and cfg["max_position_embeddings"] == 2048

    w = torch.load(src_dir / "pytorch_model.bin", map_location="cpu", weights_only=True)
    assert "lm_head.weight" not in w or torch.equal(w["lm_head.weight"], w["transformer.wte.weight"])

    def get(k: str) -> np.ndarray:
        return np.ascontiguousarray(w["transformer." + k].float().numpy(), dtype="<f4")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"tinystories-{size}.tsbin"
    bpe_blob = build_bpe_blob(tok_path)

    with open(out_path, "wb") as f:
        # 64-byte aligned header: magic (8B), V, D, L, T, bpe_offset (uint64), reserved
        header = struct.pack("<8sIIIIQ32s", b"TSCONE01", 50257, d, l, 2048, 0, b"\x00" * 32)
        assert len(header) == 64
        f.write(header)
        get("wte.weight").tofile(f)
        get("wpe.weight").tofile(f)
        for i in range(l):
            for ln in ("ln_1", "ln_2"):
                for part in ("weight", "bias"):
                    get(f"h.{i}.{ln}.{part}").tofile(f)
            # Concatenate q, k, v into [3*D, D]
            qkv = np.concatenate(
                [get(f"h.{i}.attn.attention.{p}_proj.weight") for p in ("q", "k", "v")],
                axis=0,
            )
            np.ascontiguousarray(qkv, dtype="<f4").tofile(f)
            get(f"h.{i}.attn.attention.out_proj.weight").tofile(f)
            get(f"h.{i}.attn.attention.out_proj.bias").tofile(f)
            get(f"h.{i}.mlp.c_fc.weight").tofile(f)
            get(f"h.{i}.mlp.c_fc.bias").tofile(f)
            get(f"h.{i}.mlp.c_proj.weight").tofile(f)
            get(f"h.{i}.mlp.c_proj.bias").tofile(f)
        get("ln_f.weight").tofile(f)
        get("ln_f.bias").tofile(f)
        bpe_offset = f.tell()
        f.write(bpe_blob)
        f.seek(0)
        f.write(struct.pack("<8sIIIIQ32s", b"TSCONE01", 50257, d, l, 2048, bpe_offset, b"\x00" * 32))

    mb = out_path.stat().st_size / (1024 * 1024)
    print(f"exported {size} (D={d}, L={l}) -> {out_path} ({mb:.2f} MiB)", flush=True)
    return out_path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--size", choices=["1m", "3m", "8m", "33m", "all"], default="1m")
    ap.add_argument("--source", type=Path, help="optional local model folder (or parent folder for --size all)")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "models")
    args = ap.parse_args()

    sizes = ["1m", "3m", "8m", "33m"] if args.size == "all" else [args.size]
    for s in sizes:
        src = args.source
        if src is not None and args.size == "all":
            cand = src / f"TinyStories-{s.upper()}"
            src = cand if cand.exists() else None
        export_one(s, src, args.out)


if __name__ == "__main__":
    main()
