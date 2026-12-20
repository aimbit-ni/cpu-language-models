#!/usr/bin/env python3
"""Export LiquidAI LFM2.5 (e.g. LFM2.5-350M or local checkpoint) to LFMF v3 for the pure-CPU NEON engine."""

import argparse
import json
import struct
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoTokenizer

MAGIC = b"LFMF"
VERSION = 3


def quantize_q4_g64(w: np.ndarray) -> bytes:
    assert w.ndim == 2
    r, c = w.shape
    assert c % 64 == 0
    ng = c // 64
    wg = w.reshape(r, ng, 64).astype(np.float32, copy=False)
    wmin = wg.min(axis=-1)
    wmax = wg.max(axis=-1)
    scale = (wmax - wmin) / 15.0
    inv_scale = np.where(scale > 1e-12, 1.0 / scale, 0.0)
    q = np.clip(np.rint((wg - wmin[..., None]) * inv_scale[..., None]), 0, 15).astype(np.uint8)
    packed = (q[..., 0::2] | (q[..., 1::2] << 4)).astype(np.uint8)
    dt = np.dtype([("qs", np.uint8, 32), ("scale_f16", np.uint16), ("min_f16", np.uint16)], align=False)
    out = np.empty((r, ng), dtype=dt)
    out["qs"] = packed
    out["scale_f16"] = scale.astype(np.float16).view(np.uint16)
    out["min_f16"] = wmin.astype(np.float16).view(np.uint16)
    return out.tobytes()


def build_balanced_mip_wh25(embed_f32: np.ndarray, tok, n_clusters: int = 256, n_hot: int = 1024,
                            n_iters: int = 15, seed: int = 42):
    t0 = time.perf_counter()
    v, d = embed_f32.shape
    mean = embed_f32.mean(axis=0, dtype=np.float64).astype(np.float32)

    hot_set = set(range(min(n_hot, v)))
    if tok.eos_token_id is not None:
        hot_set.add(int(tok.eos_token_id))
    for s in [
        "{", "}", "[", "]", ":", ",", '"', '":', '",', '"}', "}}", "```", "json",
        "\n", " ", ".", "?", "!", "(", ")", "=", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    ]:
        for tid in tok.encode(s, add_special_tokens=False):
            hot_set.add(int(tid))
    hot_ids = np.array(sorted(hot_set), dtype=np.int32)

    x = torch.from_numpy((embed_f32 - mean[None, :]).astype(np.float32))
    xn = x / x.norm(dim=1, keepdim=True).clamp_min(1e-8)
    rng = np.random.default_rng(seed)
    cu = xn[rng.choice(v, size=n_clusters, replace=False)].clone()

    for _ in range(n_iters):
        assign = torch.empty(v, dtype=torch.long)
        for s in range(0, v, 16384):
            e = min(v, s + 16384)
            assign[s:e] = (xn[s:e] @ cu.t()).argmax(dim=1)
        new_c = torch.zeros_like(cu)
        new_c.index_add_(0, assign, xn)
        counts = torch.bincount(assign, minlength=n_clusters)
        empty = counts == 0
        if empty.any():
            ridx = rng.choice(v, size=int(empty.sum().item()), replace=False)
            new_c[empty] = xn[ridx]
        cu = new_c / new_c.norm(dim=1, keepdim=True).clamp_min(1e-8)

    assign_np = np.empty(v, dtype=np.int32)
    for s in range(0, v, 16384):
        e = min(v, s + 16384)
        assign_np[s:e] = (xn[s:e] @ cu.t()).argmax(dim=1).numpy()

    assign_t = torch.from_numpy(assign_np).long()
    c_mip = torch.zeros(n_clusters, d, dtype=torch.float32)
    c_mip.index_add_(0, assign_t, x)
    counts_f = torch.bincount(assign_t, minlength=n_clusters).float().clamp_min(1.0)
    c_mip = c_mip / counts_f.unsqueeze(1)

    order = np.argsort(assign_np, kind="stable").astype(np.int32)
    counts_np = np.bincount(assign_np[order], minlength=n_clusters).astype(np.int32)
    offsets = np.zeros(n_clusters + 1, dtype=np.int32)
    np.cumsum(counts_np, out=offsets[1:])

    centroids_f16 = c_mip.numpy().astype(np.float16)
    print(
        f"  built MIP-{n_clusters} + {len(hot_ids)} hot anchors in {time.perf_counter()-t0:.2f}s "
        f"(cluster sizes min={counts_np.min()}, med={int(np.median(counts_np))}, max={counts_np.max()})",
        flush=True,
    )
    return mean, centroids_f16, offsets, order, hot_ids


def resolve_model_dir(source: str) -> Path:
    p = Path(source).expanduser()
    if p.exists():
        return p
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(source))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", default="LiquidAI/LFM2.5-350M",
                    help="local checkpoint folder or Hugging Face repo ID")
    ap.add_argument("--out", type=Path,
                    default=Path(__file__).resolve().parent / "models" / "lfm25-350m.lfmf")
    args = ap.parse_args()

    model_dir = resolve_model_dir(args.source)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((model_dir / "config.json").read_text())
    tok = AutoTokenizer.from_pretrained(str(model_dir))

    d = int(cfg["hidden_size"])
    l = int(cfg["num_hidden_layers"])
    h = int(cfg["num_attention_heads"])
    kv = int(cfg["num_key_value_heads"])
    hd = d // h
    v = int(cfg["vocab_size"])
    conv_k = int(cfg["conv_L_cache"])
    rope_theta = float(cfg["rope_parameters"]["rope_theta"])
    rms_eps = float(cfg["norm_eps"])
    layer_types = [1 if t == "full_attention" else 0 for t in cfg["layer_types"]]
    n_clusters = 256

    sf_path = model_dir / "model.safetensors"
    t0 = time.perf_counter()
    with safe_open(str(sf_path), framework="pt") as f:
        inter = int(f.get_tensor("model.layers.0.feed_forward.w1.weight").shape[0])
        embed_f32 = f.get_tensor("model.embed_tokens.weight").float().numpy()
        emb_norm = f.get_tensor("model.embedding_norm.weight").float().numpy()

        emb_mean, centroids_f16, offsets, order, hot_ids = build_balanced_mip_wh25(
            embed_f32, tok, n_clusters=n_clusters
        )
        n_hot = len(hot_ids)
        hot_q4 = quantize_q4_g64(embed_f32[hot_ids])
        lm_head_reordered_q4 = quantize_q4_g64(embed_f32[order])
        embed_f16 = embed_f32.astype(np.float16)

        with open(args.out, "wb") as out:
            hdr = struct.pack(
                "<4s11I2f", MAGIC, VERSION, d, l, h, kv, hd, inter, v, conv_k,
                n_clusters, n_hot, rope_theta, rms_eps
            )
            out.write(hdr)
            out.write(bytes(layer_types))
            pos = out.tell()
            if pos % 64 != 0:
                out.write(b"\x00" * (64 - (pos % 64)))

            out.write(embed_f16.tobytes())
            out.write(emb_norm.astype(np.float32).tobytes())
            out.write(emb_mean.astype(np.float32).tobytes())
            out.write(centroids_f16.tobytes())
            out.write(offsets.astype(np.int32).tobytes())
            out.write(order.astype(np.int32).tobytes())
            out.write(hot_ids.astype(np.int32).tobytes())
            out.write(hot_q4)
            out.write(lm_head_reordered_q4)

            for i in range(l):
                pfx = f"model.layers.{i}"
                out.write(f.get_tensor(f"{pfx}.operator_norm.weight").float().numpy().tobytes())
                out.write(f.get_tensor(f"{pfx}.ffn_norm.weight").float().numpy().tobytes())
                if layer_types[i] == 0:
                    in_proj = f.get_tensor(f"{pfx}.conv.in_proj.weight").float().numpy()
                    conv_w = f.get_tensor(f"{pfx}.conv.conv.weight").float().numpy().reshape(d, conv_k)
                    out_proj = f.get_tensor(f"{pfx}.conv.out_proj.weight").float().numpy()
                    out.write(conv_w.astype(np.float32).tobytes())
                    out.write(quantize_q4_g64(in_proj))
                    out.write(quantize_q4_g64(out_proj))
                else:
                    wq = f.get_tensor(f"{pfx}.self_attn.q_proj.weight").float().numpy()
                    wk = f.get_tensor(f"{pfx}.self_attn.k_proj.weight").float().numpy()
                    wv = f.get_tensor(f"{pfx}.self_attn.v_proj.weight").float().numpy()
                    wo = f.get_tensor(f"{pfx}.self_attn.out_proj.weight").float().numpy()
                    qn = f.get_tensor(f"{pfx}.self_attn.q_layernorm.weight").float().numpy()
                    kn = f.get_tensor(f"{pfx}.self_attn.k_layernorm.weight").float().numpy()
                    out.write(qn.astype(np.float32).tobytes())
                    out.write(kn.astype(np.float32).tobytes())
                    out.write(quantize_q4_g64(np.concatenate([wq, wk, wv], axis=0)))
                    out.write(quantize_q4_g64(wo))

                out.write(quantize_q4_g64(f.get_tensor(f"{pfx}.feed_forward.w1.weight").float().numpy()))
                out.write(quantize_q4_g64(f.get_tensor(f"{pfx}.feed_forward.w3.weight").float().numpy()))
                out.write(quantize_q4_g64(f.get_tensor(f"{pfx}.feed_forward.w2.weight").float().numpy()))

    sz = args.out.stat().st_size / (1024 * 1024)
    print(f"exported {model_dir.name} (D={d}, L={l}, V={v}) -> {args.out} ({sz:.1f} MiB) in {time.perf_counter()-t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
