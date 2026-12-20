#!/usr/bin/env python3
"""Interactive multi-turn CPU chat CLI (zero GPU) with incremental KV + gated-conv state reuse."""

import argparse
import ctypes
import time
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent


class LfmStats(ctypes.Structure):
    _fields_ = [
        ("prefill_ms", ctypes.c_double),
        ("decode_ms", ctypes.c_double),
        ("prompt_tokens", ctypes.c_int),
        ("generated_tokens", ctypes.c_int),
        ("decode_steps", ctypes.c_int),
        ("draft_proposed", ctypes.c_int),
        ("draft_accepted", ctypes.c_int),
    ]


def load_lib(lib_path: Path):
    lib = ctypes.CDLL(str(lib_path))
    lib.lfm_create.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    lib.lfm_create.restype = ctypes.c_void_p
    lib.lfm_destroy.argtypes = [ctypes.c_void_p]
    lib.lfm_reset.argtypes = [ctypes.c_void_p]
    lib.lfm_set_params.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.lfm_generate_greedy.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(LfmStats),
    ]
    lib.lfm_generate_greedy.restype = ctypes.c_int
    return lib


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, default=HERE / "models" / "lfm25-350m.lfmf")
    ap.add_argument("--tokenizer", default="LiquidAI/LFM2.5-350M",
                    help="local checkpoint folder or Hugging Face repo ID")
    ap.add_argument("--lib", type=Path, default=HERE / "liblfm_engine.dylib")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--max-ctx", type=int, default=8192)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--nprobe", type=int, default=16)
    ap.add_argument("--suffix-k", type=int, default=0)
    ap.add_argument("--system", default="You are a helpful, concise AI assistant.")
    args = ap.parse_args()

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(str(args.tokenizer))
    lib = load_lib(args.lib)
    eng = lib.lfm_create(str(args.model).encode(), args.threads, args.max_ctx)
    lib.lfm_set_params(eng, args.nprobe, args.suffix_k)
    load_ms = (time.perf_counter() - t0) * 1000.0

    print(f"Pure-CPU LFM2.5 engine ready in {load_ms:.0f} ms (threads={args.threads}, nprobe={args.nprobe}, suffix_k={args.suffix_k})")
    print("Commands: /reset, /quit\n")

    messages = [{"role": "system", "content": args.system}] if args.system else []
    eos_ids = np.array([tok.eos_token_id], dtype=np.int32)
    out_buf = np.zeros(args.max_tokens + 32, dtype=np.int32)
    st = LfmStats()
    sent_token_count = 0

    try:
        while True:
            try:
                user_msg = input("You > ").strip()
            except EOFError:
                break
            if not user_msg:
                continue
            if user_msg == "/quit":
                break
            if user_msg == "/reset":
                messages = [{"role": "system", "content": args.system}] if args.system else []
                lib.lfm_reset(eng)
                sent_token_count = 0
                print("[conversation reset]\n")
                continue

            messages.append({"role": "user", "content": user_msg})
            t_start = time.perf_counter()
            full_prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            full_ids = tok.encode(full_prompt, add_special_tokens=False)
            delta_ids = np.array(full_ids[sent_token_count:], dtype=np.int32)
            if len(delta_ids) == 0:
                lib.lfm_reset(eng)
                delta_ids = np.array(full_ids, dtype=np.int32)

            n_gen = lib.lfm_generate_greedy(
                eng,
                delta_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                len(delta_ids),
                args.max_tokens,
                eos_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                len(eos_ids),
                out_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.byref(st),
            )
            ans = tok.decode(out_buf[:n_gen].tolist(), skip_special_tokens=True).strip()
            e2e_s = time.perf_counter() - t_start

            messages.append({"role": "assistant", "content": ans})
            sent_token_count = len(full_ids) + n_gen

            e2e_tps = n_gen / max(e2e_s, 1e-6)
            dec_tps = n_gen / max(st.decode_ms / 1000.0, 1e-6)
            print(f"\nAssistant > {ans}")
            print(f"  [{n_gen} tok | E2E {e2e_tps:.1f} tok/s | Decode {dec_tps:.1f} tok/s | TTFT {st.prefill_ms:.1f} ms]\n")
    finally:
        lib.lfm_destroy(eng)


if __name__ == "__main__":
    main()
