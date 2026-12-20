#!/usr/bin/env python3
"""Verify Hugging Face FP32 parity and benchmark single-user warm CPU E2E tok/s (chat, follow-ups, JSON tool calls)."""

import argparse
import ctypes
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from chat import HERE, LfmStats, load_lib

PROMPTS = [
    ("EN_science", [{"role": "user", "content": "Why is the sky blue during the day? Answer in 2 concise sentences."}]),
    ("MultiTurn_followup", [
        {"role": "user", "content": "Who are you?"},
        {"role": "assistant", "content": "I am a small language model running locally on your laptop CPU."},
        {"role": "user", "content": "Really? Even without using the GPU?"},
    ]),
    ("MultiTurn_edit", [
        {"role": "user", "content": "Write a short dinner invitation for Friday at 7 PM."},
        {"role": "assistant", "content": "Hi! Would you like to come over for dinner this Friday at 7 PM? Let me know if you can make it!"},
        {"role": "user", "content": "Move it to Saturday, same time."},
    ]),
    ("DE_chat", [{"role": "user", "content": "Erkläre in zwei kurzen Sätzen den Unterschied zwischen RAM und einer SSD."}]),
    ("Math_GSM", [{"role": "user", "content": "If a train travels 60 km/h for 2.5 hours, how far does it travel? Show brief math and the final number."}]),
    ("ToolCall_Weather", [{"role": "user", "content": 'You have a tool get_weather(city: str). Output ONLY a JSON object {"name": "get_weather", "arguments": {"city": "..."}} to check the weather in Tokyo.'}]),
    ("ToolCall_Calendar", [{"role": "user", "content": 'You have tools: search_web(query: str), create_calendar_event(title: str, date: str, time: str). Output ONLY a JSON object {"name": "...", "arguments": {...}} to schedule a meeting called "Project Kickoff" on 2026-05-10 at 14:00.'}]),
    ("Code_Python", [{"role": "user", "content": "Write a concise Python function is_prime(n) with a one-sentence explanation."}]),
]


def check_parity(lib, model_bin: Path, source_dir: str, tok):
    lib.lfm_vocab_size.argtypes = [ctypes.c_void_p]
    lib.lfm_vocab_size.restype = ctypes.c_int
    lib.lfm_hidden_size.argtypes = [ctypes.c_void_p]
    lib.lfm_hidden_size.restype = ctypes.c_int
    lib.lfm_eval_tokens.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.POINTER(ctypes.c_float)
    ]
    lib.lfm_compute_full_logits.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)
    ]

    eng = lib.lfm_create(str(model_bin).encode(), 6, 8192)
    hf = AutoModelForCausalLM.from_pretrained(source_dir, dtype=torch.float32).eval()
    text = tok.apply_chat_template(PROMPTS[0][1], tokenize=False, add_generation_prompt=True)
    ids = tok.encode(text, add_special_tokens=False)
    arr = np.array(ids, dtype=np.int32)
    d = lib.lfm_hidden_size(eng)
    v = lib.lfm_vocab_size(eng)
    h_cpp = np.zeros(d, dtype=np.float32)
    logits_cpp = np.zeros(v, dtype=np.float32)

    lib.lfm_reset(eng)
    lib.lfm_eval_tokens(
        eng, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(arr),
        h_cpp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    lib.lfm_compute_full_logits(
        eng, h_cpp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        logits_cpp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )

    h_step = np.zeros(d, dtype=np.float32)
    lib.lfm_reset(eng)
    for t_id in ids:
        one = np.array([t_id], dtype=np.int32)
        lib.lfm_eval_tokens(
            eng, one.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), 1,
            h_step.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
    batch_vs_step = float(np.dot(h_cpp, h_step) / (np.linalg.norm(h_cpp) * np.linalg.norm(h_step)))

    with torch.no_grad():
        logits_hf = hf(torch.tensor([ids], dtype=torch.long)).logits[0, -1].numpy()

    cos = float(np.dot(logits_cpp, logits_hf) / (np.linalg.norm(logits_cpp) * np.linalg.norm(logits_hf)))
    top1_cpp = int(np.argmax(logits_cpp))
    top1_hf = int(np.argmax(logits_hf))
    print("Parity check against Hugging Face FP32:")
    print(f"  batched prefill vs step-by-step hidden cosine : {batch_vs_step:.7f}")
    print(f"  C++ BlockQ4G64 vs HF FP32 full-logit cosine   : {cos:.6f}")
    print(f"  top-1 next token : C++={tok.decode([top1_cpp])!r} vs HF={tok.decode([top1_hf])!r} (match={top1_cpp == top1_hf})")
    lib.lfm_destroy(eng)


def run_benchmark(lib, model_bin: Path, tok, threads: int, nprobe: int, suffix_k: int,
                  max_gen: int, show_replies: bool):
    eng = lib.lfm_create(str(model_bin).encode(), threads, 8192)
    lib.lfm_set_params(eng, nprobe, suffix_k)
    eos_ids = np.array([tok.eos_token_id], dtype=np.int32)
    out_buf = np.zeros(max_gen + 32, dtype=np.int32)
    st = LfmStats()

    wtext = tok.apply_chat_template(PROMPTS[0][1], tokenize=False, add_generation_prompt=True)
    wids = np.array(tok.encode(wtext, add_special_tokens=False), dtype=np.int32)
    lib.lfm_reset(eng)
    lib.lfm_generate_greedy(
        eng, wids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(wids), 32,
        eos_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(eos_ids),
        out_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), ctypes.byref(st),
    )

    tot_toks = 0
    tot_e2e_s = 0.0
    tot_pref_ms = 0.0
    tot_dec_ms = 0.0

    for name, msgs in PROMPTS:
        t0 = time.perf_counter()
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = np.array(tok.encode(text, add_special_tokens=False), dtype=np.int32)
        lib.lfm_reset(eng)
        n_gen = lib.lfm_generate_greedy(
            eng, ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(ids), max_gen,
            eos_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(eos_ids),
            out_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), ctypes.byref(st),
        )
        ans = tok.decode(out_buf[:n_gen].tolist(), skip_special_tokens=True).strip()
        dt = time.perf_counter() - t0
        tot_toks += n_gen
        tot_e2e_s += dt
        tot_pref_ms += st.prefill_ms
        tot_dec_ms += st.decode_ms
        if show_replies:
            print(f"\n[{name}] ({n_gen} tok | {dt*1000:.1f} ms E2E | {n_gen/dt:.1f} E2E tok/s | TTFT {st.prefill_ms:.1f} ms)")
            print(ans)

    e2e_tps = tot_toks / tot_e2e_s
    dec_tps = tot_toks / (tot_dec_ms / 1000.0) if tot_dec_ms > 0 else 0.0
    avg_ttft = tot_pref_ms / len(PROMPTS)
    print(
        f"\nSummary (threads={threads}, nprobe={nprobe}, suffix_k={suffix_k}, single user, 0 GPU): "
        f"E2E={e2e_tps:.1f} tok/s | Decode={dec_tps:.1f} tok/s | mean_TTFT={avg_ttft:.2f} ms | tokens={tot_toks}",
        flush=True,
    )
    lib.lfm_destroy(eng)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, default=HERE / "models" / "lfm25-350m.lfmf")
    ap.add_argument("--source", default="LiquidAI/LFM2.5-350M",
                    help="local checkpoint folder or Hugging Face repo ID")
    ap.add_argument("--lib", type=Path, default=HERE / "liblfm_engine.dylib")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--nprobe", type=int, default=16)
    ap.add_argument("--suffix-k", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--skip-parity", action="store_true")
    args = ap.parse_args()

    lib = load_lib(args.lib)
    tok = AutoTokenizer.from_pretrained(str(args.source))
    if not args.skip_parity:
        check_parity(lib, args.model, str(args.source), tok)
    run_benchmark(lib, args.model, tok, args.threads, args.nprobe, args.suffix_k, args.max_tokens, show_replies=True)


if __name__ == "__main__":
    main()
