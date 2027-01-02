"""The contiguous-KV decode kernel against PyTorch SDPA with and without the
key and value copies (docs/kernel_fair_t4.md).

bench/kernel_bench.py's baseline copies every key and value H / H_kv times
inside the timed part. Here the same tensors go through:

- kernel: decode_attention, the split policy it ships with;
- repeat_sdpa: kernel_bench's baseline, the two copies and the SDPA call;
- copies: the two copies alone;
- sdpa_repeated: SDPA on keys and values copied before the clock starts;
- sdpa_grouped: SDPA with nothing copied. The g query heads of one KV head
  become g query rows against its keys: q [B, H_kv, g, D], k and v as stored;
- sdpa_gqa: SDPA's own enable_gqa=True, on the tensors as stored.

sdpa_grouped and sdpa_gqa are paths a PyTorch user can run; sdpa_repeated
leaves out a cost its user pays. Every arm is timed once a round, the order
rotating by one each round, so each arm is timed in every position. Each
SDPA arm's output is checked against repeat_sdpa's, and the kernel's too.
CUDA only; the result file is rewritten after each batch size.

    python -m bench.kernel_fair --order forward --session ID --out forward.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess

import torch
import torch.nn.functional as F

ARMS = (
    "kernel",
    "repeat_sdpa",
    "copies",
    "sdpa_repeated",
    "sdpa_grouped",
    "sdpa_gqa",
)
SHAPE = {"heads": 14, "kv_heads": 2, "head_dim": 64, "seq_len": 2048}
BATCHES = (1, 4, 8, 16, 32)
ATOL = 2e-2  # kernel_bench's own tolerance, fp16


def tensors(B: int, dev, dtype, shape: dict = SHAPE):
    """kernel_bench's inputs: the same seed, order and shapes."""
    H, Hkv, D, T = (shape[k] for k in ("heads", "kv_heads", "head_dim", "seq_len"))
    torch.manual_seed(B)
    q = torch.randn(B, H, D, device=dev, dtype=dtype)
    k = torch.randn(B, Hkv, T, D, device=dev, dtype=dtype)
    v = torch.randn(B, Hkv, T, D, device=dev, dtype=dtype)
    return q, k, v


def build(q, k, v, kernel) -> dict:
    """name -> a call that does all the work that arm is charged for."""
    B, H, D = q.shape
    Hkv = k.shape[1]
    g = H // Hkv
    q4 = q[:, :, None, :]
    k_rep = k.repeat_interleave(g, dim=1)
    v_rep = v.repeat_interleave(g, dim=1)
    sdpa = F.scaled_dot_product_attention

    def repeat_sdpa():
        kk = k.repeat_interleave(g, dim=1)
        vv = v.repeat_interleave(g, dim=1)
        return sdpa(q4, kk, vv)

    def copies():
        return k.repeat_interleave(g, dim=1), v.repeat_interleave(g, dim=1)

    return {
        "kernel": lambda: kernel(q, k, v),
        "repeat_sdpa": repeat_sdpa,
        "copies": copies,
        "sdpa_repeated": lambda: sdpa(q4, k_rep, v_rep),
        "sdpa_grouped": lambda: sdpa(q.view(B, Hkv, g, D), k, v),
        "sdpa_gqa": lambda: sdpa(q4, k, v, enable_gqa=True),
    }


def check(calls: dict, q) -> dict:
    """Max abs difference of each arm's [B, H, D] output from repeat_sdpa's."""
    want = calls["repeat_sdpa"]().reshape(q.shape).float()
    return {
        name: float((fn().reshape(q.shape).float() - want).abs().max())
        for name, fn in calls.items()
        if name not in ("repeat_sdpa", "copies")
    }


def backend(fn) -> list[str]:
    """The attention operators one call dispatches to, from the profiler: which
    SDPA backend PyTorch chose. Untimed."""
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU]) as prof:
        fn()
    return sorted(
        {e.key for e in prof.key_averages() if "scaled_dot_product" in e.key}
        - {"aten::scaled_dot_product_attention"}
    )


def schedule(names, rounds: int, order: str) -> list[list[str]]:
    """One list a round, rotated by one each round; "reverse" starts from the
    reversed list, so a neighbour that came before comes after."""
    base = list(names) if order == "forward" else list(names)[::-1]
    n = len(base)
    return [base[r % n :] + base[: r % n] for r in range(rounds)]


def time_ms(fn, warm: int, iters: int) -> float:
    """kernel_bench.time_fn's clock: two CUDA events around iters calls."""
    from bench.kernel_bench import time_fn

    return time_fn(fn, warmup=warm, iters=iters)


def smi() -> str | None:
    q = "name,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu"
    try:
        return subprocess.run(
            ["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader", "-i", "0"],
            capture_output=True,
            text=True,
            timeout=20,
        ).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return None


def cell(B: int, calls: dict, q, order: str, rounds: int, warm: int, iters: int, timer):
    diffs = check(calls, q)
    backends = {n: backend(f) for n, f in calls.items() if "sdpa" in n}
    before = smi()
    ms: dict[str, list[float]] = {n: [] for n in calls}
    for names in schedule(calls, rounds, order):
        for n in names:
            ms[n].append(timer(calls[n], warm, iters))
    return {
        "batch": B,
        "ms": ms,
        "median_ms": {n: statistics.median(x) for n, x in ms.items()},
        "max_abs_diff": diffs,
        "backends": backends,
        "smi_before": before,
        "smi_after": smi(),
    }


def git(*args: str) -> str | None:
    """git's output in this checkout, or None when it fails."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        r = subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True, timeout=30
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def write(path: str, doc: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(doc, f, indent=1)
        f.write("\n")
    os.replace(path + ".tmp", path)


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--order", choices=("forward", "reverse"), required=True)
    p.add_argument("--rounds", type=int, default=12)
    p.add_argument("--warm", type=int, default=10)
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--session", required=True, help="one id for both passes")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if not torch.cuda.is_available():
        print("[!] no CUDA: nothing timed")
        return 1
    import transformers
    import triton

    from server.kernels.paged_attention_triton import _auto_splits, decode_attention

    doc = {
        "bench": "bench.kernel_fair",
        "order": a.order,
        "session": a.session,
        "sha": git("rev-parse", "HEAD"),
        "dirty": git("status", "--porcelain"),
        "rounds": a.rounds,
        "warm": a.warm,
        "iters": a.iters,
        "shape": SHAPE,
        "environment": {
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "triton": triton.__version__,
            "transformers": transformers.__version__,
            "flash_sdp": torch.backends.cuda.flash_sdp_enabled(),
            "mem_efficient_sdp": torch.backends.cuda.mem_efficient_sdp_enabled(),
        },
        "cells": [],
        "complete": False,
    }
    for B in BATCHES:
        q, k, v = tensors(B, "cuda", torch.float16)
        calls = build(q, k, v, decode_attention)
        c = cell(B, calls, q, a.order, a.rounds, a.warm, a.iters, time_ms)
        c["splits"] = _auto_splits(B, SHAPE["heads"], SHAPE["seq_len"], 256)
        doc["cells"].append(c)
        write(a.out, doc)
        print(B, {n: round(x, 4) for n, x in c["median_ms"].items()}, flush=True)
    doc["complete"] = True
    write(a.out, doc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
