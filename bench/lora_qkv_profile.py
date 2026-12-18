"""The LoRA delta kernel's share of a graphed decode step, before and after
fusing q, k and v: the profile docs/lora_qkv_t4.md predicts from.

One decode step of a 50-adapter rank-16 bank on q/k/v/o adds 4 deltas per
layer (server/kernels/lora_delta.py, one launch each). This times a whole
step's worth of those launches, captured in one CUDA graph and replayed, at
the model's shapes and with the bank packed as LoRABank packs it (A of all
projections in one tensor, B by output width), every layer its own slices,
so nothing is reused from L2 between layers as it would not be in the model:

    per_proj   4 launches per layer: q, k, v, o           (the served path)
    fused      lora_qkv_delta_ for q, k, v, then o: 2 launches per layer

each with the rows

    mixed      row i on adapter i + 1: every row a different adapter
    idle       every row on slot 0 (the zero adapter), what a graphed batch
               with no adapter rows replays today, and what the all-base
               skip removes entirely

The fused kernel's config is picked first on mixed at the largest batch
(each config of the grid timed once), then both paths are timed --repeats
times in the order per_proj, fused, fused, per_proj per repeat (each arm
first and last equally often), and the result is the per-repeat paired ratio
as well as each arm's ms per step. The fused output is also checked against
the per-projection launches bit for bit at every batch.

    python -m bench.lora_qkv_profile --label t4
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import statistics

import torch

GRID = {
    "block_k": (256, 512),
    "q_split": (0, 512, 768),
    "num_warps": (4, 8),
}


def configs(quick: bool = False) -> list[dict]:
    if quick:
        return [{"block_k": 256, "block_n": 256, "q_split": 0, "num_warps": 4}]
    keys = list(GRID)
    return [
        {"block_n": 256, **dict(zip(keys, v))}
        for v in itertools.product(*GRID.values())
    ]


def shapes(cfg) -> dict:
    """K, q's width, k/v's width and the layer count of a Qwen2/Llama config."""
    H = cfg.hidden_size
    hd = getattr(cfg, "head_dim", None) or H // cfg.num_attention_heads
    return {
        "K": H,
        "NQ": cfg.num_attention_heads * hd,
        "NKV": cfg.num_key_value_heads * hd,
        "NO": H,
        "layers": cfg.num_hidden_layers,
    }


class Bank:
    """Every layer's q/k/v/o adapter banks, packed as LoRABank packs them."""

    def __init__(self, sh: dict, S: int, R: int, gen, dev="cuda"):
        dt = torch.float16
        L, K = sh["layers"], sh["K"]
        self.sh = sh
        self.A = torch.randn(4 * L, S, R, K, device=dev, dtype=dt, generator=gen) * 0.02
        # B by width: q and o (hidden) together, k and v together
        self.Bw = torch.randn(
            2 * L, S, sh["NQ"], R, device=dev, dtype=dt, generator=gen
        )
        self.Bn = torch.randn(
            2 * L, S, sh["NKV"], R, device=dev, dtype=dt, generator=gen
        )
        self.Bw *= 0.02
        self.Bn *= 0.02
        for t in (self.A, self.Bw, self.Bn):
            t[:, 0].zero_()
        self.scale = torch.full((S,), 2.0, device=dev)
        self.scale[0] = 0.0

    def layer(self, li: int):
        A = [self.A[4 * li + j] for j in range(4)]  # q, k, v, o
        B = [self.Bw[2 * li], self.Bn[2 * li], self.Bn[2 * li + 1], self.Bw[2 * li + 1]]
        return A, B


class Step:
    """One decode step's delta launches over M rows, on one path."""

    def __init__(self, bank: Bank, M: int, rows: str, gen, dev="cuda"):
        sh = bank.sh
        self.bank = bank
        S = bank.scale.shape[0]
        self.slots = (
            (torch.arange(M, device=dev) % (S - 1)) + 1
            if rows == "mixed"
            else torch.zeros(M, dtype=torch.long, device=dev)
        )
        dt = torch.float16
        self.x = torch.randn(M, sh["K"], device=dev, dtype=dt, generator=gen)
        self.xo = torch.randn(M, sh["K"], device=dev, dtype=dt, generator=gen)
        widths = (sh["NQ"], sh["NKV"], sh["NKV"], sh["NO"])
        self.y = [
            [torch.zeros(M, n, device=dev, dtype=dt) for n in widths]
            for _ in range(sh["layers"])
        ]

    def per_proj(self, cfg=None):
        from server.kernels.lora_delta import lora_delta_

        b = self.bank
        for li, ys in enumerate(self.y):
            A, B = b.layer(li)
            for j in range(4):
                x = self.xo if j == 3 else self.x
                lora_delta_(ys[j], x, A[j], B[j], b.scale, self.slots, cfg)

    def fused(self, qcfg=None, cfg=None):
        from server.kernels.lora_delta import lora_delta_, lora_qkv_delta_

        b = self.bank
        for li, ys in enumerate(self.y):
            A, B = b.layer(li)
            lora_qkv_delta_(
                tuple(ys[:3]),
                self.x,
                tuple(A[:3]),
                tuple(B[:3]),
                b.scale,
                self.slots,
                qcfg,
            )
            lora_delta_(ys[3], self.xo, A[3], B[3], b.scale, self.slots, cfg)


def graph_ms(fn, reps: int = 20) -> float:
    """ms per call of fn, captured once in a CUDA graph and replayed."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    a = torch.cuda.Event(enable_timing=True)
    b = torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(reps):
        g.replay()
    b.record()
    torch.cuda.synchronize()
    ms = a.elapsed_time(b) / reps
    del g
    return ms


def bitwise(step: Step, qcfg) -> bool:
    """The fused path's outputs equal the per-projection path's, from the
    same starting y, at every layer."""
    for ys in step.y:
        for y in ys:
            y.normal_()
    start = [[y.clone() for y in ys] for ys in step.y]
    step.per_proj()
    want = [[y.clone() for y in ys] for ys in step.y]
    for ys, s0 in zip(step.y, start):
        for y, s in zip(ys, s0):
            y.copy_(s)
    step.fused(qcfg)
    return all(
        torch.equal(y, w) for ys, ws in zip(step.y, want) for y, w in zip(ys, ws)
    )


def spread(v: list[float]) -> dict:
    return {"mean": statistics.fmean(v), "min": min(v), "max": max(v), "runs": v}


def paired(a: list[float], b: list[float]) -> dict:
    """Per-repeat b / a and its median, min and max."""
    r = [y / x for x, y in zip(a, b)]
    return {"median": statistics.median(r), "min": min(r), "max": max(r), "runs": r}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--batch", type=int, nargs="+", default=[8, 32])
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--adapters", type=int, default=50)
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--label", default=None)
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    from transformers import AutoConfig

    from bench.spec_draft_study import environment

    sh = shapes(AutoConfig.from_pretrained(a.model))
    gen = torch.Generator(device="cuda").manual_seed(0)
    bank = Bank(sh, a.adapters + 1, a.rank, gen)
    Mx = max(a.batch)

    tune_step = Step(bank, Mx, "mixed", gen)
    tried = []
    for qc in configs(a.quick):
        tried.append({"cfg": qc, "ms": graph_ms(lambda c=qc: tune_step.fused(c))})
    best = min(tried, key=lambda t: t["ms"])["cfg"]

    cells = []
    for M, rows in itertools.product(a.batch, ("mixed", "idle")):
        st = Step(bank, M, rows, gen)
        runs = {"per_proj": [], "fused": []}
        for _ in range(a.repeats):
            for arm in ("per_proj", "fused", "fused", "per_proj"):
                fn = st.per_proj if arm == "per_proj" else (lambda: st.fused(best))
                runs[arm].append(graph_ms(fn))
        # two timings per arm per repeat: their mean is the repeat's value
        per = [
            statistics.fmean(runs["per_proj"][i : i + 2])
            for i in range(0, 2 * a.repeats, 2)
        ]
        fus = [
            statistics.fmean(runs["fused"][i : i + 2])
            for i in range(0, 2 * a.repeats, 2)
        ]
        cells.append(
            {
                "M": M,
                "rows": rows,
                "launches_per_step": {
                    "per_proj": 4 * sh["layers"],
                    "fused": 2 * sh["layers"],
                },
                "per_proj_ms": spread(per),
                "fused_ms": spread(fus),
                "fused_over_per_proj": paired(per, fus),
                "saved_ms": statistics.median(x - y for x, y in zip(per, fus)),
                "bitwise_equal": bitwise(st, best),
            }
        )
        print(
            f"M={M} {rows}: per_proj {statistics.fmean(per):.3f} ms, "
            f"fused {statistics.fmean(fus):.3f} ms per step "
            f"(x{statistics.median(y / x for x, y in zip(per, fus)):.3f})"
        )
    env = environment(a)
    env.update(
        model=a.model,
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name(0),
        shapes=sh,
    )
    try:
        import triton

        env["triton"] = triton.__version__
    except ImportError:
        env["triton"] = None
    out = {"env": env, "args": vars(a), "tried": tried, "best": best, "cells": cells}
    name = "lora_qkv_profile" + (f"_{a.label}" if a.label else "")
    path = a.out or os.path.join(
        os.path.dirname(__file__), "..", "results", f"{name}.json"
    )
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"best fused config {best}\nwrote {os.path.normpath(path)}")
    return 0 if all(c["bitwise_equal"] for c in cells) else 1


if __name__ == "__main__":
    raise SystemExit(main())
