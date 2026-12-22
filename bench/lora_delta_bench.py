"""LoRA decode delta microbench: the Triton delta kernel against the two
batched matmuls it replaces, at the projection shapes of a model.

Per decode step every adapted projection adds one delta to its output. The
torch path is bmm then baddbmm over per-row gathered adapter weights
(server/lora.py); the kernel is one launch that reads the bank by slot
(server/kernels/lora_delta.py). For each output width N the model's adapted
projections have (q and o: hidden; k and v: kv heads x head dim) and each
batch M:

- every kernel config in the grid is timed once and the fastest kept;
- torch and that config are then timed --repeats times, interleaved, two
  ways: eager (wall clock per call around a synchronize, which includes the
  launch from Python, as the eager paged engine pays it) and as a replayed
  CUDA graph of back-to-back calls (GPU time only, what a graphed step
  would pay);
- the kernel's output is compared with its torch reference (fp32
  accumulate, one rounding) and with the two-matmul path.

Every row uses a different adapter. The kernel adds in place, so across
replays its y keeps growing; only the time is read from those runs, and the
numerics use fresh tensors.

Also written: ms per decode step for the whole model on each path (calls
per step x ms per call), eager and graphed.

    python -m bench.lora_delta_bench --model Qwen/Qwen2.5-1.5B-Instruct --label t4

--qkv-profile instead runs the fused q/k/v step profile (QKV_DOC below),
--int8-profile the int8 bank's step against fp16 (INT8_DOC).
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import statistics
import sys
import time

import torch

GRID = {
    "block_k": (128, 256, 512),
    "block_n": (128, 256),
    "n_split": (0, 512),
    "num_warps": (2, 4),
}


def configs(quick: bool = False) -> list[dict]:
    if quick:
        return [{"block_k": 256, "block_n": 256, "n_split": 0, "num_warps": 4}]
    keys = list(GRID)
    return [dict(zip(keys, v)) for v in itertools.product(*GRID.values())]


def model_shapes(cfg, targets=("q_proj", "k_proj", "v_proj", "o_proj")) -> list[dict]:
    """Each distinct (N, K) an adapted projection has, with its projections
    and calls per decode step."""
    H, L = cfg.hidden_size, cfg.num_hidden_layers
    heads, kv = cfg.num_attention_heads, cfg.num_key_value_heads
    hd = getattr(cfg, "head_dim", None) or H // heads
    dims = {
        "q_proj": (heads * hd, H),
        "k_proj": (kv * hd, H),
        "v_proj": (kv * hd, H),
        "o_proj": (H, heads * hd),
    }
    out: dict[tuple[int, int], dict] = {}
    for name in targets:
        N, K = dims[name]
        row = out.setdefault((N, K), {"N": N, "K": K, "projections": [], "calls": 0})
        row["projections"].append(name)
        row["calls"] += L
    return list(out.values())


def spread(v):
    return {"mean": statistics.fmean(v), "min": min(v), "max": max(v), "runs": v}


def step_ms(rows: list[dict], M: int, path: str, timing: str) -> float:
    """ms per decode step at batch M: calls per step x mean ms per call."""
    return sum(r["calls"] * r[timing][path]["mean"] for r in rows if r["M"] == M)


def verdict(torch_ms: dict, kernel_ms: dict) -> str:
    """kernel wins / loses only when the ranges are apart."""
    if kernel_ms["max"] < torch_ms["min"]:
        return "kernel"
    if kernel_ms["min"] > torch_ms["max"]:
        return "torch"
    return "within noise"


class Cell:
    """One (N, K, M): a bank of S adapters, the gathered copies the torch
    path keeps, and an input."""

    def __init__(self, N, K, M, R, S, gen):
        dev, dt = "cuda", torch.float16
        self.A = torch.randn(S, R, K, device=dev, dtype=dt, generator=gen) * 0.02
        self.B = torch.randn(S, N, R, device=dev, dtype=dt, generator=gen) * 0.02
        self.A[0].zero_()
        self.B[0].zero_()
        self.scale = torch.full((S,), 2.0, device=dev)
        self.scale[0] = 0.0
        self.slots = (torch.arange(M, device=dev) % (S - 1)) + 1
        self.x = torch.randn(M, 1, K, device=dev, dtype=dt, generator=gen)
        self.y = torch.randn(M, 1, N, device=dev, dtype=dt, generator=gen)
        s = self.scale.index_select(0, self.slots).to(dt)[:, None, None]
        self.aT = self.A.index_select(0, self.slots).transpose(1, 2).contiguous()
        self.bT = (self.B.index_select(0, self.slots) * s).transpose(1, 2).contiguous()
        self.yk = self.y.clone()

    def torch_call(self):
        return torch.baddbmm(self.y, torch.bmm(self.x, self.aT), self.bT)

    def kernel_call(self, cfg):
        from server.kernels.lora_delta import lora_delta_

        return lora_delta_(
            self.yk[:, 0], self.x[:, 0], self.A, self.B, self.scale, self.slots, cfg
        )


def eager_ms(fn, calls: int = 200) -> float:
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(calls):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e3 / calls


def numerics(cell: Cell, cfg) -> dict:
    from server.kernels.lora_delta import lora_delta_, reference_delta

    y0, x0 = cell.y[:, 0], cell.x[:, 0]
    args = (cell.A, cell.B, cell.scale, cell.slots)
    ref = reference_delta(y0, x0, *args)
    k = lora_delta_(y0.clone(), x0, *args, cfg)
    k2 = lora_delta_(y0.clone(), x0, *args, cfg)
    t = cell.torch_call()[:, 0]
    exact = reference_delta(y0.double(), x0.double(), *args)
    inf = torch.tensor(float("inf"), device=ref.device, dtype=ref.dtype)
    ulp = (torch.nextafter(ref.abs(), inf) - ref.abs()).float()
    return {
        "max_fp16_steps_kernel_vs_reference": ((k - ref).abs().float() / ulp)
        .max()
        .item(),
        "frac_bitwise_equal_reference": (k == ref).float().mean().item(),
        "max_abs_err_kernel_vs_fp64": (k.double() - exact).abs().max().item(),
        "max_abs_err_torch_vs_fp64": (t.double() - exact).abs().max().item(),
        "deterministic": bool(torch.equal(k, k2)),
    }


def bench_shape(s, M, a, gen) -> dict:
    from bench.gemv_bench import _graph_ms

    cell = Cell(s["N"], s["K"], M, a.rank, a.adapters + 1, gen)
    tried = []
    for cfg in configs(a.quick):
        ms = _graph_ms([lambda c=cfg: cell.kernel_call(c)] * 8)
        tried.append({"cfg": cfg, "graph_ms": ms})
    best = min(tried, key=lambda t: t["graph_ms"])["cfg"]
    runs = {"eager": {"torch": [], "kernel": []}, "graph": {"torch": [], "kernel": []}}
    for _ in range(a.repeats):
        runs["eager"]["torch"].append(eager_ms(cell.torch_call))
        runs["eager"]["kernel"].append(eager_ms(lambda: cell.kernel_call(best)))
        runs["graph"]["torch"].append(_graph_ms([cell.torch_call] * 8))
        runs["graph"]["kernel"].append(_graph_ms([lambda: cell.kernel_call(best)] * 8))
    row = {**s, "M": M, "best": best, "tried": tried, "numerics": numerics(cell, best)}
    for timing, r in runs.items():
        t, k = spread(r["torch"]), spread(r["kernel"])
        row[timing] = {"torch": t, "kernel": k, "winner": verdict(t, k)}
    return row


QKV_DOC = """The LoRA delta kernel's share of a graphed decode step, before and after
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

    python -m bench.lora_delta_bench --qkv-profile --label t4
"""


QKV_GRID = {
    "block_k": (256, 512),
    "q_split": (0, 512, 768),
    "num_warps": (4, 8),
}


def qkv_configs(quick: bool = False) -> list[dict]:
    if quick:
        return [{"block_k": 256, "block_n": 256, "q_split": 0, "num_warps": 4}]
    keys = list(QKV_GRID)
    return [
        {"block_n": 256, **dict(zip(keys, v))}
        for v in itertools.product(*QKV_GRID.values())
    ]


def qkv_shapes(cfg) -> dict:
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


class QKVBank:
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


class QKVStep:
    """One decode step's delta launches over M rows, on one path."""

    def __init__(self, bank: QKVBank, M: int, rows: str, gen, dev="cuda"):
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


def step_graph_ms(fn, reps: int = 20) -> float:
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


def qkv_bitwise(step: QKVStep, qcfg) -> bool:
    """The fused path's outputs equal the per-projection path's at the same
    reduction config (lora_delta.per_projection_cfg), from the same starting
    y, at every layer."""
    from server.kernels.lora_delta import per_projection_cfg

    match = per_projection_cfg(qcfg)
    for ys in step.y:
        for y in ys:
            y.normal_()
    start = [[y.clone() for y in ys] for ys in step.y]
    step.per_proj(match)
    want = [[y.clone() for y in ys] for ys in step.y]
    for ys, s0 in zip(step.y, start):
        for y, s in zip(ys, s0):
            y.copy_(s)
    step.fused(qcfg, match)
    return all(
        torch.equal(y, w) for ys, ws in zip(step.y, want) for y, w in zip(ys, ws)
    )


def paired(a: list[float], b: list[float]) -> dict:
    """Per-repeat b / a and its median, min and max."""
    r = [y / x for x, y in zip(a, b)]
    return {"median": statistics.median(r), "min": min(r), "max": max(r), "runs": r}


def qkv_main(argv=None) -> int:
    p = argparse.ArgumentParser(description=QKV_DOC.splitlines()[0])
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

    sh = qkv_shapes(AutoConfig.from_pretrained(a.model))
    gen = torch.Generator(device="cuda").manual_seed(0)
    bank = QKVBank(sh, a.adapters + 1, a.rank, gen)
    Mx = max(a.batch)

    tune_step = QKVStep(bank, Mx, "mixed", gen)
    tried = []
    for qc in qkv_configs(a.quick):
        tried.append({"cfg": qc, "ms": step_graph_ms(lambda c=qc: tune_step.fused(c))})
    best = min(tried, key=lambda t: t["ms"])["cfg"]

    cells = []
    for M, rows in itertools.product(a.batch, ("mixed", "idle")):
        st = QKVStep(bank, M, rows, gen)
        runs = {"per_proj": [], "fused": []}
        for _ in range(a.repeats):
            for arm in ("per_proj", "fused", "fused", "per_proj"):
                fn = st.per_proj if arm == "per_proj" else (lambda: st.fused(best))
                runs[arm].append(step_graph_ms(fn))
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
                "bitwise_equal": qkv_bitwise(st, best),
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


INT8_DOC = """The LoRA delta step on an int8 bank against fp16, on a GPU.

One decode step's delta launches (every layer's q, k, v and o, one launch
each, as the served graphed engine runs them) over M rows, captured in one
CUDA graph and replayed, for a bank packed as LoRABank packs it: fp16 (the
served bank) and int8 (LoRABank(quant="int8"): the same adapters through
quantize_int8, half the weight bytes plus per-rank fp32 scales). Rows are
"mixed" (every row on a different adapter) or "idle" (every row on slot 0).

- every config in INT8_GRID is timed once on mixed rows at the largest
  batch, on each bank, and each bank's fastest kept (fp16_best, int8_best):
  the served config was chosen from a grid without 8 or 16 warps, so the
  fp16 bank gets the same search as the int8 one;
- then --repeats times, in the order INT8_ORDER (fp16, fp16_best, int8,
  int8_best, then the same reversed), each arm's step time (the mean of
  its two timings); fp16 and int8 run the served config (DEFAULT_CFG);
- bytes_per_step is what the mixed step reads of adapter weights (and
  scales), from which an effective read rate per arm.

    python -m bench.lora_delta_bench --int8-profile --label t4
"""

INT8_GRID = {
    "block_k": (128, 256, 512),
    "block_n": (128, 256),
    "n_split": (0, 512),
    "num_warps": (4, 8, 16),
}


def int8_configs(quick: bool = False) -> list[dict]:
    from server.kernels.lora_delta import DEFAULT_CFG

    if quick:
        return [dict(DEFAULT_CFG)]
    keys = list(INT8_GRID)
    return [
        {**DEFAULT_CFG, **dict(zip(keys, v))}
        for v in itertools.product(*INT8_GRID.values())
    ]


class Int8Bank:
    """A QKVBank's adapters as an int8 LoRABank holds them: A per rank row
    over K, B per rank column over N (lora_delta.quantize_int8)."""

    def __init__(self, bank: QKVBank):
        from server.kernels.lora_delta import quantize_int8

        self.sh, self.scale = bank.sh, bank.scale
        self.A, self.As = quantize_int8(bank.A, -1)
        self.Bw, self.Bws = quantize_int8(bank.Bw, -2)
        self.Bn, self.Bns = quantize_int8(bank.Bn, -2)

    def layer(self, li: int):
        A = [self.A[4 * li + j] for j in range(4)]
        As = [self.As[4 * li + j] for j in range(4)]
        B = [self.Bw[2 * li], self.Bn[2 * li], self.Bn[2 * li + 1], self.Bw[2 * li + 1]]
        Bs = [
            self.Bws[2 * li],
            self.Bns[2 * li],
            self.Bns[2 * li + 1],
            self.Bws[2 * li + 1],
        ]
        return A, B, As, Bs


def per_proj_int8(step: QKVStep, ib: Int8Bank, cfg=None) -> None:
    """QKVStep.per_proj on the int8 bank: one launch per projection."""
    from server.kernels.lora_delta import lora_delta_

    for li, ys in enumerate(step.y):
        A, B, As, Bs = ib.layer(li)
        for j in range(4):
            x = step.xo if j == 3 else step.x
            lora_delta_(ys[j], x, A[j], B[j], ib.scale, step.slots, cfg, As[j], Bs[j])


def step_bytes(sh: dict, R: int, M: int, int8: bool) -> int:
    """Adapter bytes a mixed step reads: per row and layer, A for q/k/v/o
    (R x K each) and B (widths x R), at 2 bytes (fp16) or 1 plus 4 bytes per
    rank component for each of the 8 scale vectors (int8)."""
    per_layer = 4 * R * sh["K"] + R * (sh["NQ"] + 2 * sh["NKV"] + sh["NO"])
    if int8:
        return M * sh["layers"] * (per_layer + 8 * 4 * R)
    return M * sh["layers"] * per_layer * 2


INT8_ARMS = ("fp16", "fp16_best", "int8", "int8_best")
INT8_ORDER = INT8_ARMS + INT8_ARMS[::-1]


def try_cfg(timer, fn, cfg: dict) -> dict:
    """One tuning timing; a config the card cannot compile or launch (the
    grid is wider than any config tried on a T4 before) is kept with its
    error and left out of the search."""
    try:
        return {"cfg": cfg, "ms": timer(fn)}
    except Exception as e:  # noqa: BLE001 - recorded, not hidden
        return {"cfg": cfg, "ms": None, "error": repr(e)[:300]}


def int8_main(argv=None, timer=None) -> int:
    p = argparse.ArgumentParser(description=INT8_DOC.splitlines()[0])
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--batch", type=int, nargs="+", default=[8, 32])
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--adapters", type=int, default=50)
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--label", default=None)
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    from transformers import AutoConfig

    from bench.spec_draft_study import environment

    timer = timer or step_graph_ms
    sh = qkv_shapes(AutoConfig.from_pretrained(a.model))
    gen = torch.Generator(device=a.device).manual_seed(0)
    bank = QKVBank(sh, a.adapters + 1, a.rank, gen, dev=a.device)
    ib = Int8Bank(bank)
    Mx = max(a.batch)

    tune = QKVStep(bank, Mx, "mixed", gen, dev=a.device)
    cfgs = int8_configs(a.quick)
    tried = {
        "fp16": [try_cfg(timer, lambda c=c: tune.per_proj(c), c) for c in cfgs],
        "int8": [
            try_cfg(timer, lambda c=c: per_proj_int8(tune, ib, c), c) for c in cfgs
        ],
    }
    best = {
        k: min((t for t in v if t["ms"] is not None), key=lambda t: t["ms"])["cfg"]
        for k, v in tried.items()
    }

    cells = []
    for M, rows in itertools.product(a.batch, ("mixed", "idle")):
        st = QKVStep(bank, M, rows, gen, dev=a.device)
        fns = {
            "fp16": st.per_proj,
            "fp16_best": lambda: st.per_proj(best["fp16"]),
            "int8": lambda: per_proj_int8(st, ib),
            "int8_best": lambda: per_proj_int8(st, ib, best["int8"]),
        }
        runs = {k: [] for k in INT8_ARMS}
        for _ in range(a.repeats):
            for arm in INT8_ORDER:
                runs[arm].append(timer(fns[arm]))
        # two timings per arm per repeat: their mean is the repeat's value
        per = {
            k: [statistics.fmean(v[i : i + 2]) for i in range(0, len(v), 2)]
            for k, v in runs.items()
        }
        cell = {
            "M": M,
            "rows": rows,
            **{f"{k}_ms": spread(v) for k, v in per.items()},
            # each arm against the served fp16 step, per repeat
            "over_fp16": {k: paired(per["fp16"], per[k]) for k in INT8_ARMS[1:]},
            "saved_ms": {
                k: statistics.median(x - y for x, y in zip(per["fp16"], per[k]))
                for k in INT8_ARMS[1:]
            },
            # int8 at its best against fp16 at its best: what int8 adds
            "int8_best_over_fp16_best": paired(per["fp16_best"], per["int8_best"]),
        }
        if rows == "mixed":
            fb, ib8 = step_bytes(sh, a.rank, M, False), step_bytes(sh, a.rank, M, True)
            cell["bytes_per_step"] = {"fp16": fb, "int8": ib8}
            cell["gb_per_s"] = {
                k: (ib8 if k.startswith("int8") else fb)
                / statistics.median(per[k])
                / 1e6
                for k in INT8_ARMS
            }
        cells.append(cell)
        print(
            f"M={M} {rows}: "
            + ", ".join(f"{k} {statistics.fmean(per[k]):.3f}" for k in INT8_ARMS)
            + " ms per step",
            flush=True,
        )
    env = environment(a)
    env.update(model=a.model, torch=torch.__version__, shapes=sh)
    if a.device == "cuda":
        env["gpu"] = torch.cuda.get_device_name(0)
    try:
        import triton

        env["triton"] = triton.__version__
    except ImportError:
        env["triton"] = None
    out = {"env": env, "args": vars(a), "tried": tried, "best": best, "cells": cells}
    name = "lora_int8_profile" + (f"_{a.label}" if a.label else "")
    path = a.out or os.path.join(
        os.path.dirname(__file__), "..", "results", f"{name}.json"
    )
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"best configs {best}\nwrote {os.path.normpath(path)}")
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--qkv-profile" in argv:
        argv.remove("--qkv-profile")
        return qkv_main(argv)
    if "--int8-profile" in argv:
        argv.remove("--int8-profile")
        return int8_main(argv)
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--batch", type=int, nargs="+", default=[8, 32])
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--adapters", type=int, default=50)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--quick", action="store_true", help="one kernel config")
    p.add_argument("--label", default=None)
    a = p.parse_args(argv)

    from transformers import AutoConfig

    from bench.stepprof import environment

    shapes = model_shapes(AutoConfig.from_pretrained(a.model))
    gen = torch.Generator(device="cuda").manual_seed(0)
    rows = []
    for s in shapes:
        for M in a.batch:
            rows.append(bench_shape(s, M, a, gen))
            r = rows[-1]
            print(
                f"N={r['N']} K={r['K']} M={M}: "
                + "; ".join(
                    f"{t} torch {r[t]['torch']['mean'] * 1e3:.1f} us, kernel "
                    f"{r[t]['kernel']['mean'] * 1e3:.1f} us ({r[t]['winner']})"
                    for t in ("eager", "graph")
                )
                + f"; best {r['best']}",
                flush=True,
            )
    steps = {
        str(M): {
            t: {path: step_ms(rows, M, path, t) for path in ("torch", "kernel")}
            for t in ("eager", "graph")
        }
        for M in a.batch
    }
    import triton

    env = environment(
        argparse.Namespace(model=a.model),
        argparse.Namespace(device="cuda", dtype=torch.float16),
    )
    env.update(gpu=torch.cuda.get_device_name(0), triton=triton.__version__)
    out = {"env": env, "args": vars(a), "rows": rows, "step_ms": steps}
    path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "results",
        f"lora_delta_bench{'_' + a.label if a.label else ''}.json",
    )
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(steps, indent=1))
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
