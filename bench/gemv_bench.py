"""Decode GEMM microbench: the Triton skinny GEMM against torch (cuBLAS) at
every projection shape of a model, for M (decode batch) in 1..32.

For each (shape, M): every candidate kernel config is timed once and the
fastest kept; then torch and that config are timed --repeats times,
interleaved (torch, kernel, torch, kernel, ...) so clock drift hits both.
Each timing replays a CUDA graph of back-to-back calls (the engines replay
their decode step as a graph, so launch overhead is not what is measured),
rotating over enough weight copies that no call finds its weight in the
T4's 4 MB L2. Reported: ms per call (mean, min, max), achieved GB/s
(weight + activation bytes / time), and whether the kernel wins outside
the spread (its slowest repeat beats torch's fastest).

Also recorded: the model's fp16 weight bytes per decode step and the
bandwidth floor at the card's spec peak, a measured device-to-device copy
bandwidth (what the DRAM actually sustains), the kernel's numerics against
torch and fp32 at every cell, and a predicted GEMM ms per step from the
per-call times (torch only / merged / merged + table).

Writes the bench JSON and the dispatch table (--table-out) that
NANOSERVE_GEMV_TABLE / engine kwarg gemv= read.

    python -m bench.gemv_bench --model Qwen/Qwen2.5-1.5B-Instruct --label t4
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import statistics

import torch

MS = (1, 2, 4, 8, 16, 32)
L2_FLUSH_BYTES = 24 << 20  # rotate weights over > 4 MB L2, with margin


def model_shapes(cfg) -> list[dict]:
    """Each distinct (N, K) a decode step runs, with the projections that
    have it, calls per step and bias, unmerged and merged."""
    H = cfg.hidden_size
    heads, kv = cfg.num_attention_heads, cfg.num_key_value_heads
    hd = getattr(cfg, "head_dim", None) or H // heads
    inter, L, V = cfg.intermediate_size, cfg.num_hidden_layers, cfg.vocab_size
    qkv_bias = bool(getattr(cfg, "attention_bias", True))
    if getattr(cfg, "model_type", "") == "qwen2":
        qkv_bias = True
    rows = [
        ("q", heads * hd, H, L, qkv_bias, "unmerged"),
        ("k", kv * hd, H, L, qkv_bias, "unmerged"),
        ("v", kv * hd, H, L, qkv_bias, "unmerged"),
        ("gate", inter, H, L, False, "unmerged"),
        ("up", inter, H, L, False, "unmerged"),
        ("qkv", (heads + 2 * kv) * hd, H, L, qkv_bias, "merged"),
        ("gate_up", 2 * inter, H, L, False, "merged"),
        ("o", H, heads * hd, L, False, "both"),
        ("down", H, inter, L, False, "both"),
        ("lm_head", V, H, 1, False, "both"),
    ]
    return [
        {"name": n, "N": N, "K": K, "calls": c, "bias": b, "layout": lay}
        for n, N, K, c, b, lay in rows
    ]


def step_bytes(shapes: list[dict], layout: str) -> int:
    return sum(
        2 * s["N"] * s["K"] * s["calls"]
        for s in shapes
        if s["layout"] in (layout, "both")
    )


def _graph_ms(calls, reps: int = 5) -> float:
    """ms per call: capture `calls` (closures) in one CUDA graph, replay."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for fn in calls:
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for fn in calls:
            fn()
    g.replay()
    g.replay()
    torch.cuda.synchronize()
    a = torch.cuda.Event(enable_timing=True)
    b = torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(reps):
        g.replay()
    b.record()
    torch.cuda.synchronize()
    ms = a.elapsed_time(b) / (reps * len(calls))
    del g
    return ms


class Cell:
    """Weights (rotated copies), input and bias for one (N, K, M)."""

    def __init__(self, N, K, M, bias, gen):
        wbytes = 2 * N * K
        self.copies = max(1, min(16, math.ceil(L2_FLUSH_BYTES / wbytes)))
        self.ws = [
            torch.randn(N, K, device="cuda", dtype=torch.float16, generator=gen)
            / math.sqrt(K)
            for _ in range(self.copies)
        ]
        self.x = torch.randn(M, K, device="cuda", dtype=torch.float16, generator=gen)
        self.b = (
            torch.randn(N, device="cuda", dtype=torch.float16, generator=gen)
            if bias
            else None
        )
        self.n_calls = self.copies * max(1, math.ceil(8 / self.copies))
        self.bytes = wbytes + 2 * M * K + 2 * M * N + (2 * N if bias else 0)

    def torch_calls(self):
        F = torch.nn.functional
        return [
            (lambda w=self.ws[i % self.copies]: F.linear(self.x, w, self.b))
            for i in range(self.n_calls)
        ]

    def kernel_calls(self, cfg):
        from server.kernels.skinny_gemm import skinny_linear

        return [
            (lambda w=self.ws[i % self.copies]: skinny_linear(self.x, w, self.b, cfg))
            for i in range(self.n_calls)
        ]


def numerics(cell: Cell, cfg) -> dict:
    from server.kernels.skinny_gemm import skinny_linear

    w = cell.ws[0]
    ref = torch.nn.functional.linear(
        cell.x.float(), w.float(), None if cell.b is None else cell.b.float()
    )
    t = torch.nn.functional.linear(cell.x, w, cell.b)
    k = skinny_linear(cell.x, w, cell.b, cfg)
    k2 = skinny_linear(cell.x, w, cell.b, cfg)
    scale = ref.abs().max().item()
    err_k = (k.float() - ref).abs().max().item()
    err_t = (t.float() - ref).abs().max().item()
    return {
        "max_abs_err_kernel_vs_fp32": err_k,
        "max_abs_err_torch_vs_fp32": err_t,
        "max_abs_diff_kernel_vs_torch": (k.float() - t.float()).abs().max().item(),
        "frac_elems_bitwise_equal_torch": (k == t).float().mean().item(),
        "deterministic": bool(torch.equal(k, k2)),
        "ok": err_k <= err_t + scale * 2**-10,
    }


def spread(v):
    return {"mean": statistics.fmean(v), "min": min(v), "max": max(v), "runs": v}


def copy_bandwidth(nbytes: int = 512 << 20, reps: int = 10) -> dict:
    """Device-to-device copy: read + write bytes over time, best of reps."""
    a = torch.empty(nbytes // 2, dtype=torch.float16, device="cuda")
    b = torch.empty_like(a)
    for _ in range(3):
        b.copy_(a)
    torch.cuda.synchronize()
    out = []
    for _ in range(reps):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        b.copy_(a)
        e1.record()
        torch.cuda.synchronize()
        out.append(2 * nbytes / (e0.elapsed_time(e1) * 1e-3) / 1e9)
    del a, b
    torch.cuda.empty_cache()
    return {"gbs": spread(out), "bytes": nbytes}


def bench_shape(s, M, repeats, gen, quick=False) -> dict:
    from server.kernels.skinny_gemm import candidate_configs

    cell = Cell(s["N"], s["K"], M, s["bias"], gen)
    cfgs = candidate_configs(
        M, s["N"], s["K"], dot_ok=torch.cuda.get_device_capability() >= (8, 0)
    )
    if quick:
        cfgs = cfgs[:4]
    tuned = []
    for cfg in cfgs:
        try:
            tuned.append((_graph_ms(cell.kernel_calls(cfg), reps=3), cfg))
        except Exception as e:  # noqa: BLE001 - a config that fails to compile
            print(f"  cfg {cfg} failed: {type(e).__name__}: {e}", flush=True)
    tuned.sort(key=lambda t: t[0])
    best = tuned[0][1] if tuned else None
    t_ms, k_ms = [], []
    for _ in range(repeats):
        t_ms.append(_graph_ms(cell.torch_calls()))
        if best is not None:
            k_ms.append(_graph_ms(cell.kernel_calls(best)))
    nbytes = cell.bytes

    def gbs(ms):
        return nbytes / (ms * 1e-3) / 1e9

    row = {
        "shape": s["name"],
        "N": s["N"],
        "K": s["K"],
        "M": M,
        "bias": s["bias"],
        "weight_copies": cell.copies,
        "calls_per_graph": cell.n_calls,
        "bytes_per_call": cell.bytes,
        "torch_ms": spread(t_ms),
        "torch_gbs_best": gbs(min(t_ms)),
        "torch_gbs_mean": gbs(statistics.fmean(t_ms)),
        "configs_tried": len(tuned),
        "configs_failed": len(cfgs) - len(tuned),
    }
    if best is None:  # no config compiled or ran: torch only
        row.update(
            kernel_ms=None,
            kernel_wins=False,
            speedup_mean=None,
            best_cfg=None,
            numerics={"ok": False, "error": "no kernel config ran"},
        )
    else:
        row.update(
            kernel_ms=spread(k_ms),
            kernel_gbs_best=gbs(min(k_ms)),
            kernel_gbs_mean=gbs(statistics.fmean(k_ms)),
            speedup_mean=statistics.fmean(t_ms) / statistics.fmean(k_ms),
            kernel_wins=max(k_ms) < min(t_ms),
            best_cfg=best,
            top_configs=[{"ms": ms, "cfg": c} for ms, c in tuned[:5]],
            numerics=numerics(cell, best),
        )
    del cell
    torch.cuda.empty_cache()
    return row


def predict(rows, shapes, layout: str, use_table: bool) -> dict:
    """GEMM ms per decode step from the per-call means: sum over the step's
    projections of calls x (kernel if it wins and use_table, else torch)."""
    by = {(r["shape"], r["M"]): r for r in rows}
    out = {}
    for M in sorted({r["M"] for r in rows}):
        tot = 0.0
        for s in shapes:
            if s["layout"] not in (layout, "both"):
                continue
            r = by[(s["name"], M)]
            ms = r["torch_ms"]["mean"]
            if use_table and r["kernel_wins"] and r["numerics"]["ok"]:
                ms = r["kernel_ms"]["mean"]
            tot += s["calls"] * ms
        out[str(M)] = tot
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--ms", nargs="+", type=int, default=list(MS))
    p.add_argument("--repeats", type=int, default=7)
    p.add_argument("--peak-gbs", type=float, default=320.0, help="spec DRAM GB/s")
    p.add_argument("--quick", action="store_true", help="first 4 configs only")
    p.add_argument("--label", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--table-out", default=None)
    a = p.parse_args(argv)
    if not torch.cuda.is_available():
        print("[!] no CUDA; gemv bench is a no-op here")
        return 0
    from transformers import AutoConfig

    from bench.provenance import git_state

    cfg = AutoConfig.from_pretrained(a.model)
    shapes = model_shapes(cfg)
    dev = torch.cuda.get_device_name(0)
    sfx = f"_{a.label}" if a.label else ""
    out = a.out or f"results/gemv_bench{sfx}.json"
    table_out = a.table_out or f"results/gemv_dispatch{sfx}.json"
    wbytes = step_bytes(shapes, "unmerged")
    assert wbytes == step_bytes(shapes, "merged")
    floor_ms = wbytes / (a.peak_gbs * 1e9) * 1e3
    copy = copy_bandwidth()
    print(
        f"{dev}: {wbytes / 1e9:.3f} GB fp16 weights per decode step; floor "
        f"{floor_ms:.2f} ms at {a.peak_gbs:.0f} GB/s spec; device copy "
        f"{copy['gbs']['max']:.0f} GB/s best "
        f"({wbytes / (copy['gbs']['max'] * 1e9) * 1e3:.2f} ms at that rate)",
        flush=True,
    )
    gen = torch.Generator(device="cuda").manual_seed(0)
    rows = []
    for s in shapes:
        for M in a.ms:
            r = bench_shape(s, M, a.repeats, gen, a.quick)
            rows.append(r)
            if r["kernel_ms"] is None:
                print(f"{s['name']} M={M}: no kernel config ran", flush=True)
                continue
            print(
                f"{s['name']:>8} N={s['N']:>6} K={s['K']:>5} M={M:>2}: torch "
                f"{r['torch_ms']['mean'] * 1e3:8.1f} us ({r['torch_gbs_mean']:5.0f} GB/s) "
                f"kernel {r['kernel_ms']['mean'] * 1e3:8.1f} us "
                f"({r['kernel_gbs_mean']:5.0f} GB/s) x{r['speedup_mean']:.3f} "
                f"{'WIN' if r['kernel_wins'] else '   '} "
                f"{'' if r['numerics']['ok'] else 'NUMERICS FAIL'} {r['best_cfg']}",
                flush=True,
            )
    pred = {
        "torch_unmerged": predict(rows, shapes, "unmerged", False),
        "torch_merged": predict(rows, shapes, "merged", False),
        "table_unmerged": predict(rows, shapes, "unmerged", True),
        "table_merged": predict(rows, shapes, "merged", True),
    }
    for k, v in pred.items():
        print(
            f"predicted GEMM ms/step {k}: "
            + ", ".join(f"M={m} {x:.2f}" for m, x in v.items())
        )
    entries = [
        {
            "M": r["M"],
            "N": r["N"],
            "K": r["K"],
            "shape": r["shape"],
            "use": bool(r["kernel_wins"] and r["numerics"]["ok"]),
            "speedup_mean": r["speedup_mean"],
            "cfg": r["best_cfg"],
        }
        for r in rows
    ]
    env = {
        "date": datetime.datetime.now().astimezone().isoformat(timespec="minutes"),
        "device": dev,
        "torch": torch.__version__,
        "triton": __import__("triton").__version__,
        "model": a.model,
        **git_state(),
    }
    doc = {
        "environment": env,
        "args": vars(a),
        "weight_bytes_per_step": wbytes,
        "peak_gbs_spec": a.peak_gbs,
        "floor_ms_at_spec_peak": floor_ms,
        "copy_bandwidth": copy,
        "floor_ms_at_copy_bandwidth": wbytes / (copy["gbs"]["max"] * 1e9) * 1e3,
        "shapes": shapes,
        "predicted_gemm_ms_per_step": pred,
        "rows": rows,
    }
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        json.dump(doc, f, indent=2)
    with open(table_out, "w") as f:
        json.dump(
            {"device": dev, "model": a.model, "source": out, "entries": entries},
            f,
            indent=2,
        )
    print(
        f"wrote {out} and {table_out} ({sum(e['use'] for e in entries)} kernel cells)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
