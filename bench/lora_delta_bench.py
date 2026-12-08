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
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import statistics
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


def main(argv=None) -> int:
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
