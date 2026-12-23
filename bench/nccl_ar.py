"""All-reduce latency between two ranks at the decode step's shapes
(docs/tp7b_gap.md).

A two-GPU decode step all-reduces twice per decoder layer (after o_proj and
after down_proj), each time a [rows, hidden] fp16 tensor: 56 all-reduces of
[32, 3584] per step for Qwen2.5-7B at batch 32. Per row count it times:

    eager   one all_reduce at a time, CUDA events around --iters of them
    graph   --per-graph all-reduces captured in one CUDA graph, replayed
            --replays times, as the captured decode step runs them

and reports microseconds per all-reduce. The NCCL settings come from the
environment (NCCL_PROTO, NCCL_ALGO, NCCL_P2P_DISABLE, ...), which NCCL reads
when the group starts, so each setting is its own run of this module; the
NCCL_* variables seen are recorded with the result. On CPU (gloo) only the
eager timing runs, by wall clock.

    python -m bench.nccl_ar --out results/nccl_ar_default.json
    NCCL_PROTO=LL python -m bench.nccl_ar --out results/nccl_ar_ll.json
    python -m bench.nccl_ar --device cpu --rows 1 4 --iters 20 --out r.json
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import statistics
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _time_eager(x, iters: int, cuda: bool) -> float:
    """Microseconds per all_reduce, one at a time."""
    if cuda:
        a, b = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        torch.cuda.synchronize()
        a.record()
        for _ in range(iters):
            dist.all_reduce(x)
        b.record()
        torch.cuda.synchronize()
        return 1e3 * a.elapsed_time(b) / iters
    t = time.perf_counter()
    for _ in range(iters):
        dist.all_reduce(x)
    return 1e6 * (time.perf_counter() - t) / iters


def _time_graph(x, per_graph: int, replays: int) -> float:
    """Microseconds per all_reduce inside a captured graph of per_graph."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            dist.all_reduce(x)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(per_graph):
            dist.all_reduce(x)
    g.replay()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(replays):
        g.replay()
    b.record()
    torch.cuda.synchronize()
    return 1e3 * a.elapsed_time(b) / (replays * per_graph)


def _rank(rank, a, port, q):
    cuda = a.device == "cuda"
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ["MASTER_PORT"] = str(port)
    try:
        if cuda:
            torch.cuda.set_device(rank)
        dist.init_process_group("nccl" if cuda else "gloo", rank=rank, world_size=2)
        dev = f"cuda:{rank}" if cuda else "cpu"
        dtype = torch.float16 if cuda else torch.float32
        rows = {}
        for n in a.rows:
            x = torch.randn(n, a.hidden, device=dev, dtype=dtype)
            for _ in range(a.warmup):
                dist.all_reduce(x)
            eager = [_time_eager(x, a.iters, cuda) for _ in range(a.repeats)]
            row = {"bytes": x.numel() * x.element_size(), "eager_us": eager}
            if cuda:
                row["graph_us"] = [
                    _time_graph(x, a.per_graph, a.replays) for _ in range(a.repeats)
                ]
            # the sum is the same on both ranks (a correctness spot check)
            y = torch.full((4,), float(rank + 1), device=dev, dtype=dtype)
            dist.all_reduce(y)
            row["sum_ok"] = bool((y == 3).all())
            rows[str(n)] = row
        q.put({"rank": rank, "rows": rows})
    except Exception:  # noqa: BLE001
        import traceback

        q.put({"rank": rank, "error": traceback.format_exc()})
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def summarize(rows: dict) -> dict:
    out = {}
    for n, r in rows.items():
        out[n] = {
            "bytes": r["bytes"],
            "eager_us_median": statistics.median(r["eager_us"]),
        }
        if "graph_us" in r:
            out[n]["graph_us_median"] = statistics.median(r["graph_us"])
    return out


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--hidden", type=int, default=3584)
    p.add_argument("--rows", type=int, nargs="+", default=[1, 8, 32])
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--per-graph", type=int, default=56)
    p.add_argument("--replays", type=int, default=20)
    p.add_argument("--out", required=True)
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_rank, args=(r, a, port, q)) for r in range(2)]
    for pr in procs:
        pr.start()
    got = {}
    for _ in range(2):
        m = q.get(timeout=600)
        got[m["rank"]] = m
    for pr in procs:
        pr.join(timeout=60)
        if pr.is_alive():
            pr.kill()
            pr.join(timeout=30)
    errors = {k: v["error"] for k, v in got.items() if "error" in v}
    nccl = None
    if a.device == "cuda" and not errors:
        try:
            nccl = ".".join(map(str, torch.cuda.nccl.version()))
        except Exception:  # noqa: BLE001
            nccl = None
    out = {
        "args": vars(a),
        "env": {k: v for k, v in sorted(os.environ.items()) if k.startswith("NCCL_")},
        "torch": torch.__version__,
        "nccl": nccl,
        "exitcodes": [pr.exitcode for pr in procs],
        "errors": errors,
        "ranks": {str(k): v.get("rows") for k, v in sorted(got.items())},
        "summary": {
            str(k): summarize(v["rows"]) for k, v in got.items() if "rows" in v
        },
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({"env": out["env"], "summary": out["summary"]}, indent=1))
    ok = not errors and all(c == 0 for c in out["exitcodes"])
    ok = ok and all(r["sum_ok"] for v in got.values() for r in v["rows"].values())
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
