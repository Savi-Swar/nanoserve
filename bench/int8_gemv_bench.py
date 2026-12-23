"""Microbench for the int8 decode GEMV (server/kernels/int8_gemv.py) on a
CUDA card: for every projection shape of a model's decoder blocks and each
row count, time fp16 F.linear (cuBLAS), torch's aten._weight_int8pack_mm,
and the Triton kernel at each candidate config, and write the best config
per shape as a table int8_gemv.load_table reads.

Timing is gemv_bench's: calls captured in one CUDA graph and replayed, the
weights rotated over enough copies to overflow the L2, so each call reads
its weights from DRAM. The three arms are timed in a rotating order inside
every repeat (fp16, aten, kernel; then aten, kernel, fp16; ...), so drift
hits all three alike. The file is rewritten after every shape.

Compiling is part of the test. Before any timing, every (rows, bias,
config) the tuning will launch is compiled in child processes, each config
under its own timeout (--compile-timeout): a config that does not finish
compiling is killed, recorded and skipped, and the child restarts at the next
one. Compile seconds are logged per config, and the file is rewritten after
every one. The timing then runs from Triton's on-disk cache. (The first T4
profile lost its cap to one config Triton did not finish compiling,
docs/int8_gemv_t4.md.) --deadline stops starting new shapes once that many
seconds have passed, so the table holds what finished.

Unscored: the T4 profile session (docs/int8_gemv_t4.md) runs it to pick
the configs and to see whether the kernel is worth a scored session.

    uv run python -m bench.int8_gemv_bench --model Qwen/Qwen2.5-1.5B-Instruct \\
        --rows 1 2 4 8 --out results/int8_gemv_bench.json \\
        --table results/int8_gemv_table.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import queue
import signal
import statistics
import subprocess
import sys
import threading
import time

import torch

from bench.gemv_bench import L2_FLUSH_BYTES, _graph_ms, copy_bandwidth, spread

# block_n x block_k x split_k x num_warps; configs whose [rows, block_n,
# block_k] product would not fit in registers are dropped by fits()
GRID = {
    "block_n": [32, 64, 128],
    "block_k": [64, 128, 256],
    "split_k": [1, 2],
    "num_warps": [4, 8],
}


# "cpu" (with TRITON_INTERPRET=1) runs the whole bench through Triton's
# interpreter, for the end-to-end test (tests/test_int8_gemv_interpret.py);
# its timings mean nothing
DEVICE = os.environ.get("INT8_GEMV_DEVICE", "cuda")


def time_ms(calls, reps: int = 5) -> float:
    """ms per call: gemv_bench's CUDA-graph timing on CUDA, a wall clock
    loop elsewhere."""
    if DEVICE == "cuda":
        return _graph_ms(calls, reps)
    t = time.perf_counter()
    for _ in range(reps):
        for fn in calls:
            fn()
    return (time.perf_counter() - t) * 1e3 / (reps * len(calls))


def model_shapes(model: str) -> list[dict]:
    """The decoder block's projections from the model's config, with the
    count per step (layers)."""
    from transformers import AutoConfig

    c = AutoConfig.from_pretrained(model)
    h, inter, L = c.hidden_size, c.intermediate_size, c.num_hidden_layers
    hd = h // c.num_attention_heads
    kv = c.num_key_value_heads * hd
    bias = bool(getattr(c, "attention_bias", True))  # Qwen2: q, k, v biased
    return [
        {"name": "q", "N": h, "K": h, "bias": bias, "count": L},
        {"name": "k", "N": kv, "K": h, "bias": bias, "count": L},
        {"name": "v", "N": kv, "K": h, "bias": bias, "count": L},
        {"name": "o", "N": h, "K": h, "bias": False, "count": L},
        {"name": "gate", "N": inter, "K": h, "bias": False, "count": L},
        {"name": "up", "N": inter, "K": h, "bias": False, "count": L},
        {"name": "down", "N": h, "K": inter, "bias": False, "count": L},
    ]


def unique_shapes(shapes: list[dict]) -> list[dict]:
    """One entry per (N, K, bias), its count the sum of its projections'."""
    out: dict[tuple, dict] = {}
    for s in shapes:
        k = (s["N"], s["K"], s["bias"])
        if k in out:
            out[k]["count"] += s["count"]
            out[k]["name"] += "+" + s["name"]
        else:
            out[k] = dict(s)
    return list(out.values())


def fits(M: int, cfg: dict) -> bool:
    from server.kernels.int8_gemv import fits as kernel_fits

    return kernel_fits(M, cfg)


def candidates(M: int, N: int, K: int, quick: bool = False) -> list[dict]:
    keys = list(GRID)
    out = []
    for vals in itertools.product(*(GRID[k] for k in keys)):
        cfg = dict(zip(keys, vals))
        if not fits(M, cfg) or cfg["block_n"] > max(16, N):
            continue
        if cfg["split_k"] > 1 and K // cfg["split_k"] < cfg["block_k"]:
            continue
        out.append(cfg)
    return out[:6] if quick else out


class Cell:
    """fp16 weights, their int8 quantization, input and bias for one (N, K,
    M), rotated over enough copies that each call reads DRAM."""

    def __init__(self, N, K, M, bias, gen):
        from server.weight_quant import int8_quantize

        self.copies = max(1, min(16, math.ceil(L2_FLUSH_BYTES / (N * K))))
        self.w = [
            torch.randn(N, K, device=DEVICE, dtype=torch.float16, generator=gen)
            / math.sqrt(K)
            for _ in range(self.copies)
        ]
        self.q, self.s = [], []
        for w in self.w:
            q, s = int8_quantize(w)
            self.q.append(q)
            self.s.append(s.half())
        self.x = torch.randn(M, K, device=DEVICE, dtype=torch.float16, generator=gen)
        self.b = (
            torch.randn(N, device=DEVICE, dtype=torch.float16, generator=gen) * 0.1
            if bias
            else None
        )
        self.n_calls = self.copies * max(1, math.ceil(8 / self.copies))
        io = 2 * M * K + 2 * M * N + (2 * N if bias else 0)
        self.bytes = {"fp16": 2 * N * K + io, "int8": N * K + 2 * N + io}

    def fp16_calls(self):
        F = torch.nn.functional
        return [
            (lambda w=self.w[i % self.copies]: F.linear(self.x, w, self.b))
            for i in range(self.n_calls)
        ]

    def aten_calls(self):
        def call(i):
            y = torch.ops.aten._weight_int8pack_mm(self.x, self.q[i], self.s[i])
            return y + self.b if self.b is not None else y

        return [(lambda i=i % self.copies: call(i)) for i in range(self.n_calls)]

    def kernel_calls(self, cfg):
        from server.kernels.int8_gemv import int8_gemv

        return [
            (
                lambda i=i % self.copies: int8_gemv(
                    self.x, self.q[i], self.s[i], self.b, cfg
                )
            )
            for i in range(self.n_calls)
        ]


def numerics(cell: Cell, cfg: dict) -> dict:
    """The kernel against the exact result, inside its bound; and against
    torch's CUDA kernel."""
    from server.kernels import int8_gemv as ig

    q, s = cell.q[0], cell.s[0]
    y = ig.int8_gemv(cell.x, q, s, cell.b, cfg).double()
    ref = ig.reference(cell.x, q, s, cell.b)
    tol = ig.tolerance(cell.x, q, s, cell.b, cfg)
    t = torch.ops.aten._weight_int8pack_mm(cell.x, q, s).double()
    if cell.b is not None:
        t = t + cell.b.double()
    err = (y - ref).abs()
    return {
        "ok": bool((err <= tol).all()),
        "worst_err_over_tol": float((err / tol).max()),
        "max_abs_err": float(err.max()),
        "max_abs_vs_aten": float((y - t).abs().max()),
        "aten_worst_err_over_seq_tol": float(
            ((t - ref).abs() / ig.tolerance(cell.x, q, s, cell.b)).max()
        ),
    }


def compile_key(M: int, bias: bool, cfg: dict) -> str:
    """What a launch compiles for: the rows (Triton specializes an int
    argument equal to 1 or divisible by 16, and BLOCK_M follows the rows),
    the bias flag and the config. Every model shape has N, K and strides
    divisible by 16, so one compile serves them all."""
    return json.dumps([M, bias, cfg], sort_keys=True)


def compile_child(jobs_path: str) -> int:
    """In a child process: launch the kernel once per job (compiling it into
    Triton's cache) and print COMPILED <i> <seconds> after each."""
    from server.kernels.int8_gemv import int8_gemv

    jobs = json.load(open(jobs_path))
    start = int(os.environ.get("INT8_GEMV_START", "0"))
    for i in range(start, len(jobs)):
        M, bias, cfg = json.loads(jobs[i])
        K = 1536
        x = torch.randn(M, K, device=DEVICE, dtype=torch.float16)
        q = torch.randint(-127, 128, (256, K), device=DEVICE, dtype=torch.int8)
        sc = torch.rand(256, device=DEVICE, dtype=torch.float16) * 0.01
        b = torch.randn(256, device=DEVICE, dtype=torch.float16) if bias else None
        t = time.time()
        int8_gemv(x, q, sc, b, cfg)
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        print(f"COMPILED {i} {time.time() - t:.2f}", flush=True)
    return 0


START_S = 60.0
CHILD_CMD = [sys.executable, "-m", "bench.int8_gemv_bench", "--compile-child"]


def precompile(
    jobs: list[str], timeout_s: float, workers: int, on_job, log=print, cmd=None
):
    """Compile every job in `workers` child processes, each job under
    timeout_s. on_job(key, record) is called after every job; a record is
    {"seconds": s} or {"timeout": timeout_s} or {"error": rc}."""
    import tempfile

    shards = [jobs[w::workers] for w in range(workers)]
    lock = threading.Lock()

    def run_shard(shard):
        if not shard:
            return
        fd, path = tempfile.mkstemp(suffix=".json")
        with os.fdopen(fd, "w") as f:
            json.dump(shard, f)
        i = 0
        while i < len(shard):
            p = subprocess.Popen(
                [*(cmd or CHILD_CMD), path],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                env={**os.environ, "INT8_GEMV_START": str(i)},
                start_new_session=True,
            )
            lines: queue.Queue = queue.Queue()
            threading.Thread(
                target=lambda: [lines.put(x) for x in p.stdout] + [lines.put(None)],
                daemon=True,
            ).start()
            # the first job's clock includes the child's start (imports,
            # CUDA context): give it START_S more
            limit = timeout_s + START_S
            while i < len(shard):
                try:
                    line = lines.get(timeout=limit)
                except queue.Empty:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait()
                    with lock:
                        on_job(shard[i], {"timeout": timeout_s})
                    log(f"compile timeout: {shard[i]}")
                    i += 1
                    break
                if line is None:  # the child died on this job
                    p.wait()
                    with lock:
                        on_job(shard[i], {"error": p.returncode})
                    log(f"compile error rc={p.returncode}: {shard[i]}")
                    i += 1
                    break
                if line.startswith("COMPILED "):
                    _, idx, sec = line.split()
                    assert int(idx) == i, (idx, i)
                    with lock:
                        on_job(shard[i], {"seconds": float(sec)})
                    i += 1
                    limit = timeout_s
            else:
                p.wait()
        os.unlink(path)

    threads = [threading.Thread(target=run_shard, args=(sh,)) for sh in shards]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


def bench_shape(
    s: dict, M: int, repeats: int, gen, quick=False, log=print, compiled=None
) -> dict:
    cell = Cell(s["N"], s["K"], M, s["bias"], gen)
    tuned, failed = [], []
    for cfg in candidates(M, s["N"], s["K"], quick):
        rec = (compiled or {}).get(compile_key(M, s["bias"], cfg))
        if compiled is not None and (rec is None or "seconds" not in rec):
            failed.append({"cfg": cfg, "error": f"not compiled: {rec}"})
            continue
        try:
            tuned.append((time_ms(cell.kernel_calls(cfg), reps=3), cfg))
        except Exception as e:  # noqa: BLE001 - a config that fails to compile
            failed.append({"cfg": cfg, "error": f"{type(e).__name__}: {e}"[:200]})
    tuned.sort(key=lambda t: t[0])
    best = tuned[0][1] if tuned else None
    arms = {"fp16": cell.fp16_calls, "aten": cell.aten_calls}
    if best is not None:
        arms["kernel"] = lambda: cell.kernel_calls(best)
    names = list(arms)
    ms = {a: [] for a in names}
    for r in range(repeats):
        for a in names[r % len(names) :] + names[: r % len(names)]:
            ms[a].append(time_ms(arms[a]()))

    def gbs(arm, v):
        nb = cell.bytes["fp16" if arm == "fp16" else "int8"]
        return nb / (v * 1e-3) / 1e9

    row = {
        "shape": s["name"],
        "N": s["N"],
        "K": s["K"],
        "M": M,
        "bias": s["bias"],
        "count": s["count"],
        "weight_copies": cell.copies,
        "bytes_per_call": cell.bytes,
        "ms": {a: spread(v) for a, v in ms.items()},
        "gbs_best": {a: gbs(a, min(v)) for a, v in ms.items()},
        "configs_tried": len(tuned),
        "configs_failed": failed[:5],
        "n_failed": len(failed),
        "best_cfg": best,
        "top_configs": [{"ms": t, "cfg": c} for t, c in tuned[:5]],
    }
    if best is not None:
        k, f, t = (statistics.fmean(ms[a]) for a in ("kernel", "fp16", "aten"))
        row.update(
            kernel_over_fp16_time=k / f,
            kernel_over_aten_time=k / t,
            kernel_beats_fp16=max(ms["kernel"]) < min(ms["fp16"]),
            numerics=numerics(cell, best),
        )
    log(
        f"{s['name']} M={M}: "
        + ", ".join(f"{a} {statistics.fmean(v) * 1e3:.1f} us" for a, v in ms.items())
        + f"; best {best}; {len(failed)} configs failed"
    )
    arms.clear()  # drop the closures over the cell's weights before freeing
    return row


def step_estimate(rows: list[dict]) -> dict:
    """Per row count: the decoder blocks' projection time per step, summed
    over every projection (mean ms times count), for each arm."""
    out = {}
    for M in sorted({r["M"] for r in rows}):
        rs = [r for r in rows if r["M"] == M]
        est = {
            a: sum(statistics.fmean(r["ms"][a]["runs"]) * r["count"] for r in rs)
            for a in ("fp16", "aten", "kernel")
            if all(a in r["ms"] for r in rs)
        }
        out[str(M)] = est
    return out


def table_of(report: dict, source: str) -> dict:
    """The best config per shape so far, as int8_gemv.load_table reads it."""
    return {
        "model": report["model"],
        "gpu": report["gpu"],
        "capability": report["capability"],
        "source": os.path.basename(source),
        "entries": [
            {"M": r["M"], "N": r["N"], "K": r["K"], "cfg": r["best_cfg"]}
            for r in report["rows"]
            if r["best_cfg"] is not None
        ],
    }


def write(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(path + ".tmp", path)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--rows", nargs="+", type=int, default=[1, 2, 4, 8])
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--quick", action="store_true", help="6 configs per shape")
    p.add_argument("--out", default="results/int8_gemv_bench.json")
    p.add_argument("--table", default="results/int8_gemv_table.json")
    p.add_argument("--compile-timeout", type=float, default=30.0)
    p.add_argument("--compile-workers", type=int, default=3)
    p.add_argument("--deadline", type=float, default=0, help="seconds; 0 = none")
    p.add_argument("--compile-child", default=None, help=argparse.SUPPRESS)
    p.add_argument(
        "--shapes-json",
        default=None,
        help="a JSON list of shapes in place of the model's (for tests)",
    )
    a = p.parse_args(argv)
    if a.compile_child:
        return compile_child(a.compile_child)
    cuda = DEVICE == "cuda"
    if cuda and not torch.cuda.is_available():
        raise SystemExit("needs a CUDA card")
    t0 = time.time()
    if a.shapes_json:
        shapes = unique_shapes(json.load(open(a.shapes_json)))
    else:
        shapes = unique_shapes(model_shapes(a.model))
    gen = torch.Generator(device=DEVICE).manual_seed(0)
    report = {
        "model": a.model,
        "device": DEVICE,
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
        "capability": list(torch.cuda.get_device_capability(0)) if cuda else None,
        "torch": torch.__version__,
        "args": vars(a),
        "copy_bandwidth": copy_bandwidth() if cuda else None,
        "rows": [],
        "complete": False,
    }
    write(a.out, report)
    jobs = sorted(
        {
            compile_key(M, sh["bias"], cfg)
            for M in a.rows
            for sh in shapes
            for cfg in candidates(M, sh["N"], sh["K"], a.quick)
        }
    )
    report["compile"] = {"timeout_s": a.compile_timeout, "jobs": len(jobs), "done": {}}

    def on_job(key, rec):
        report["compile"]["done"][key] = rec
        report["seconds"] = round(time.time() - t0, 1)
        write(a.out, report)

    precompile(jobs, a.compile_timeout, a.compile_workers, on_job)
    done = report["compile"]["done"]
    report["compile"]["timeouts"] = sorted(k for k, v in done.items() if "timeout" in v)
    report["compile"]["errors"] = sorted(k for k, v in done.items() if "error" in v)
    report["compile"]["seconds_total"] = round(
        sum(v.get("seconds", 0) for v in done.values()), 1
    )
    report["compile"]["wall_s"] = round(time.time() - t0, 1)
    print(
        f"compiled {sum('seconds' in v for v in done.values())} of {len(jobs)}; "
        f"{len(report['compile']['timeouts'])} timed out, "
        f"{len(report['compile']['errors'])} failed",
        flush=True,
    )
    write(a.out, report)
    for M in a.rows:
        for s in shapes:
            if a.deadline and time.time() - t0 > a.deadline:
                report.setdefault("stopped_at_deadline", {"M": M, "shape": s["name"]})
                break
            report["rows"].append(
                bench_shape(s, M, a.repeats, gen, a.quick, compiled=done)
            )
            if cuda:
                torch.cuda.empty_cache()
            report["seconds"] = round(time.time() - t0, 1)
            report["step_ms"] = step_estimate(report["rows"])
            write(a.out, report)
            write(a.table, table_of(report, a.out))
    report["complete"] = True
    write(a.out, report)
    print(json.dumps(report["step_ms"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
