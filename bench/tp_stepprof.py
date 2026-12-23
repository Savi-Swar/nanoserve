"""Where nanoserve's two-GPU decode step goes (docs/tp7b_gap.md).

Two ranks, as `serve.py --tp 2` runs them: rank 0 builds the served engine
(`CompiledGraphPagedEngine`, max batch and block pool as given) and drives
its batch state directly, with no HTTP server and no engine loop; rank 1 runs
`worker_loop`, replaying rank 0's operations. Both processes wrap
`PagedBatchState.add` and `.step`, so each rank knows the pass and the step
it is in.

Passes of `--batch` rows, each prompt then `--max-tokens` tokens, greedy:

    pass 0   warm-up: the compiles and graph captures happen here
    pass 1   clean: each step's wall time on both ranks, and rank 0's
             control-channel send (`TPControl.send`), with no profiler
    pass 2   profiled: torch.profiler on both ranks over decode steps
             [--window-start, --window-start + --window-steps); per step, the
             GPU kernel time by kind, the GPU's busy time (the union of its
             kernels) and the step's wall time

A step's wall time is the host's view of `state.step()`. On rank 0 it holds
the control send, the token upload, the graph replay (with the NCCL
all-reduces inside it), the greedy sample and the token readback, which
waits for the GPU. Kernels are given to a step by their start time, which
falls inside the step's host range because every step ends with that
readback. Wall time minus busy time is the time the GPU sat idle inside the
step: host work, launches and waiting on the other rank.

Every step's timestamps are kept, and the result says whether the profiled
window lies inside its pass's decode phase (after the pass's first step and
before its last).

    python -m bench.tp_stepprof --model Qwen/Qwen2.5-7B-Instruct --out r.json
    python -m bench.tp_stepprof --tiny --device cpu --batch 4 --max-tokens 12 \\
        --window-start 3 --window-steps 4 --out r.json        # gloo, no GPU
"""

from __future__ import annotations

import argparse
import json
import os
import re
import socket
import statistics
import time

import torch
import torch.multiprocessing as mp

# kernel kinds, first match wins; everything else is "other"
KINDS = (
    # the vocab-split LM head's logits all-gather (server/tensor_parallel.py)
    ("allgather", re.compile(r"allgather|all_gather", re.I)),
    ("allreduce", re.compile(r"nccl|allreduce|all_reduce|cross_device_reduce", re.I)),
    ("sampling", re.compile(r"argmax|argmin|\barg_?max|topk|sort", re.I)),
    (
        "attention",
        re.compile(r"attn|attention|paged|rope|merge_partials", re.I),
    ),
    (
        "gemm",
        re.compile(
            r"gemm|gemv|skinny|cutlass|xmma|sm\d+_.*(tn|nt|nn|tt)\b|turing_|volta_|"
            r"ampere_|matmul|_mm_|splitk|s1688|h1688|s884|h884",
            re.I,
        ),
    ),
    ("memcpy", re.compile(r"memcpy|memset|Memcpy|Memset")),
    ("triton", re.compile(r"^triton_|_kernel$", re.I)),
)


STEP_MARK = "tp_stepprof.step"


def kind(name: str) -> str:
    for k, rx in KINDS:
        if rx.search(name):
            return k
    return "other"


def union_us(intervals: list[tuple[float, float]]) -> float:
    """Total length covered by the intervals (overlaps counted once)."""
    total, end = 0.0, None
    start = None
    for a, b in sorted(intervals):
        if end is None or a > end:
            if end is not None:
                total += end - start
            start, end = a, b
        else:
            end = max(end, b)
    if end is not None:
        total += end - start
    return total


def per_step(steps: list[tuple[float, float]], kernels: list[tuple[str, float, float]]):
    """steps: (start, end) host ranges in the profiler's time base (us);
    kernels: (name, start, end). Each kernel goes to the step whose range
    holds its start. Returns one dict per step: wall, busy, idle, and the
    kernel time by kind."""
    out = []
    for a, b in steps:
        mine = [k for k in kernels if a <= k[1] < b]
        by: dict[str, float] = {}
        for name, s, e in mine:
            by[kind(name)] = by.get(kind(name), 0.0) + (e - s)
        busy = union_us([(s, e) for _, s, e in mine])
        out.append(
            {
                "wall_us": b - a,
                "busy_us": busy,
                "idle_us": (b - a) - busy,
                "kernels": len(mine),
                "by_kind_us": by,
            }
        )
    return out


def split_events(events, cuda_type) -> tuple[list, list]:
    """(kernels, step ranges) from profiler events: every GPU event with a
    duration is a kernel, except the step's record_function, which also
    shows on the GPU timeline as a user annotation spanning the step's
    kernels (the profiling session counted it; docs/tp7b_gap.md). The step
    ranges are that record_function's host ranges."""
    kernels, ranges = [], []
    for e in events:
        r = e.time_range
        if e.device_type == cuda_type:
            if r.end > r.start and e.name != STEP_MARK:
                kernels.append((e.name, float(r.start), float(r.end)))
        elif e.name == STEP_MARK:
            ranges.append((float(r.start), float(r.end)))
    return kernels, ranges


def top_kernels(kernels: list[tuple[str, float, float]], n: int = 40) -> list[dict]:
    acc: dict[str, list] = {}
    for name, s, e in kernels:
        v = acc.setdefault(name, [0.0, 0])
        v[0] += e - s
        v[1] += 1
    rows = sorted(acc.items(), key=lambda kv: -kv[1][0])[:n]
    return [{"name": k, "us": v[0], "count": v[1], "kind": kind(k)} for k, v in rows]


class Clock:
    """Wraps PagedBatchState.add and .step in this process: counts passes
    (one per add of a full batch) and steps within a pass, keeps each step's
    host timestamps, and runs torch.profiler over the window."""

    def __init__(self, a, cuda: bool, sync):
        self.a, self.cuda, self.sync = a, cuda, sync
        self.passes = -1
        self.step_in_pass = 0
        self.steps: list[dict] = []
        self.prof = None
        self.prof_ranges: list[tuple[float, float]] = []
        self.kernels: list[tuple[str, float, float]] = []

    def install(self):
        from server.paged_exec import PagedBatchState

        clock, add0, step0 = self, PagedBatchState.add, PagedBatchState.step

        def add(state, reqs):
            if len(reqs) == clock.a.batch:
                clock.passes += 1
                clock.step_in_pass = 0
            return add0(state, reqs)

        def step(state):
            return clock.timed(lambda: step0(state))

        PagedBatchState.add, PagedBatchState.step = add, step

    def in_window(self) -> bool:
        a = self.a
        return (
            self.passes == 2
            and a.window_start <= self.step_in_pass < a.window_start + a.window_steps
        )

    def timed(self, fn):
        a = self.a
        if self.passes == 2 and self.step_in_pass == a.window_start:
            self.start_profiler()
        prof_step = self.prof is not None and self.in_window()
        t0 = time.perf_counter()
        if prof_step:
            with torch.profiler.record_function(STEP_MARK):
                out = fn()
        else:
            out = fn()
        t1 = time.perf_counter()
        self.steps.append(
            {"pass": self.passes, "step": self.step_in_pass, "t0": t0, "t1": t1}
        )
        self.step_in_pass += 1
        if prof_step and self.step_in_pass == a.window_start + a.window_steps:
            self.stop_profiler()
        return out

    def start_profiler(self):
        acts = [torch.profiler.ProfilerActivity.CPU]
        if self.cuda:
            acts.append(torch.profiler.ProfilerActivity.CUDA)
        self.sync()
        self.prof = torch.profiler.profile(activities=acts)
        self.prof.__enter__()

    def stop_profiler(self):
        from torch.autograd import DeviceType

        self.sync()
        self.prof.__exit__(None, None, None)
        kernels, ranges = split_events(self.prof.events(), DeviceType.CUDA)
        self.kernels += kernels
        self.prof_ranges += ranges
        self.prof = None

    def result(self) -> dict:
        res: dict = {"steps": self.steps}
        prof_steps = sorted(self.prof_ranges)
        res["window"] = {
            "steps": len(prof_steps),
            "per_step": per_step(prof_steps, self.kernels),
            "top_kernels": top_kernels(self.kernels),
            "kernels_total": len(self.kernels),
        }
        pass2 = [s for s in self.steps if s["pass"] == 2]
        win = [s for s in pass2 if self._in(s)]
        res["window"]["inside_decode"] = bool(
            win
            and pass2
            and win[0]["t0"] > pass2[0]["t1"]
            and win[-1]["t1"] < pass2[-1]["t0"]
        )
        res["window"]["host_t0_t1"] = [win[0]["t0"], win[-1]["t1"]] if win else None
        res["decode_t0_t1"] = {
            str(p): [
                min(s["t0"] for s in self.steps if s["pass"] == p),
                max(s["t1"] for s in self.steps if s["pass"] == p),
            ]
            for p in sorted({s["pass"] for s in self.steps})
        }
        return res

    def _in(self, s) -> bool:
        a = self.a
        return a.window_start <= s["step"] < a.window_start + a.window_steps


class ControlTimer:
    """Wraps this rank's TPControl send and recv: each call's op kind,
    duration and timestamps. A worker's recv holds its wait for rank 0."""

    def __init__(self, tp):
        self.calls: list[dict] = []
        send0, recv0 = tp.send, tp.recv

        def send(op):
            t0 = time.perf_counter()
            send0(op)
            self.calls.append(
                {"op": op[0], "kind": "send", "t0": t0, "t1": time.perf_counter()}
            )

        def recv():
            t0 = time.perf_counter()
            op = recv0()
            self.calls.append(
                {"op": op[0], "kind": "recv", "t0": t0, "t1": time.perf_counter()}
            )
            return op

        tp.send, tp.recv = send, recv


def _prompts(tok, n: int) -> list[list[int]]:
    from bench.compare import WORKLOADS

    ps = WORKLOADS["short"]
    # as ModelRunner.encode does for a completion prompt
    return [tok(ps[i % len(ps)], return_tensors=None)["input_ids"] for i in range(n)]


def _drive(runner, a) -> dict:
    """Rank 0: the served engine's state, three passes."""
    from server.engine import CompiledGraphPagedEngine
    from server.request import Request, SamplingParams

    eng = CompiledGraphPagedEngine(
        runner, max_batch=a.batch, num_blocks=a.num_blocks, prefix_cache=False
    )
    st = eng.state
    prompts = _prompts(runner.tokenizer, a.batch)
    tokens = []
    for p in range(3):
        reqs = [
            Request(
                p * 1000 + i,
                "",
                SamplingParams(
                    max_tokens=a.max_tokens, temperature=0.0, ignore_eos=True
                ),
                prompt_ids=list(ids),
            )
            for i, ids in enumerate(prompts)
        ]
        st.add(reqs)
        while st.size:
            done = sorted(st.step())
            if done:
                st.evict(done)
        tokens.append([list(r.output_tokens) for r in reqs])
    return {
        "graph_steps": st.graph_steps,
        # the local argmax (server/tp_argmax.py): whether the state took it,
        # its steps, the alternate recording's replays, and pass 1's tokens,
        # so two runs can be compared token for token
        "local_argmax": bool(getattr(st, "local_argmax", False)),
        "ids_steps": getattr(st, "ids_steps", 0),
        "alt_steps": getattr(st, "alt_steps", 0),
        "tokens": tokens[1],
        "decode_gemm": repr(getattr(eng, "decode_gemm", None)),
        "passes_equal": tokens[0] == tokens[1] == tokens[2],
        "prompt_tokens": [len(x) for x in prompts],
    }


def _rank(rank, a, port, q):
    from server.tensor_parallel import (
        close_process,
        init_process,
        load_runner,
        worker_loop,
    )

    cuda = a.device == "cuda"
    if not cuda:
        torch.set_num_threads(1)
    group, tp = init_process(rank, 2, port, "cuda" if cuda else "cpu")
    dev = f"cuda:{rank}" if cuda else "cpu"
    dtype = torch.float16 if cuda else torch.float32
    kw = {}
    if a.tiny:
        from tests.tiny import tiny_runner

        base = tiny_runner()
        kw = {"model": base.model, "tokenizer": base.tokenizer}
    r = load_runner("tiny" if a.tiny else a.model, rank, 2, group, tp, dev, dtype, **kw)

    def sync():
        if cuda:
            torch.cuda.synchronize(rank)

    r.sync = sync
    clock = Clock(a, cuda, sync)
    clock.install()
    ctl = ControlTimer(tp)
    head = r.model.lm_head
    res = {
        "rank": rank,
        "device": dev,
        # split by vocabulary unless NANOSERVE_TP_VOCAB_HEAD=0
        "lm_head": [type(head).__name__, list(head.weight.shape)],
    }
    try:
        if rank == 0:
            try:
                res.update(_drive(r, a))
            finally:
                # the worker leaves its loop whether or not the drive failed
                tp.send(("stop",))
        else:
            worker_loop(r)
            res["mismatches"] = tp.mismatches
        # the head as the engine left it (LocalArgmaxHead with the switch on)
        res["lm_head_after"] = type(r.model.lm_head).__name__
        res.update(clock.result())
        res["control"] = ctl.calls
    except Exception:  # noqa: BLE001
        import traceback

        res["error"] = traceback.format_exc()
    q.put(res)
    close_process(tp)


def summarize(ranks: dict[int, dict], a) -> dict:
    """Means over pass 1 (clean) and the profiled window, per rank."""
    out = {}
    for rk, res in ranks.items():
        clean = [s for s in res["steps"] if s["pass"] == 1 and s["step"] > 0]
        walls = [1e3 * (s["t1"] - s["t0"]) for s in clean]
        sends = [
            1e3 * (c["t1"] - c["t0"])
            for c in res["control"]
            if c["op"] == "step" and any(s["t0"] <= c["t0"] <= s["t1"] for s in clean)
        ]
        w = res["window"]["per_step"]
        kinds = sorted({k for s in w for k in s["by_kind_us"]})
        out[str(rk)] = {
            "clean_steps": len(clean),
            "clean_step_ms": _stats(walls),
            "control_step_op_ms": _stats(sends),
            "window_steps": len(w),
            "window_inside_decode": res["window"]["inside_decode"],
            "window_wall_ms": _stats([s["wall_us"] / 1e3 for s in w]),
            "window_busy_ms": _stats([s["busy_us"] / 1e3 for s in w]),
            "window_idle_ms": _stats([s["idle_us"] / 1e3 for s in w]),
            "window_kind_ms": {
                k: statistics.fmean(s["by_kind_us"].get(k, 0.0) / 1e3 for s in w)
                for k in kinds
            }
            if w
            else {},
        }
    return out


def _stats(xs: list[float]) -> dict | None:
    if not xs:
        return None
    s = sorted(xs)
    return {
        "n": len(s),
        "mean": statistics.fmean(s),
        "median": statistics.median(s),
        "p10": s[len(s) // 10],
        "p90": s[(9 * len(s)) // 10],
        "min": s[0],
        "max": s[-1],
    }


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--tiny", action="store_true", help="the random test model")
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--num-blocks", type=int, default=576)
    p.add_argument("--window-start", type=int, default=40)
    p.add_argument("--window-steps", type=int, default=20)
    p.add_argument("--out", required=True)
    p.add_argument("--timeout", type=float, default=1800.0)
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    if not 0 < a.window_start < a.window_start + a.window_steps < a.max_tokens - 1:
        raise SystemExit("the window must sit inside the decode steps")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_rank, args=(r, a, port, q)) for r in range(2)]
    for pr in procs:
        pr.start()
    ranks = {}
    deadline = time.time() + a.timeout
    while len(ranks) < 2 and time.time() < deadline:
        try:
            res = q.get(timeout=5)
        except Exception:  # noqa: BLE001 (queue.Empty)
            if not any(pr.is_alive() for pr in procs):
                break
            continue
        ranks[res["rank"]] = res
    for pr in procs:
        pr.join(timeout=60)
        if pr.is_alive():
            pr.kill()
            pr.join(timeout=30)
    errors = {k: v["error"] for k, v in ranks.items() if "error" in v}
    if len(ranks) < 2 or errors:
        print(json.dumps({"ranks_back": sorted(ranks), "errors": errors}, indent=1))
        return 1
    out = {
        "args": vars(a),
        "torch": torch.__version__,
        "exitcodes": [pr.exitcode for pr in procs],
        "summary": summarize(ranks, a),
        "ranks": {str(k): v for k, v in sorted(ranks.items())},
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f)
    print(json.dumps(out["summary"], indent=1))
    ok = all(c == 0 for c in out["exitcodes"]) and ranks[1].get("mismatches") == 0
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
