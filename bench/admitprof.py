"""Where does time to first token go in a burst? The served engine in-process.

At concurrency 8 and 32 the served 7B on an L4 admits a burst in two
prefills: the first request arrives alone and is prefilled, the batch takes a
decode step, and only then are the rest prefilled together
(docs/l4_admit.md). This bench runs the served service in-process
(server.service.InferenceService, the same engine and flags as serve.py, no
HTTP) and measures two things.

- burst: c requests (c = 8, 32) sent on a fixed schedule, the first at t=0
  and the rest evenly over the next --spread-ms (the client's send spread at
  concurrency 32 was 12 to 18 ms), each generating --burst-tokens tokens.
  Per burst: each request's time to first token (the engine's first-token
  time minus its arrival, the service's ttft_ms) and the engine's order of
  admissions (prefill batch sizes) and decode steps until every request of
  the burst is in the batch. Each (workload, c) starts with one untimed
  burst, so every prompt is cached and every shape warm. Each rep then runs
  the burst with the prefill-first rule off and on (server/engine.py,
  NANOSERVE_PREFILL_FIRST), off first in even reps and on first in odd
  ones, so the two arms see the same card and cache state.
- split: one batched admission of B rows into the served state, run from
  this thread while the engine's worker is idle (blocked on an empty queue):
  the clean wall time (synced around state.add, median of --reps), the
  phase split (gather the cached prefix's KV, the forward, sampling, write
  the new KV into the pool, rebuild the fused tables, the rest) measured in
  a separate pass with a sync around each phase, and one torch.profiler
  pass: GPU kernel time by kind (GEMM, attention, the rest), GPU busy and
  the top kernels. Both admission paths: miss (short prompts, the batched
  prefill) and hit (shared-prefix prompts whose leading blocks are cached).
  Then the batch-1 decode step: the step a lone first request takes.

    python -m bench.admitprof --model Qwen/Qwen2.5-7B-Instruct --out results/admitprof.json
    uv run python -m bench.admitprof --model Qwen/Qwen2.5-0.5B-Instruct --device cpu \\
        --engine paged --concurrency 4 --batches 1 3 --reps 1 --burst-reps 1
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import statistics
import threading
import time

import torch

from server.request import Request, SamplingParams

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMPILED = "paged_fused_graph_compiled"
ATTN_MARKERS = ("fmha", "flash", "attention", "attn")


class Timed:
    """Wrap a callable; accumulate synced wall time and calls in bucket."""

    def __init__(self, fn, sync, bucket: dict, key: str):
        self.fn, self.sync, self.bucket, self.key = fn, sync, bucket, key

    def __call__(self, *a, **k):
        self.sync()
        t = time.perf_counter()
        out = self.fn(*a, **k)
        self.sync()
        self.bucket[self.key] = self.bucket.get(self.key, 0.0) + time.perf_counter() - t
        self.bucket[self.key + "_calls"] = self.bucket.get(self.key + "_calls", 0) + 1
        return out


def workloads() -> dict:
    from bench.compare import WORKLOADS

    return {"short": WORKLOADS["short"], "shared-prefix": WORKLOADS["shared-prefix"]}


def make_service(model, engine: str, max_batch: int, num_blocks: int):
    from server.service import InferenceService

    return InferenceService(
        model,
        engine=engine,
        max_batch=max_batch,
        max_queue=4 * max_batch + 8,
        num_blocks=num_blocks,
        prefix_cache=True,
    )


def num_blocks_for(max_batch: int, max_tokens: int = 128) -> int:
    """bench.compare's pool for the shared-prefix workload at max_batch: the
    larger of the two workloads', so one service serves both."""
    from bench.compare import PROMPT_TOKENS

    per_seq = (PROMPT_TOKENS["shared-prefix"] + max_tokens + 15) // 16 + 1
    return per_seq * max_batch + 32


class EventLog:
    """Record the state's admissions (prefill batch sizes) and decode steps
    in order, by shadowing add/step/launch on the instance."""

    def __init__(self, state):
        self.state, self.events = state, []
        self._orig = {}

    def __enter__(self):
        st = self.state
        for name in ("add", "step", "launch"):
            fn = getattr(st, name, None)
            if fn is None:
                continue
            self._orig[name] = fn

            def wrap(*a, _fn=fn, _name=name, **k):
                if _name == "add":
                    self.events.append(("add", len(a[0])))
                else:
                    self.events.append(("step", st.size))
                return _fn(*a, **k)

            setattr(st, name, wrap)
        return self

    def __exit__(self, *exc):
        for name in self._orig:
            delattr(self.state, name)


def until_full(events: list[tuple], c: int) -> list[tuple]:
    """The events up to the first decode step with all c rows in the batch."""
    out = []
    for e in events:
        out.append(e)
        if e[0] == "step" and e[1] >= c:
            break
    return out


def send_offsets(c: int, spread_ms: float) -> list[float]:
    """Send times in seconds from the burst's start: the first at 0, the
    rest evenly over the next spread_ms, the last at spread_ms."""
    return [0.0] + [spread_ms / 1e3 * i / max(1, c - 1) for i in range(1, c)]


def steps_before_full(events: list[tuple], c: int) -> int | None:
    """Decode steps taken before the first step with all c rows in the
    batch; None if no step held all c (the burst never filled it)."""
    n = 0
    for k, size in events:
        if k == "step":
            if size >= c:
                return n
            n += 1
    return None


def burst(
    svc, prompts: list[str], c: int, spread_ms: float, tokens: int, prefill_first: bool
) -> dict:
    eng = svc.engine
    eng.prefill_first = prefill_first
    res: list = [None] * c
    t0 = time.perf_counter() + 0.05
    offs = send_offsets(c, spread_ms)

    def go(i: int):
        while time.perf_counter() < t0 + offs[i]:
            time.sleep(0.0002)
        res[i] = svc.generate(
            prompts[i % len(prompts)], max_tokens=tokens, ignore_eos=True
        )

    with EventLog(eng.state) as log:
        th = [threading.Thread(target=go, args=(i,)) for i in range(c)]
        for t in th:
            t.start()
        for t in th:
            t.join()
    ttft = [r["ttft_ms"] for r in res]
    ev = until_full(log.events, c)
    return {
        "c": c,
        "prefill_first": prefill_first,
        "ttft_ms": ttft,
        "ttft_p50_ms": statistics.median(ttft),
        "ttft_mean_ms": statistics.fmean(ttft),
        "events": [list(e) for e in ev],
        "prefills": [n for k, n in ev if k == "add"],
        "steps_before_full": steps_before_full(ev, c),
        "send_offsets_ms": [o * 1e3 for o in offs],
        "statuses": sorted({r["status"] for r in res}),
    }


def run_bursts(
    svc, wl: dict, cs: list[int], reps: int, spread_ms: float, tokens: int
) -> list[dict]:
    out = []
    for name, prompts in wl.items():
        # one request first, as bench.compare's warmup does: the shared
        # prefix is then in the cache, and every engine path is warm
        svc.generate(prompts[0], max_tokens=4, ignore_eos=True)
        for c in cs:
            # one untimed burst at this c first: every prompt of the burst
            # is then cached (shared prefix) and every shape warm, so the
            # first timed burst does not start colder than the rest
            burst(svc, prompts, c, spread_ms, tokens, False)
            for rep in range(reps):
                # the arms alternate in order by rep, so order is not
                # confounded with the rule
                for flag in (False, True) if rep % 2 == 0 else (True, False):
                    r = burst(svc, prompts, c, spread_ms, tokens, flag)
                    out.append({"workload": name, "rep": rep, **r})
                    print(
                        f"  burst {name} c{c} rep{rep} prefill_first={int(flag)}: "
                        f"p50 {r['ttft_p50_ms']:.1f} ms prefills {r['prefills']}",
                        flush=True,
                    )
    svc.engine.prefill_first = False
    return out


def summarize_bursts(rows: list[dict]) -> list[dict]:
    keys = sorted({(r["workload"], r["c"], r["prefill_first"]) for r in rows})
    out = []
    for wl, c, flag in keys:
        rs = [
            r
            for r in rows
            if (r["workload"], r["c"], r["prefill_first"]) == (wl, c, flag)
        ]
        p50 = [r["ttft_p50_ms"] for r in rs]
        out.append(
            {
                "workload": wl,
                "c": c,
                "prefill_first": flag,
                "bursts": len(rs),
                "ttft_p50_ms_mean": statistics.fmean(p50),
                "ttft_p50_ms_min": min(p50),
                "ttft_p50_ms_max": max(p50),
                "ttft_mean_ms_mean": statistics.fmean(r["ttft_mean_ms"] for r in rs),
                "prefills": sorted({tuple(r["prefills"]) for r in rs}),
                "steps_before_full": sorted(
                    {r["steps_before_full"] for r in rs},
                    key=lambda x: (x is None, x or 0),
                ),
            }
        )
    return out


def _requests(prompts: list[str], B: int, base: int) -> list[Request]:
    sp = SamplingParams(max_tokens=128, temperature=0.0, ignore_eos=True)
    return [Request(base + i, prompts[i % len(prompts)], sp) for i in range(B)]


def _admit(state, reqs, sync) -> float:
    sync()
    t = time.perf_counter()
    state.add(reqs)
    sync()
    dt = time.perf_counter() - t
    state.evict(list(range(state.size)))
    return dt


def instrument(state, sync, bucket: dict) -> list:
    """Shadow each admission phase with a synced timer; returns undo info."""
    import server.paged_exec as pe

    undo = []

    def shadow(obj, name, key):
        fn = getattr(obj, name, None)
        if fn is None:
            return
        setattr(obj, name, Timed(fn, sync, bucket, key))
        undo.append((obj, name))

    shadow(state.store, "gather_batch", "gather")
    if hasattr(state.store, "gather_packed"):
        # the packed hit path (NANOSERVE_PACKED_PREFILL) gathers here
        shadow(state.store, "gather_packed", "gather")
    shadow(state.store, "write_batch", "kv_write")
    shadow(state, "_rebuild_fused", "rebuild")
    # the forward: whichever prefill the batch takes
    shadow(state.m.model, "forward", "forward_eager")
    if getattr(state, "_graph_prefill", None) is not None:
        shadow(state._graph_prefill, "run", "forward_graph")
    if getattr(state, "_graphed", None) is not None and hasattr(
        state._graphed, "prefill"
    ):
        shadow(state._graphed, "prefill", "forward_direct")
    orig_sample = pe._sample_batch
    pe._sample_batch = Timed(orig_sample, sync, bucket, "sample")
    undo.append((pe, "_sample_batch", orig_sample))
    return undo


def restore(undo: list) -> None:
    for u in reversed(undo):
        if len(u) == 3:
            setattr(u[0], u[1], u[2])
        else:
            delattr(u[0], u[1])


PHASE_KEYS = (
    "gather",
    "forward_eager",
    "forward_graph",
    "forward_direct",
    "sample",
    "kv_write",
    "rebuild",
)


def kernel_kind(name: str) -> str:
    """attention, gemm or rest. Attention is tested first: PyTorch's
    memory-efficient attention kernel (fmha_cutlassF_...) also carries the
    GEMM marker 'cutlass', and the first L4 run filed it under GEMM
    (docs/l4_admit.md#result)."""
    from bench.stepprof import is_gemm_kernel

    n = name.lower()
    if not n.startswith("aten::") and any(m in n for m in ATTN_MARKERS):
        return "attention"
    return "gemm" if is_gemm_kernel(name) else "rest"


def kernel_split(prof, n: int) -> dict:
    from bench.stepprof import _dev_time, _is_kernel

    ka = prof.key_averages()
    kern = [e for e in ka if _is_kernel(e) and _dev_time(e) > 0]
    if not kern:
        return {}
    attn = [e for e in kern if kernel_kind(e.key) == "attention"]
    gemm = [e for e in kern if kernel_kind(e.key) == "gemm"]
    ms = lambda es: sum(_dev_time(e) for e in es) / 1e3 / n  # noqa: E731
    busy = ms(kern)
    return {
        "gpu_busy_ms": busy,
        "gemm_ms": ms(gemm),
        "attention_ms": ms(attn),
        "rest_ms": busy - ms(gemm) - ms(attn),
        "kernels_per_admit": sum(e.count for e in kern) / n,
        "top_kernels": [
            {
                "kernel": e.key[:120],
                "gpu_ms": round(_dev_time(e) / 1e3 / n, 3),
                "calls": round(e.count / n, 1),
            }
            for e in sorted(kern, key=lambda e: -_dev_time(e))[:12]
        ],
    }


@torch.no_grad()
def split(model, state, prompts: list[str], path: str, B: int, reps: int) -> dict:
    sync = model.sync
    base = 10**6
    # warm: compile/capture anything this shape needs before timing it
    _admit(state, _requests(prompts, B, base), sync)
    walls = [
        _admit(state, _requests(prompts, B, base + 1000 * (k + 1)), sync)
        for k in range(reps)
    ]
    reqs = _requests(prompts, B, base + 900_000)
    cached = []
    bucket: dict = {}
    undo = instrument(state, sync, bucket)
    try:
        sync()
        t = time.perf_counter()
        state.add(reqs)
        sync()
        instrumented = time.perf_counter() - t
        cached = [r.cached_tokens or 0 for r in reqs]
        prompt_len = [r.prompt_len for r in reqs]
        state.evict(list(range(state.size)))
    finally:
        restore(undo)
    phases = {k: bucket[k] * 1e3 for k in PHASE_KEYS if k in bucket}
    calls = {k: bucket[k + "_calls"] for k in PHASE_KEYS if k + "_calls" in bucket}
    gpu = {}
    if str(model.device).startswith("cuda"):
        acts = [
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
        with torch.profiler.profile(activities=acts) as prof:
            state.add(_requests(prompts, B, base + 950_000))
            sync()
        state.evict(list(range(state.size)))
        gpu = kernel_split(prof, 1)
    return {
        "path": path,
        "B": B,
        "prompt_tokens": prompt_len,
        "cached_tokens": cached,
        "admit_ms_median": statistics.median(walls) * 1e3,
        "admit_ms_min": min(walls) * 1e3,
        "admit_ms_max": max(walls) * 1e3,
        "reps": reps,
        "instrumented_ms": instrumented * 1e3,
        "phases_ms": phases,
        "phase_calls": calls,
        "other_ms": instrumented * 1e3 - sum(phases.values()),
        **gpu,
    }


@torch.no_grad()
def step_b1(model, state, prompt: str, reps: int) -> dict:
    sync = model.sync
    state.add(_requests([prompt], 1, 2 * 10**6))
    state.step()
    walls = []
    for _ in range(reps):
        sync()
        t = time.perf_counter()
        state.step()
        sync()
        walls.append((time.perf_counter() - t) * 1e3)
    state.evict(list(range(state.size)))
    return {
        "B": 1,
        "step_ms_median": statistics.median(walls),
        "step_ms_min": min(walls),
        "step_ms_max": max(walls),
    }


def environment(args, model) -> dict:
    from bench.provenance import git_state
    from server.kernels import fused_rope_attention as fra

    env = {
        "date": datetime.datetime.now().astimezone().isoformat(timespec="minutes"),
        "model": args.model,
        "engine": args.engine,
        "device": str(model.device),
        "dtype": str(model.dtype),
        "torch": torch.__version__,
        # the variable, or the engine's own default when it is unset
        "fused_attn": fra.engine_flag(model),
        # the variable as set ("" unset: the engine's default,
        # docs/gprefill_default.md); split/state say whether it was built
        "graph_prefill": os.environ.get("NANOSERVE_GRAPH_PREFILL", ""),
        **git_state(),
    }
    if torch.cuda.is_available():
        env["gpu"] = torch.cuda.get_device_name(0)
    return env


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--device", default="cuda")
    p.add_argument("--engine", default=COMPILED)
    p.add_argument("--max-batch", type=int, default=32)
    p.add_argument("--concurrency", type=int, nargs="+", default=[8, 32])
    p.add_argument("--burst-reps", type=int, default=5)
    p.add_argument("--burst-tokens", type=int, default=16)
    p.add_argument("--spread-ms", type=float, default=15.0)
    p.add_argument("--batches", type=int, nargs="+", default=[1, 7, 31])
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--out", default=os.path.join(ROOT, "results", "admitprof.json"))
    return p.parse_args(argv)


def main(argv=None) -> int:
    from bench.compare import GpuWatch
    from server.model import ModelRunner

    args = parse_args(argv)
    t_start = time.perf_counter()
    model = ModelRunner(args.model, device=args.device)
    model.warmup()
    svc = make_service(
        model, args.engine, args.max_batch, num_blocks_for(args.max_batch)
    )
    t_ready = time.perf_counter()
    wl = workloads()
    out = {"environment": environment(args, model), "args": vars(args)}
    with GpuWatch() as gw:
        rows = run_bursts(
            svc,
            wl,
            args.concurrency,
            args.burst_reps,
            args.spread_ms,
            args.burst_tokens,
        )
    out["burst"] = rows
    out["burst_summary"] = summarize_bursts(rows)
    out["gpu_burst"] = gw.summary()
    st = svc.engine.state
    res = []
    with GpuWatch() as gw:
        for path, name in (("miss", "short"), ("hit", "shared-prefix")):
            for B in args.batches:
                r = split(model, st, wl[name], path, B, args.reps)
                res.append(r)
                print(
                    f"  split {path} B={B}: {r['admit_ms_median']:.1f} ms "
                    f"phases { ({k: round(v, 1) for k, v in r['phases_ms'].items()}) }",
                    flush=True,
                )
        out["step_b1"] = step_b1(model, st, wl["short"][0], args.reps)
    out["split"] = res
    out["gpu_split"] = gw.summary()
    out["seconds"] = {"load": t_ready - t_start, "total": time.perf_counter() - t_start}
    svc.engine.stop()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=1)
    os.replace(tmp, args.out)
    for s in out["burst_summary"]:
        print(json.dumps(s))
    print(json.dumps(out["step_b1"]))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
