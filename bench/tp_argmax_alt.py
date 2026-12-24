"""The local argmax's per-step saving, both arms in one process
(docs/tp_argmax_alt_t4.md).

Two ranks, as `serve.py --tp 2` runs them, with NANOSERVE_TP_LOCAL_ARGMAX=1
so the batch state holds both CUDA-graph recordings: the full-gather one
(arm A, the engine's default) and the ids one (arm B, the local argmax).
Rank 0 drives the served engine's state directly and picks the arm for
every decode step with `state.step(ids=...)`; rank 1 replays it
(`worker_loop`), and records the arm rank 0 sent with each step. One pass
is `--batch` rows, each prompt then `--max-tokens` tokens, greedy, every
decode step in one arm.

    warm-up   passes alternating A, B until at least --warm-min-s have
              passed and every GPU's temperature has stayed within a range
              of --steady-range-c over the last --steady-window-s (read
              from the session's nvidia-smi sampler, --smi-csv), or until
              --warm-max-s; each check is kept
    measured  2 * --blocks + 1 passes, A B A B ... A, so every B pass has
              an A pass on each side

Every pass, warm-up included (so the GPUs see the same load pattern before
and during the measured passes), runs torch.profiler on both ranks over
decode steps [--window-start, --window-start + --window-steps): per step,
the GPU's busy time (the union of its kernels), the kernel time by kind
(bench.tp_stepprof.KINDS) and the step's wall time. The wall time of the
clean steps, away from the window by --clean-gap and from the pass's ends,
is kept per step. Rank 0 also keeps each pass's wall-clock and nvidia-smi
stamps, its step counters (graphed, ids, alternate replays) and whether its
tokens equal the first pass's.

With --partial-dir, each rank appends every finished pass to
alt.rank<r>.partial.jsonl between passes (rank 0 with the pass's plan entry,
and each warm-up check), so a run cut short by a cap or a crash keeps what it
measured (read_partial rebuilds it). The full result, alt.json, is written
once both ranks return.

    python -m bench.tp_argmax_alt --model Qwen/Qwen2.5-7B-Instruct \\
        --smi-csv out/gpu.csv --out r.json
    NANOSERVE_TP_LOCAL_ARGMAX=1 python -m bench.tp_argmax_alt --tiny \\
        --device cpu --batch 4 --max-tokens 12 --window-start 3 \\
        --window-steps 4 --clean-skip 1 --clean-gap 1 --blocks 2 \\
        --warm-min-s 0 --warm-max-s 0 --out r.json          # gloo, no GPU
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import resource
import socket
import statistics
import time

import torch
import torch.multiprocessing as mp

from bench.tp_stepprof import STEP_MARK, _prompts, kind, split_events, union_us

# the arm's ids flag for state.step: A gathers the full logits, B the
# (value, index) pairs
ARMS = {"A": False, "B": True}


def order(blocks: int) -> list[str]:
    """The measured passes: A B A B ... A, blocks B passes."""
    return ["A", "B"] * blocks + ["A"]


def tokens_sha(toks: list[list[int]]) -> str:
    """A pass's tokens, row by row, as a short hash."""
    return hashlib.sha256(json.dumps(toks).encode()).hexdigest()[:16]


def smi_now() -> str:
    """Now, in nvidia-smi's timestamp format (local time, as it stamps)."""
    return datetime.datetime.now().strftime("%Y/%m/%d %H:%M:%S.%f")[:-3]


def smi_stamp(s: str) -> datetime.datetime:
    return datetime.datetime.strptime(s, "%Y/%m/%d %H:%M:%S.%f")


def read_smi(path: str | None) -> list[tuple[str, int, float, float]]:
    """(stamp, gpu, temperature, power) from the sampler's CSV (timestamp,
    index, clocks.sm, clocks.mem, power.draw, temperature.gpu, ...; no header
    or units); unparsable rows, such as a half-written last line, are
    skipped."""
    if not path:
        return []
    try:
        with open(path) as f:
            text = f.read()
    except OSError:
        return []
    rows = []
    for line in text.splitlines():
        rec = [x.strip() for x in line.split(",")]
        if len(rec) < 6:
            continue
        try:
            smi_stamp(rec[0])
            rows.append((rec[0], int(rec[1]), float(rec[5]), float(rec[4])))
        except ValueError:
            continue
    return rows


def steady(
    rows: list[tuple[str, int, float, float]],
    now: str,
    window_s: float,
    range_c: float,
    min_samples: int,
    min_power_w: float = 0.0,
    gpus: int = 2,
) -> dict:
    """The steadiness rule: over the samples stamped within window_s before
    now, every one of the gpus has at least min_samples, a temperature range
    (max - min) of at most range_c and a mean power of at least min_power_w
    (busy, not cooling through an idle stretch at a steady temperature).
    Returns the rule's inputs per GPU and ok."""
    t1 = smi_stamp(now)
    t0 = t1 - datetime.timedelta(seconds=window_s)
    per = {}
    for g in range(gpus):
        w = [(c, pw) for s, i, c, pw in rows if i == g and t0 <= smi_stamp(s) <= t1]
        ts = [c for c, _ in w]
        per[str(g)] = {
            "n": len(ts),
            "min": min(ts) if ts else None,
            "max": max(ts) if ts else None,
            "power_mean": statistics.fmean(pw for _, pw in w) if w else None,
        }
    ok = all(
        v["n"] >= min_samples
        and v["max"] - v["min"] <= range_c
        and v["power_mean"] >= min_power_w
        for v in per.values()
    )
    return {"now": now, "gpus": per, "ok": ok}


def rss_mb() -> float:
    """This process's resident memory now (Linux), or its peak elsewhere."""
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e6
    except (OSError, ValueError, IndexError):
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / 1e6 if os.uname().sysname == "Darwin" else peak / 1e3


def partial_path(d: str, rank: int) -> str:
    return os.path.join(d, f"alt.rank{rank}.partial.jsonl")


def read_partial(d: str) -> dict:
    """What each rank wrote after each pass (and rank 0 after each warm-up
    check), rebuilt into alt.json's per-rank shape; for a run that did not
    finish. A half-written last line is skipped."""
    out: dict = {}
    for rank in (0, 1):
        r: dict = {"plan": [], "passes": [], "checks": []}
        try:
            with open(partial_path(d, rank)) as f:
                lines = f.read().splitlines()
        except OSError:
            lines = []
        for line in lines:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "check" in rec:
                r["checks"].append(rec["check"])
                continue
            r["passes"].append(rec["record"])
            if rec.get("plan") is not None:
                r["plan"].append(rec["plan"])
        out[str(rank)] = r
    return out


class PassClock:
    """Wraps PagedBatchState.add and .step in this process. A pass starts at
    each add of a full batch. Every decode step's host time and arm (the ids
    flag rank 0 chose: the argument on rank 0, ids_from_lead on a worker) is
    kept, and torch.profiler covers the window's steps of every pass."""

    def __init__(self, a, cuda: bool, sync, rank: int = 0):
        self.a, self.cuda, self.sync, self.rank = a, cuda, sync, rank
        self.passes: list[dict] = []
        # passes written to the partial file so far (--partial-dir)
        self.flushed = 0
        self.prof = None
        self.ranges: list[tuple[float, float]] = []
        self.kernels: list[tuple[str, float, float]] = []

    def install(self):
        from server.paged_exec import PagedBatchState

        clock, add0, step0 = self, PagedBatchState.add, PagedBatchState.step

        def add(state, reqs):
            if len(reqs) == clock.a.batch:
                # the finished pass goes to disk before the next one starts
                clock.flush()
                clock.passes.append({"steps": [], "t0": time.perf_counter()})
            return add0(state, reqs)

        def step(state, ids=None):
            arm = ids if ids is not None else getattr(state, "ids_from_lead", None)
            return clock.timed(lambda: step0(state, ids), bool(arm))

        PagedBatchState.add, PagedBatchState.step = add, step

    def in_window(self, s: int) -> bool:
        a = self.a
        return a.window_start <= s < a.window_start + a.window_steps

    def timed(self, fn, ids: bool):
        a = self.a
        cur = self.passes[-1]
        s = len(cur["steps"])
        # started a step early: the profiler's start-up wait falls on step
        # window_start - 1, outside the window and the clean steps
        if s == a.window_start - 1:
            self.sync()
            acts = [torch.profiler.ProfilerActivity.CPU]
            if self.cuda:
                acts.append(torch.profiler.ProfilerActivity.CUDA)
            self.prof = torch.profiler.profile(activities=acts)
            self.prof.__enter__()
        prof_step = self.prof is not None and self.in_window(s)
        t0 = time.perf_counter()
        if prof_step:
            with torch.profiler.record_function(STEP_MARK):
                out = fn()
        else:
            out = fn()
        t1 = time.perf_counter()
        cur["steps"].append((t0, t1, ids))
        if prof_step and s + 1 == a.window_start + a.window_steps:
            self.close_window(cur)
        return out

    def close_window(self, cur: dict):
        from torch.autograd import DeviceType

        self.sync()
        self.prof.__exit__(None, None, None)
        kernels, ranges = split_events(self.prof.events(), DeviceType.CUDA)
        self.prof = None
        cur["window"] = window_stats(sorted(ranges), kernels)

    def clean(self, n: int) -> list[int]:
        """The clean steps of a pass of n decode steps: from --clean-skip,
        --clean-gap away from the window, and not the last."""
        a = self.a
        w0, w1 = a.window_start, a.window_start + a.window_steps
        return [
            s
            for s in range(a.clean_skip, n - 1)
            if s < w0 - a.clean_gap or s >= w1 + a.clean_gap
        ]

    def record(self, i: int) -> dict:
        p = self.passes[i]
        st = p["steps"]
        if "rss_mb" not in p:
            p["rss_mb"] = round(rss_mb(), 1)
        return {
            "pass": i,
            "steps": len(st),
            "ids_steps": sum(bool(x[2]) for x in st),
            "arms": sorted({bool(x[2]) for x in st}),
            "clean_wall_ms": [
                round(1e3 * (st[s][1] - st[s][0]), 4) for s in self.clean(len(st))
            ],
            "window": p.get("window"),
            "rss_mb": p["rss_mb"],
        }

    def write(self, rec: dict):
        d = getattr(self.a, "partial_dir", None)
        if not d:
            return
        with open(partial_path(d, self.rank), "a") as f:
            f.write(json.dumps(rec) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def flush(self, plan: dict | None = None):
        """Writes every finished pass not yet written (with rank 0's plan
        entry for the newest when given). Called between passes, outside the
        timed steps."""
        while self.flushed < len(self.passes):
            i = self.flushed
            last = i == len(self.passes) - 1
            self.write(
                {
                    "rank": self.rank,
                    "pass": i,
                    "t": time.time(),
                    "record": self.record(i),
                    "plan": plan if last else None,
                }
            )
            self.flushed += 1

    def result(self) -> list[dict]:
        return [self.record(i) for i in range(len(self.passes))]


def window_stats(ranges: list[tuple[float, float]], kernels) -> dict:
    """Per profiled step: wall, busy and the kernel time by kind (ms); the
    window's top kernels and every kernel's launch count. Each kernel goes to
    the step whose host range holds its start (bench.tp_stepprof.per_step);
    a kernel in no step's range, such as one from step window_start - 1 when
    the profiler started, counts nowhere."""
    busy, wall, by_kind, counts = [], [], [], []
    inside = []
    for a, b in ranges:
        mine = [k for k in kernels if a <= k[1] < b]
        counts.append(len(mine))
        inside += mine
        by: dict[str, float] = {}
        for name, s, e in mine:
            by[kind(name)] = by.get(kind(name), 0.0) + (e - s) / 1e3
        busy.append(union_us([(s, e) for _, s, e in mine]) / 1e3)
        wall.append((b - a) / 1e3)
        by_kind.append(by)
    kinds = sorted({k for d in by_kind for k in d})
    acc: dict[str, list] = {}
    for name, s, e in inside:
        v = acc.setdefault(name, [0.0, 0])
        v[0] += (e - s) / 1e3
        v[1] += 1
    top = sorted(acc.items(), key=lambda kv: -kv[1][0])[:12]
    return {
        "steps": len(ranges),
        "busy_ms": [round(x, 4) for x in busy],
        "wall_ms": [round(x, 4) for x in wall],
        "kind_ms": {
            k: statistics.fmean(d.get(k, 0.0) for d in by_kind) if by_kind else 0.0
            for k in kinds
        },
        "top": [
            {"name": k[:120], "ms": round(v[0], 4), "count": v[1], "kind": kind(k)}
            for k, v in top
        ],
        # every kernel's launches in the window, and each step's kernel count
        "kernel_counts": cut_counts(acc),
        "step_kernels": counts,
    }


def cut_counts(acc: dict[str, list]) -> dict[str, int]:
    """Launch counts by kernel name cut to 160 characters; names that share
    the cut add up."""
    out: dict[str, int] = {}
    for k, v in sorted(acc.items()):
        out[k[:160]] = out.get(k[:160], 0) + v[1]
    return out


def _drive(runner, a, clock: PassClock | None = None) -> dict:
    """Rank 0: the served engine's state; the warm-up, then the measured
    passes. After each pass its plan entry and stats go to the partial file,
    and after each warm-up check the check."""
    from server.engine import CompiledGraphPagedEngine
    from server.request import Request, SamplingParams

    eng = CompiledGraphPagedEngine(
        runner, max_batch=a.batch, num_blocks=a.num_blocks, prefix_cache=False
    )
    st = eng.state
    if not getattr(st, "local_argmax", False):
        raise RuntimeError(
            "both arms need the state's ids recording: NANOSERVE_TP_LOCAL_ARGMAX=1"
        )
    prompts = _prompts(runner.tokenizer, a.batch)
    plan: list[dict] = []
    ref: list[list[int]] | None = None

    def one_pass(phase: str, arm: str):
        nonlocal ref
        p = len(plan)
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
        c0 = (st.graph_steps, st.ids_steps, st.alt_steps)
        t0, s0 = time.time(), smi_now()
        st.add(reqs)
        while st.size:
            done = sorted(st.step(ids=ARMS[arm]))
            if done:
                st.evict(done)
        t1, s1 = time.time(), smi_now()
        toks = [list(r.output_tokens) for r in reqs]
        if ref is None:
            ref = toks
        plan.append(
            {
                "pass": p,
                "phase": phase,
                "arm": arm,
                "t0": t0,
                "t1": t1,
                "smi_start": s0,
                "smi_end": s1,
                "graph_steps": st.graph_steps - c0[0],
                "ids_steps": st.ids_steps - c0[1],
                "alt_steps": st.alt_steps - c0[2],
                "tokens_equal_first": toks == ref,
                # the scorer compares these itself, across every pass
                "tokens_sha": tokens_sha(toks),
            }
        )
        if clock is not None:
            clock.flush(plan[-1])
        if a.fail_after_passes and len(plan) >= a.fail_after_passes:
            raise RuntimeError(f"--fail-after-passes {a.fail_after_passes}")

    t_warm = time.time()
    checks: list[dict] = []
    ok = False
    while True:
        one_pass("warm", "AB"[len(plan) % 2])
        el = time.time() - t_warm
        if el >= a.warm_min_s:
            chk = steady(
                read_smi(a.smi_csv),
                smi_now(),
                a.steady_window_s,
                a.steady_range_c,
                a.steady_min_samples,
                a.steady_min_power_w,
            )
            chk["elapsed_s"] = round(el, 1)
            checks.append(chk)
            if clock is not None:
                clock.write({"rank": 0, "check": chk})
            if chk["ok"]:
                ok = True
                break
        if el >= a.warm_max_s:
            break
    warm = {
        "seconds": round(time.time() - t_warm, 1),
        "passes": len(plan),
        "steady": ok,
        "checks": checks,
        "rule": {
            "warm_min_s": a.warm_min_s,
            "warm_max_s": a.warm_max_s,
            "window_s": a.steady_window_s,
            "range_c": a.steady_range_c,
            "min_samples": a.steady_min_samples,
            "min_power_w": a.steady_min_power_w,
        },
    }
    for arm in order(a.blocks):
        one_pass("measure", arm)
    return {
        "local_argmax": True,
        "plan": plan,
        "warm": warm,
        "tokens": ref,
        "prompt_tokens": [len(x) for x in prompts],
        "decode_gemm": repr(getattr(eng, "decode_gemm", None)),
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
    clock = PassClock(a, cuda, sync, rank)
    clock.install()
    res: dict = {"rank": rank, "device": dev}
    try:
        if rank == 0:
            try:
                res.update(_drive(r, a, clock))
            finally:
                tp.send(("stop",))
        else:
            try:
                worker_loop(r)
            finally:
                # the worker's last pass, whatever ended the loop
                clock.flush()
            res["mismatches"] = tp.mismatches
        head = r.model.lm_head
        res["lm_head"] = [type(head).__name__, list(head.weight.shape)]
        res["passes"] = clock.result()
    except Exception:  # noqa: BLE001
        import traceback

        res["error"] = traceback.format_exc()
    q.put(res)
    close_process(tp)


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
    p.add_argument("--clean-skip", type=int, default=5)
    p.add_argument("--clean-gap", type=int, default=5)
    p.add_argument("--blocks", type=int, default=12, help="B passes measured")
    p.add_argument("--warm-min-s", type=float, default=240.0)
    p.add_argument("--warm-max-s", type=float, default=900.0)
    p.add_argument("--steady-window-s", type=float, default=60.0)
    p.add_argument("--steady-range-c", type=float, default=4.0)
    p.add_argument("--steady-min-samples", type=int, default=45)
    p.add_argument("--steady-min-power-w", type=float, default=40.0)
    p.add_argument("--smi-csv", default=None, help="the nvidia-smi sampler's CSV")
    p.add_argument(
        "--partial-dir",
        default=None,
        help="each rank appends every finished pass here (alt.rank<r>.partial.jsonl)",
    )
    p.add_argument("--fail-after-passes", type=int, default=0, help="tests only")
    p.add_argument("--out", required=True)
    p.add_argument("--timeout", type=float, default=2400.0)
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    if not 0 < a.window_start < a.window_start + a.window_steps < a.max_tokens - 1:
        raise SystemExit("the window must sit inside the decode steps")
    if a.blocks < 1:
        raise SystemExit("--blocks must be at least 1")
    if a.partial_dir:
        # this run's passes only: an earlier run's file is not appended to
        os.makedirs(a.partial_dir, exist_ok=True)
        for rank in (0, 1):
            if os.path.exists(partial_path(a.partial_dir, rank)):
                os.remove(partial_path(a.partial_dir, rank))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_rank, args=(r, a, port, q)) for r in range(2)]
    for pr in procs:
        pr.start()
    ranks: dict[int, dict] = {}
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
        "ranks": {str(k): v for k, v in sorted(ranks.items())},
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f)
    r0 = ranks[0]
    print(
        json.dumps(
            {
                "warm": {k: v for k, v in r0["warm"].items() if k != "checks"},
                "passes": len(r0["plan"]),
                "mismatches": ranks[1].get("mismatches"),
            }
        )
    )
    ok = all(c == 0 for c in out["exitcodes"]) and ranks[1].get("mismatches") == 0
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
