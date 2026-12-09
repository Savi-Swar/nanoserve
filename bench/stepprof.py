"""Where does a decode step go? Per-batch-size breakdown of one engine step.

For each (engine, B): the wall time of state.step() with a device sync
around it (what the server actually pays per token row), a phase split
(gather the paged KV, the model forward, scatter the new KV back, everything
else: sampling, bookkeeping, Python), and the CPU-side view from
torch.profiler (total CPU time per step and the number of operator launches
per step). On MPS, where there are no CUDA graphs, CPU time close to the
wall time means the step is launch-bound and the lever is fewer, larger ops;
CPU time well under the wall means the GPU is the bottleneck and the lever
is the kernels themselves.

The phase split is measured in a separate pass with a sync after every
phase, so it perturbs the step; its total is reported next to the clean
step time and the two should be read together.

    uv run python -m bench.stepprof --device mps --batches 1 8 32
    python -m bench.stepprof --device cuda --engines paged_fused paged_fused_graph \
        --batches 8 32      # CUDA: adds GPU busy time and the top kernels per step
    uv run python -m bench.stepprof --model Qwen/Qwen2.5-0.5B --device cpu --batches 1 2 --steps 3
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import statistics
import time

import torch

from server.request import Request, SamplingParams

PHASES = ("gather", "forward", "scatter")
# the profile prompt: one sentence repeated, cut to --ctx tokens (long enough
# for a 512-token context; the first tokens are the ones every earlier
# profile used, when it was repeated 20 times)
FOX = (
    "The quick brown fox jumps over the lazy dog and keeps on running through "
    "the field. " * 30
)
# spec_cont defaults, as served (server/spec_batched.py BatchedSpecEngine)
SPEC_NGRAM, SPEC_DRAFT = 3, 8


class Timed:
    """Wrap a callable; accumulate its wall time (device-synced) in bucket[key]."""

    def __init__(self, fn, sync, bucket: dict, key: str):
        self.fn, self.sync, self.bucket, self.key = fn, sync, bucket, key
        self.calls = 0

    def __call__(self, *a, **k):
        self.sync()
        t = time.perf_counter()
        out = self.fn(*a, **k)
        self.sync()
        self.bucket[self.key] = self.bucket.get(self.key, 0.0) + time.perf_counter() - t
        self.calls += 1
        return out


class RunnerProxy:
    """Stands in for a ModelRunner inside a batch state so the model call can
    be timed; every other attribute is the real runner's."""

    def __init__(self, runner, model):
        self._runner = runner
        self.model = model

    def __getattr__(self, name):
        return getattr(self._runner, name)


def instrument(state, runner, bucket: dict):
    """Time the forward and, for paged states, the gather and scatter."""
    state.m = RunnerProxy(runner, Timed(runner.model, runner.sync, bucket, "forward"))
    store = getattr(state, "store", None)
    if store is not None:
        store.gather_batch = Timed(store.gather_batch, runner.sync, bucket, "gather")
        store.write_tokens = Timed(store.write_tokens, runner.sync, bucket, "scatter")
        if hasattr(store, "write_range"):
            store.write_range = Timed(store.write_range, runner.sync, bucket, "scatter")
    # the speculative state's own phases (server/spec_batched.py); commit
    # contains the scatter, which is reported inside it, not added twice
    for attr, key in SPEC_PHASES:
        fn = getattr(state, attr, None)
        if fn is not None:
            setattr(state, attr, Timed(fn, runner.sync, bucket, key))


SPEC_PHASES = (
    ("_lookup", "lookup"),
    # spec_cont (server/spec_batched.py)
    ("_build_inputs", "build"),
    ("_commit", "commit"),
    # spec_graph (server/spec_graph.py): verify = upload + graph replay +
    # argmax sync; accept = host bookkeeping (its KV is already written)
    ("_virtual_rows", "build"),
    ("_verify", "verify"),
    ("_accept", "accept"),
)
SPEC_KINDS = ("spec_cont", "spec_graph")


def top_level_ms(bucket: dict) -> float:
    """Sum of the timed phases, counting a nested phase once: the
    speculative commit already contains its scatter."""
    total = sum(bucket.values())
    if "commit" in bucket:
        total -= bucket.get("scatter", 0.0)
    if "verify" in bucket:  # spec_graph's eager fallback calls the model inside it
        total -= bucket.get("forward", 0.0)
    return total


def make_state(runner, kind: str, B: int, prompt_ids, max_tokens: int):
    """prompt_ids is one prompt for every row, or a list of prompts that
    rows take in turn (the grounded-edit passages)."""
    from server.batched import BatchState
    from server.paged_exec import PagedBatchState

    per_row = prompt_ids if prompt_ids and isinstance(prompt_ids[0], list) else None
    rows = [
        list(per_row[i % len(per_row)]) if per_row else list(prompt_ids)
        for i in range(B)
    ]
    reqs = [
        Request(
            i,
            "",
            SamplingParams(max_tokens=max_tokens, temperature=0.0, ignore_eos=True),
            prompt_ids=rows[i],
        )
        for i in range(B)
    ]
    per_seq = (max(len(r) for r in rows) + max_tokens + 15) // 16 + 1
    if kind == "spec_graph":
        # the caller switched the model to the kernel (fused_attention)
        from server.spec_graph import SpecGraphState

        state = SpecGraphState(
            runner,
            num_blocks=per_seq * B + 32,
            block_size=16,
            ngram=SPEC_NGRAM,
            draft=SPEC_DRAFT,
            max_batch=B,
        )
    elif kind == "spec_cont":
        from server.spec_batched import SpecPagedState

        state = SpecPagedState(
            runner,
            num_blocks=per_seq * B + 32,
            block_size=16,
            ngram=SPEC_NGRAM,
            draft=SPEC_DRAFT,
        )
    elif kind == "paged":
        state = PagedBatchState(runner, num_blocks=per_seq * B + 32, block_size=16)
    elif kind in ("paged_fused", "paged_fused_graph", "paged_fused_graph_compiled"):
        # the caller switched the model to the kernel (fused_attention)
        from server.engine import graph_buckets_for

        graphs = kind.startswith("paged_fused_graph")
        state = PagedBatchState(
            runner,
            num_blocks=per_seq * B + 32,
            block_size=16,
            fused=True,
            graphs=graphs,
            graph_buckets=graph_buckets_for(B) if graphs else (1,),
            graph_compile=kind == "paged_fused_graph_compiled",
        )
    elif kind == "continuous":
        state = BatchState(runner)
    else:
        raise ValueError(f"unknown engine {kind}")
    state.add(reqs)
    return state


class fused_attention:
    """Switch the model's attention to the paged kernel for the fused kinds
    and restore it afterwards, so engines can be profiled in any order."""

    def __init__(self, runner, kind: str):
        self.runner = runner
        self.on = kind.startswith("paged_fused") or kind == "spec_graph"
        self.prev = None

    def __enter__(self):
        if self.on:
            from server.kernels.paged_attention_triton import (
                use_triton_attention,
                warm_decode_kernels,
            )

            self.prev = use_triton_attention(self.runner.model)
            warm_decode_kernels(self.runner.model, block_size=16)
        return self

    def __exit__(self, *exc):
        if self.on:
            from server.kernels.paged_attention_triton import restore_attention

            restore_attention(self.runner.model, self.prev)


@torch.no_grad()
def profile_batch(
    runner, kind: str, B: int, prompt_ids: list[int], steps: int, warm: int, rows: int
) -> dict:
    prof_steps = min(steps, 5)
    # rows must stay active throughout; a speculative step commits up to
    # 1 + draft tokens
    per_step = 1 + SPEC_DRAFT if kind in SPEC_KINDS else 1
    max_tokens = (warm + 2 * steps + prof_steps + 8) * per_step
    state = make_state(runner, kind, B, prompt_ids, max_tokens)
    for _ in range(warm):
        state.step()
    runner.sync()

    walls, committed = [], []
    for k in range(steps):
        before = _committed(state, B, k)
        runner.sync()
        t = time.perf_counter()
        state.step()
        runner.sync()
        walls.append(time.perf_counter() - t)
        committed.append(_committed(state, B, k + 1) - before)

    bucket: dict[str, float] = {}
    instrument(state, runner, bucket)
    runner.sync()
    t0 = time.perf_counter()
    for _ in range(steps):
        state.step()
    runner.sync()
    instrumented = time.perf_counter() - t0
    phases = {k: bucket.get(k, 0.0) / steps * 1e3 for k in PHASES}
    for _, key in SPEC_PHASES:
        if key in bucket:
            phases[key] = bucket[key] / steps * 1e3
    other = (instrumented - top_level_ms(bucket)) / steps * 1e3

    cuda = str(runner.device).startswith("cuda")
    acts = [torch.profiler.ProfilerActivity.CPU]
    if cuda:
        acts.append(torch.profiler.ProfilerActivity.CUDA)
    with torch.profiler.profile(activities=acts) as prof:
        for _ in range(prof_steps):
            state.step()
        runner.sync()
    ka = prof.key_averages()
    cpu_ms = sum(e.self_cpu_time_total for e in ka) / 1e3 / prof_steps
    launches = sum(e.count for e in ka if e.key.startswith("aten::")) / prof_steps
    top = sorted(ka, key=lambda e: -e.cpu_time_total)[:rows]
    top_ops = [
        {
            "op": e.key,
            "cpu_ms_per_step": round(e.cpu_time_total / 1e3 / prof_steps, 3),
            "self_cpu_ms_per_step": round(e.self_cpu_time_total / 1e3 / prof_steps, 3),
            "calls_per_step": round(e.count / prof_steps, 1),
        }
        for e in top
    ]
    gpu = {}
    if cuda:
        # device time of every kernel, per step; busy < step wall means the
        # GPU idles between kernels (CPU issue, sync, Python), busy close to
        # the wall means the kernels themselves are the lever
        kern = [e for e in ka if _is_kernel(e) and _dev_time(e) > 0]
        busy = sum(_dev_time(e) for e in kern) / 1e3 / prof_steps
        gemm = [e for e in kern if is_gemm_kernel(e.key)]
        gpu = {
            "gpu_busy_ms_per_step": busy,
            "gemm_ms_per_step": sum(_dev_time(e) for e in gemm) / 1e3 / prof_steps,
            "gemm_calls_per_step": sum(e.count for e in gemm) / prof_steps,
            "top_kernels": [
                {
                    "kernel": e.key[:120],
                    "gpu_ms_per_step": round(_dev_time(e) / 1e3 / prof_steps, 3),
                    "calls_per_step": round(e.count / prof_steps, 1),
                }
                for e in sorted(kern, key=lambda e: -_dev_time(e))[:rows]
            ],
        }
    mean = statistics.fmean(walls)
    per_row = prompt_ids and isinstance(prompt_ids[0], list)
    tokens_per_step = statistics.fmean(committed)
    return {
        "engine": kind,
        "B": B,
        "ctx_tokens": (
            [len(prompt_ids[i % len(prompt_ids)]) for i in range(B)]
            if per_row
            else len(prompt_ids)
        ),
        "steps": steps,
        "step_ms_mean": mean * 1e3,
        "step_ms_min": min(walls) * 1e3,
        "step_ms_max": max(walls) * 1e3,
        # tokens committed per step over the batch: B for a plain step,
        # B..B*(1+draft) for a speculative one
        "tokens_per_step": tokens_per_step,
        "tok_s": sum(committed) / sum(walls),
        "instrumented_step_ms": instrumented / steps * 1e3,
        "phases_ms": phases,
        "other_ms": other,
        "cpu_ms_per_step": cpu_ms,
        "aten_calls_per_step": launches,
        "top_ops": top_ops,
        **gpu,
    }


def _committed(state, B: int, steps_done: int) -> int:
    """Output tokens committed so far: speculative states count their own;
    every other state commits exactly one per row per step."""
    n = getattr(state, "committed_tokens", None)
    return n if n is not None else B * steps_done


GEMM_MARKERS = ("gemm", "cutlass", "_skinny_kernel", "_splitk_reduce", "gemv")


def is_gemm_kernel(name: str) -> bool:
    """A device kernel that does a projection: cuBLAS/cutlass GEMMs and
    the Triton skinny GEMM (both its stages)."""
    n = name.lower()
    return not n.startswith("aten::") and any(m in n for m in GEMM_MARKERS)


def _is_kernel(e) -> bool:
    """A device-side event (kernel, memcpy, memset). CPU ops such as aten::mm
    also carry self device time (their kernels'), so counting them would add
    every eager kernel twice; graph replays have no such ops."""
    from torch.autograd import DeviceType

    return getattr(e, "device_type", None) == DeviceType.CUDA


def _dev_time(e) -> float:
    """Self device time of a profiler event in us (the attribute was renamed
    from cuda to device across torch versions)."""
    for name in ("self_device_time_total", "self_cuda_time_total"):
        v = getattr(e, name, None)
        if v:
            return float(v)
    return 0.0


def _vtag(r: dict) -> str:
    v = r.get("variant", "off")
    return "" if v == "off" else f" ({v})"


def render_table(results: list[dict]) -> str:
    head = (
        "| engine | B | step ms mean (min–max) | tok/s | gather ms | forward ms | "
        "scatter ms | other ms | CPU ms/step | aten calls/step (nested) |\n"
        "|---|---|---|---|---|---|---|---|---|---|"
    )
    lines = [head]
    for r in results:
        p = r["phases_ms"]
        lines.append(
            f"| {r['engine']}{_vtag(r)} | {r['B']} | {r['step_ms_mean']:.1f} "
            f"({r['step_ms_min']:.1f}–{r['step_ms_max']:.1f}) | {r['tok_s']:.1f} | "
            f"{p['gather']:.1f} | {p['forward']:.1f} | {p['scatter']:.1f} | "
            f"{r['other_ms']:.1f} | {r['cpu_ms_per_step']:.1f} | "
            f"{r['aten_calls_per_step']:.0f} |"
        )
    return "\n".join(lines)


def render_spec(r: dict) -> str:
    """One line per speculative cell: every phase that ran. spec_cont's
    scatter sits inside its commit; spec_graph's verify holds the replay."""
    p = r["phases_ms"]
    keys = ("lookup", "gather", "build", "forward", "commit", "verify", "accept")
    parts = [f"{k} {p[k]:.2f}" for k in keys if p.get(k)]
    if "commit" in p:
        parts.append(f"(scatter {p['scatter']:.2f} of commit)")
    return (
        f"{r['engine']} B={r['B']}: {r['step_ms_mean']:.1f} ms/step, "
        f"{r['tokens_per_step']:.2f} tok/step -> {r['tok_s']:.1f} tok/s; "
        + ", ".join(parts)
        + f", other {r['other_ms']:.2f} ms"
    )


def render_top(r: dict, n: int = 8) -> str:
    lines = [f"top ops, {r['engine']} B={r['B']} (per step):"]
    for o in r["top_ops"][:n]:
        lines.append(
            f"  {o['op']:<40} total {o['cpu_ms_per_step']:7.2f} ms  "
            f"self {o['self_cpu_ms_per_step']:7.2f} ms  x{o['calls_per_step']:.0f}"
        )
    return "\n".join(lines)


def environment(args, runner) -> dict:
    from bench.provenance import git_state

    env = {
        "date": datetime.datetime.now().astimezone().isoformat(timespec="minutes"),
        "model": args.model,
        "device": str(runner.device),
        "dtype": str(runner.dtype),
        "torch": torch.__version__,
        **git_state(),
        # A/B flag of the fused rotary + KV write + attention launch
        "fused_attn": os.environ.get("NANOSERVE_FUSED_ATTN", "0"),
        "load_avg": os.getloadavg(),
    }
    try:
        from bench.compare import foreign_processes, memory_state

        env["foreign_cpu"], env["foreign_mem"] = foreign_processes()
        env["swap_used_mb"], env["mem_available_mb"] = memory_state()
    except Exception:  # noqa: BLE001 - the environment record is best effort
        pass
    return env


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--device", default=None)
    p.add_argument("--dtype", default=None, choices=["float16", "bfloat16", "float32"])
    p.add_argument("--engines", nargs="+", default=["paged"])
    p.add_argument("--batches", nargs="+", type=int, default=[1, 8, 32])
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--warm", type=int, default=3)
    p.add_argument(
        "--ctx",
        type=int,
        nargs="+",
        default=[64],
        help="prompt tokens per row; several values profile each with one model load",
    )
    p.add_argument(
        "--prompt",
        default="fox",
        choices=["fox", "grounded-edit"],
        help="fox: one repeated sentence cut to --ctx tokens; grounded-edit: "
        "the bench/grounded_edit.py passages, one per row (--ctx ignored)",
    )
    p.add_argument("--rows", type=int, default=12, help="top ops kept per cell")
    p.add_argument("--label", default=None)
    p.add_argument(
        "--out", default=None, help="JSON path (default results/stepprof[_label].json)"
    )
    p.add_argument(
        "--variants",
        nargs="+",
        default=["off"],
        choices=list(VARIANTS),
        help="decode GEMM variants (server/decode_gemm.py), interleaved per cell",
    )
    p.add_argument("--gemv-table", default=None, help="dispatch table for *gemv")
    p.add_argument(
        "--repeats", type=int, default=1, help="rounds of the variant interleave"
    )
    return p.parse_args(argv)


# variant -> (merge q/k/v + gate/up, skinny-GEMM table on)
VARIANTS = {
    "off": (False, False),
    "merge": (True, False),
    "gemv": (False, True),
    "merge_gemv": (True, True),
}


def summarize(results: list[dict]) -> list[dict]:
    """Per (engine, B, variant): the per-repeat step means, GPU busy and
    GEMM ms as mean and min-max across repeats."""
    groups: dict = {}
    for r in results:
        ctx = r.get("ctx_tokens")
        ctx = ctx if isinstance(ctx, int) else None  # per-row prompts: no one length
        key = (r["engine"], r["B"], r.get("variant", "off"), ctx)
        groups.setdefault(key, []).append(r)
    out = []
    for (eng, B, var, ctx), rs in groups.items():
        row = {"engine": eng, "B": B, "variant": var, "repeats": len(rs)}
        if ctx is not None:
            row["ctx_tokens"] = ctx
        for key in (
            "step_ms_mean",
            "tok_s",
            "gpu_busy_ms_per_step",
            "gemm_ms_per_step",
            "gemm_calls_per_step",
        ):
            v = [r[key] for r in rs if key in r]
            if v:
                row[key] = {
                    "mean": statistics.fmean(v),
                    "min": min(v),
                    "max": max(v),
                    "runs": v,
                }
        out.append(row)
    return out


def main(argv=None) -> int:
    args = parse_args(argv)
    from server.model import ModelRunner

    dtype = getattr(torch, args.dtype) if args.dtype else None
    runner = ModelRunner(args.model, device=args.device, dtype=dtype)
    runner.warmup()
    base = runner.encode(FOX)
    if args.prompt == "fox" and max(args.ctx) > len(base):
        raise SystemExit(
            f"--ctx {max(args.ctx)} is longer than the prompt ({len(base)})"
        )
    by_ctx = {c: base[:c] for c in args.ctx}
    if args.prompt == "grounded-edit":
        from bench.grounded_edit import prompts

        by_ctx = {0: [runner.encode(p) for p in prompts()]}
    env = environment(args, runner)
    print("environment:", json.dumps(env, indent=2), flush=True)

    from server import decode_gemm

    if any(VARIANTS[v][1] for v in args.variants):
        from server.kernels.skinny_gemm import load_table

        table = {}
        if args.gemv_table and str(runner.device).startswith("cuda"):
            table = load_table(args.gemv_table, torch.cuda.get_device_name(0))
        if not table:
            # nothing won in the microbench (or no CUDA): the gemv variants
            # would be identical to their table-less twins
            print("no gemv table entries: dropping the gemv variants", flush=True)
            args.variants = [v for v in args.variants if not VARIANTS[v][1]]
        args.gemv_table_entries = len(table)
    results = []
    cells = [
        (ctx, kind, B, rep, var)
        for ctx in by_ctx
        for kind in args.engines
        for B in args.batches
        for rep in range(args.repeats)
        for var in args.variants
    ]
    for ctx, kind, B, rep, var in cells:
        prompt_ids = by_ctx[ctx]
        merge, gemv = VARIANTS[var]
        with fused_attention(runner, kind):
            # applied before the state is built, so graphs capture it;
            # undone after the state (and its graphs) are gone
            h = decode_gemm.apply(
                runner, merge=merge, gemv=args.gemv_table if gemv else False
            )
            report = h.report()  # before undo(), which resets it
            try:
                r = profile_batch(
                    runner, kind, B, prompt_ids, args.steps, args.warm, args.rows
                )
            finally:
                import gc

                gc.collect()
                h.undo()
        r["variant"], r["rep"], r["decode_gemm"] = var, rep, report
        if gemv and not r["decode_gemm"]["gemv_table_entries"]:
            raise SystemExit(f"variant {var}: no gemv table applied ({report})")
        results.append(r)
        print(f"[{var} rep {rep}]", end=" ", flush=True)
        if "gpu_busy_ms_per_step" in r:
            print(
                f"  GEMM {r['gemm_ms_per_step']:.2f} ms in "
                f"{r['gemm_calls_per_step']:.0f} calls; "
                f"GPU busy {r['gpu_busy_ms_per_step']:.1f} of "
                f"{r['step_ms_mean']:.1f} ms; top kernels: "
                + "; ".join(
                    f"{k['kernel'][:40]} {k['gpu_ms_per_step']:.2f}"
                    for k in r["top_kernels"][:4]
                ),
                flush=True,
            )
        print(
            f"{kind} B={B}: {r['step_ms_mean']:.1f} ms/step -> {r['tok_s']:.1f} tok/s; "
            f"gather {r['phases_ms']['gather']:.1f} forward {r['phases_ms']['forward']:.1f} "
            f"scatter {r['phases_ms']['scatter']:.1f} other {r['other_ms']:.1f} ms; "
            f"CPU {r['cpu_ms_per_step']:.1f} ms, {r['aten_calls_per_step']:.0f} aten calls",
            flush=True,
        )
    for r in results:
        if r["engine"] in SPEC_KINDS:
            print(render_spec(r), flush=True)
    print("\n" + render_table(results))
    print("\n" + render_top(max(results, key=lambda r: r["B"])))
    summary = summarize(results)
    if len(args.variants) > 1 or args.repeats > 1:
        print("\nper variant, mean (min-max) over repeats:")
        for row in summary:
            parts = [f"{row['engine']} B={row['B']} {row['variant']}:"]
            for key, unit in (
                ("step_ms_mean", "ms/step"),
                ("tok_s", "tok/s"),
                ("gemm_ms_per_step", "GEMM ms"),
                ("gemm_calls_per_step", "GEMM calls"),
            ):
                if key in row:
                    v = row[key]
                    parts.append(
                        f"{v['mean']:.2f} ({v['min']:.2f}-{v['max']:.2f}) {unit}"
                    )
            print("  " + "  ".join(parts))

    out = args.out or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "results",
        f"stepprof{'_' + args.label if args.label else ''}.json",
    )
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(
            {
                "environment": env,
                "args": vars(args),
                "summary": summary,
                "results": results,
            },
            f,
            indent=2,
        )
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
