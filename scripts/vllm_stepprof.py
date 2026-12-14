"""vLLM's decode step on the same footing as bench.stepprof: wall time and
GPU kernels per step at batch B with a ctx-token prompt.

Runs in the vLLM venv (vLLM pins its own torch), offline engine in-process
(VLLM_ENABLE_V1_MULTIPROCESSING=0) so torch.profiler sees the kernels. The
engine settings match bench.compare's vLLM server: fp16, max-num-seqs = B,
max-model-len 2048, gpu-memory-utilization 0.85, seed 0, CUDA graphs on.

A decode step is isolated by difference: generate(max_tokens=1) is prefill
plus the first token; generate(max_tokens=1+S) adds S decode steps. Per-step
wall = (median long - median short) / S over --reps runs each; per-kernel
GPU time = (long profile - short profile) / S. The prompt is the same text
bench.stepprof encodes, cut to ctx tokens, repeated B times.

    python scripts/vllm_stepprof.py --batches 8 32 --out results/stepprof_t4_vllm.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

TEXT = (
    "The quick brown fox jumps over the lazy dog and keeps on running through "
    "the field. " * 30
)  # bench.stepprof's FOX: the same first tokens at every --ctx


def kernel_times(prof) -> dict[str, tuple[float, int]]:
    """Device-side kernel events only (memcpy/memset included), summed by name:
    name -> (us, count). CPU-side ops never carry device time here."""
    from torch.autograd import DeviceType

    out: dict[str, list] = {}
    for e in prof.events():
        if e.device_type != DeviceType.CUDA:
            continue
        us = float(e.time_range.elapsed_us())  # a kernel event's range is on the device
        if not us:
            continue
        acc = out.setdefault(e.name, [0.0, 0])
        acc[0] += us
        acc[1] += 1
    return {k: (v[0], v[1]) for k, v in out.items()}


def first_token_fields(short: list[float], ks: dict, rows: int) -> dict:
    """generate(max_tokens=1): the prefill and the first token, the engine's
    own time to first token with no server (at batch B, until all B rows
    have one). short: its wall times in seconds; ks: its profile's kernels,
    name -> (GPU us, calls)."""
    return {
        "first_token_ms": statistics.median(short) * 1e3,
        "first_token_ms_min": min(short) * 1e3,
        "first_token_ms_max": max(short) * 1e3,
        "first_token_gpu_busy_ms": sum(us for us, _ in ks.values()) / 1e3,
        "first_token_kernel_calls": sum(n for _, n in ks.values()),
        "first_token_top_kernels": [
            {"kernel": k[:120], "gpu_ms": round(us / 1e3, 3), "calls": n}
            for k, (us, n) in sorted(ks.items(), key=lambda kv: -kv[1][0])[:rows]
        ],
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--batches", type=int, nargs="+", default=[8, 32])
    p.add_argument(
        "--ctx",
        type=int,
        nargs="+",
        default=[64],
        help="prompt tokens; several values are profiled with one engine",
    )
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--reps", type=int, default=7)
    p.add_argument("--rows", type=int, default=12)
    p.add_argument(
        "--no-prefix-caching",
        action="store_true",
        help="vLLM's prefix cache off: every row reads its own copy of the "
        "prompt's KV, as bench.stepprof's rows do",
    )
    p.add_argument("--gpu-mem", type=float, default=0.85)
    p.add_argument("--out", default="results/stepprof_t4_vllm.json")
    p.add_argument(
        "--spec-config",
        default=None,
        help="JSON --speculative-config, e.g. bench.compare's n-gram one; with "
        "it a step is a verify round, counted from vLLM's draft counter",
    )
    p.add_argument(
        "--prompt",
        choices=["fox", "grounded-edit"],
        default="fox",
        help="grounded-edit: bench/grounded_edit.py's copy-heavy prompts "
        "(row i gets prompt i), whole, instead of --ctx tokens of TEXT",
    )
    args = p.parse_args(argv)

    import torch
    import vllm
    from vllm import LLM, SamplingParams

    spec = json.loads(args.spec_config) if args.spec_config else None
    llm = LLM(
        model=args.model,
        dtype="float16",
        max_num_seqs=max(args.batches),
        max_model_len=2048,
        gpu_memory_utilization=args.gpu_mem,
        seed=0,
        # the draft counter is read through llm.get_metrics(), which needs stats on
        **({"speculative_config": spec, "disable_log_stats": False} if spec else {}),
        **({"enable_prefix_caching": False} if args.no_prefix_caching else {}),
    )
    tok = llm.get_tokenizer()
    base = tok.encode(TEXT)
    if args.prompt == "grounded-edit":
        import sys

        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from bench.grounded_edit import prompts as ge_prompts

        by_ctx = {len(base[: args.ctx[0]]): [tok.encode(x) for x in ge_prompts()]}
    else:
        if max(args.ctx) > len(base):
            raise SystemExit(
                f"--ctx {max(args.ctx)} is longer than the prompt ({len(base)})"
            )
        by_ctx = {c: [base[:c]] for c in args.ctx}
    cur = {"rows": None}

    def drafts() -> float:
        """vLLM's draft-round counter (one per verify round per request)."""
        total = 0.0
        for m in llm.get_metrics():
            if m.name.endswith("spec_decode_num_drafts"):
                total += float(getattr(m, "value", 0.0))
        return total

    env = {
        "model": args.model,
        "vllm": vllm.__version__,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "ctx_tokens": list(by_ctx),
        "prefix_caching": not args.no_prefix_caching,
        "steps": args.steps,
        "reps": args.reps,
        "max_num_seqs": max(args.batches),
        "method": "difference of generate(max_tokens=1+steps) and generate(max_tokens=1)",
        "speculative_config": spec,
        "prompt": args.prompt,
    }
    print(json.dumps(env), flush=True)

    def gen(B: int, n: int) -> float:
        rows = cur["rows"]
        prompts = [{"prompt_token_ids": list(rows[i % len(rows)])} for i in range(B)]
        sp = SamplingParams(max_tokens=n, temperature=0.0, ignore_eos=True)
        torch.cuda.synchronize()
        t = time.perf_counter()
        outs = llm.generate(prompts, sp, use_tqdm=False)
        torch.cuda.synchronize()
        assert all(len(o.outputs[0].token_ids) == n for o in outs)
        return time.perf_counter() - t

    results = []
    for ctx, rows_ in by_ctx.items():
        cur["rows"] = rows_
        for B in args.batches:
            S = args.steps
            for _ in range(3):  # warm: graphs, allocator, compile caches
                gen(B, 1)
                gen(B, 1 + S)
            short, long_, rounds = [], [], []
            for _ in range(args.reps):  # interleaved so drift hits both
                short.append(gen(B, 1))
                d0 = drafts() if spec else 0.0
                long_.append(gen(B, 1 + S))
                # verify rounds the S extra tokens took (per request; all B rows
                # verify together, so a batch step is one round of each row)
                rounds.append((drafts() - d0) / B if spec else float(S))
            R = statistics.median(rounds)
            if R <= 0:
                raise SystemExit(
                    "no verify rounds counted: llm.get_metrics() has no draft counter"
                )
            per_step = [(lo - sh) / r * 1e3 for sh, lo, r in zip(short, long_, rounds)]
            step_ms = (statistics.median(long_) - statistics.median(short)) / R * 1e3

            acts = [
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
            with torch.profiler.profile(activities=acts) as ps:
                gen(B, 1)
            with torch.profiler.profile(activities=acts) as pl:
                gen(B, 1 + S)
            ks, kl = kernel_times(ps), kernel_times(pl)
            diff = {}
            for name, (us, n) in kl.items():
                us0, n0 = ks.get(name, (0.0, 0))
                d_us, d_n = us - us0, n - n0
                if d_us > 0:
                    diff[name] = (d_us / R / 1e3, d_n / R)
            busy = sum(v[0] for v in diff.values())
            top = sorted(diff.items(), key=lambda kv: -kv[1][0])[: args.rows]
            row = {
                "engine": "vllm",
                "B": B,
                "ctx_tokens": ctx,
                "steps": S,
                "verify_rounds": R,
                "tokens_per_round": S / R,
                "step_ms": step_ms,
                "step_ms_min": min(per_step),
                "step_ms_max": max(per_step),
                "tok_s": B * (S / R) / (step_ms / 1e3),
                "gpu_busy_ms_per_step": busy,
                **first_token_fields(short, ks, args.rows),
                "top_kernels": [
                    {
                        "kernel": k[:120],
                        "gpu_ms_per_step": round(v[0], 3),
                        "calls_per_step": round(v[1], 1),
                    }
                    for k, v in top
                ],
            }
            results.append(row)
            print(
                f"ctx={ctx} B={B} first token {row['first_token_ms']:.2f} ms, "
                f"step {step_ms:.2f} ms ({min(per_step):.2f}-{max(per_step):.2f}) "
                f"GPU busy {busy:.2f} ms",
                flush=True,
            )
            for k in row["top_kernels"][:6]:
                print(
                    f"   {k['gpu_ms_per_step']:7.3f} ms x{k['calls_per_step']:5.1f}  {k['kernel']}",
                    flush=True,
                )

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(
            {"environment": env, "args": vars(args), "results": results}, f, indent=2
        )
    print("wrote", args.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
