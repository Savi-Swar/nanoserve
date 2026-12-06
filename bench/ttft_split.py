"""Where does time to first token go? One request admitted into spec_graph.

At concurrency 1 the server's TTFT is almost all admit: tokenize the prompt,
prefill it, sample the first token, write its KV into the paged pool
(results/ttft_prediction_t4.md). This bench admits one request at a time
into an empty spec_graph state, as the serving loop does (can_admit, then
add), and reports per prompt:

- admit_ms: the clean admit, synced before and after, with no
  instrumentation inside (median over --reps);
- split: the same admit with each part timed (synced around it):
  encode (and how many times the prompt was tokenized), forward, kv_write
  (the copy into the pool) and other (sampling, uploads, bookkeeping). The
  syncs perturb the admit; read the split next to admit_ms;
- forward: the prefill forward called directly with logits for every
  position (keep_all) or the last only (keep_last): host issue time (until
  the call returns, before a sync) against total time. Issue time close to
  total means the prefill is launch-bound; well under it, compute-bound.

Prompts are the grounded-edit workload's (the served ones) plus synthetic
prompts of --lengths tokens, so a line of admit_ms against length gives the
fixed cost and the per-token cost.

    python -m bench.ttft_split --out results/ttft_split_t4.json
    uv run python -m bench.ttft_split --model Qwen/Qwen2.5-0.5B-Instruct \
        --device cpu --lengths 32 64 --workload-prompts 2 --reps 1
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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Timed:
    """Wrap a callable; accumulate synced wall time and calls in bucket."""

    def __init__(self, fn, sync, bucket: dict, key: str):
        self.fn, self.sync, self.bucket, self.key = fn, sync, bucket, key

    def __call__(self, *a, **k):
        self.sync()
        t = time.perf_counter()
        out = self.fn(*a, **k)
        self.sync()
        self.bucket[self.key] = self.bucket.get(self.key, 0.0) + (
            time.perf_counter() - t
        )
        self.bucket[self.key + "_calls"] = self.bucket.get(self.key + "_calls", 0) + 1
        return out


def make_state(runner, max_prompt: int, max_tokens: int, max_batch: int):
    from server.spec_graph import SpecGraphState

    per_seq = (max_prompt + max_tokens + 15) // 16 + 1
    return SpecGraphState(
        runner,
        num_blocks=per_seq * max_batch + 32,
        block_size=16,
        max_batch=max_batch,
    )


def _request(i: int, prompt, max_tokens: int) -> Request:
    sp = SamplingParams(max_tokens=max_tokens, temperature=0.0, ignore_eos=True)
    if isinstance(prompt, str):
        return Request(i, prompt, sp)  # as served: the engine tokenizes it
    return Request(i, "", sp, prompt_ids=list(prompt))


def admit(state, req) -> None:
    """What the serving loop does to admit one request into an empty state."""
    if not state.can_admit(req):
        raise RuntimeError("the state has no room for the request")
    state.add([req])


def clean_admit_ms(runner, state, prompt, max_tokens: int, rid: int) -> float:
    req = _request(rid, prompt, max_tokens)
    runner.sync()
    t = time.perf_counter()
    admit(state, req)
    runner.sync()
    ms = 1e3 * (time.perf_counter() - t)
    state.evict([0])
    return ms


def split_admit(runner, state, prompt, max_tokens: int, rid: int) -> dict:
    """The admit with its parts timed: encode, forward, kv_write, other."""
    bucket: dict = {}
    model, encode = runner.model, runner.encode
    store = state.store
    write_range = store.write_range
    runner.model = Timed(model, runner.sync, bucket, "forward")
    runner.encode = Timed(encode, runner.sync, bucket, "encode")
    store.write_range = Timed(write_range, runner.sync, bucket, "kv_write")
    req = _request(rid, prompt, max_tokens)
    try:
        runner.sync()
        t = time.perf_counter()
        admit(state, req)
        runner.sync()
        total = time.perf_counter() - t
    finally:
        runner.model, runner.encode = model, encode
        store.write_range = write_range
    state.evict([0])
    parts = {k: 1e3 * bucket.get(k, 0.0) for k in ("encode", "forward", "kv_write")}
    return {
        "total_ms": 1e3 * total,
        **{f"{k}_ms": v for k, v in parts.items()},
        "other_ms": 1e3 * total - sum(parts.values()),
        "encode_calls": bucket.get("encode_calls", 0),
        "forward_calls": bucket.get("forward_calls", 0),
    }


@torch.no_grad()
def forward_ms(runner, ids: list[int], keep: int) -> dict:
    """One prefill forward over ids, logits for the last `keep` positions
    (0 = all). Host issue time and total time."""
    from transformers import DynamicCache

    dev = runner.device
    x = torch.tensor([ids], device=dev)
    mask = torch.ones_like(x)
    runner.sync()
    t = time.perf_counter()
    out = runner.model(
        input_ids=x,
        attention_mask=mask,
        past_key_values=DynamicCache(),
        use_cache=True,
        logits_to_keep=keep,
    )
    issue = time.perf_counter() - t
    runner.sync()
    total = time.perf_counter() - t
    del out
    return {"issue_ms": 1e3 * issue, "total_ms": 1e3 * total}


def _median(xs: list[float]) -> float:
    return statistics.median(xs) if xs else float("nan")


def fit(points: list[tuple[int, float]]) -> dict:
    """Least squares ms = intercept + slope * tokens."""
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else 0.0
    return {"ms_per_token": slope, "fixed_ms": my - slope * mx, "points": len(xs)}


def measure(runner, prompts: list, reps: int, max_tokens: int, max_batch: int):
    """prompts: strings (tokenized by the engine, as served) or id lists."""
    ids_of = [p if not isinstance(p, str) else runner.encode(p) for p in prompts]
    state = make_state(runner, max(len(i) for i in ids_of), max_tokens, max_batch)
    # warm: the first admit pays one-off costs (allocator, kernels' autotune)
    for p in prompts[:2]:
        clean_admit_ms(runner, state, p, max_tokens, -1)
    cells = []
    rid = 0
    for p, ids in zip(prompts, ids_of):
        clean, splits, fwd = [], [], {"keep_all": [], "keep_last": []}
        for _ in range(reps):
            clean.append(clean_admit_ms(runner, state, p, max_tokens, rid))
            splits.append(split_admit(runner, state, p, max_tokens, rid + 1))
            fwd["keep_all"].append(forward_ms(runner, ids, 0))
            fwd["keep_last"].append(forward_ms(runner, ids, 1))
            rid += 2
        cells.append(
            {
                "prompt_tokens": len(ids),
                "as_text": isinstance(p, str),
                "admit_ms": _median(clean),
                "admit_ms_runs": clean,
                "split": {
                    k: _median([s[k] for s in splits])
                    for k in splits[0]
                    if k.endswith("_ms")
                }
                | {
                    "encode_calls": splits[0]["encode_calls"],
                    "forward_calls": splits[0]["forward_calls"],
                },
                "forward": {
                    k: {f: _median([r[f] for r in v]) for f in v[0]}
                    for k, v in fwd.items()
                },
            }
        )
        c = cells[-1]
        print(
            f"{c['prompt_tokens']:4d} tok {'text' if c['as_text'] else 'ids '}: "
            f"admit {c['admit_ms']:.1f} ms; split {json.dumps(c['split'])}; "
            f"forward {json.dumps(c['forward'])}",
            flush=True,
        )
    return {
        "cells": cells,
        "fit_admit": fit([(c["prompt_tokens"], c["admit_ms"]) for c in cells]),
        "fit_forward_keep_all": fit(
            [(c["prompt_tokens"], c["forward"]["keep_all"]["total_ms"]) for c in cells]
        ),
        "fit_forward_keep_last": fit(
            [(c["prompt_tokens"], c["forward"]["keep_last"]["total_ms"]) for c in cells]
        ),
    }


def environment(args, runner) -> dict:
    env = {
        "date": datetime.datetime.now().astimezone().isoformat(timespec="minutes"),
        "model": args.model,
        "device": str(runner.device),
        "dtype": str(runner.dtype),
        "torch": torch.__version__,
        "load_avg": os.getloadavg(),
    }
    if str(runner.device).startswith("cuda"):
        env["gpu"] = torch.cuda.get_device_name(0)
    try:
        from bench.provenance import git_state

        env.update(git_state(ROOT))
    except Exception:  # noqa: BLE001 - provenance is best effort
        pass
    return env


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--device", default="cuda")
    p.add_argument("--lengths", type=int, nargs="+", default=[32, 128, 256, 512])
    p.add_argument(
        "--workload-prompts",
        type=int,
        default=8,
        help="grounded-edit prompts to admit as text (as served)",
    )
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--max-batch", type=int, default=8)
    p.add_argument("--out", default=os.path.join(ROOT, "results", "ttft_split.json"))
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    from bench.grounded_edit import prompts as workload
    from server.kernels.paged_attention_triton import use_triton_attention
    from server.model import ModelRunner

    runner = ModelRunner(args.model, device=args.device)
    runner.warmup()
    use_triton_attention(runner.model)  # as spec_graph is served
    texts = workload()[: args.workload_prompts]
    filler = runner.encode(" ".join(workload()))
    prompts = list(texts) + [filler[:n] for n in args.lengths]
    env = environment(args, runner)
    print("environment:", json.dumps(env), flush=True)
    res = measure(runner, prompts, args.reps, args.max_tokens, args.max_batch)
    res = {"args": vars(args), "environment": env} | res
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    for k in ("fit_admit", "fit_forward_keep_all", "fit_forward_keep_last"):
        print(k, json.dumps(res[k]))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
