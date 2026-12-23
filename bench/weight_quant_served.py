"""Weight-only int8 / int4 on the served engine: decode tokens/s against fp16,
paired per round.

One ModelRunner and one InferenceService per arm (fp16, then each of
--modes), all alive at once, built as serve.py builds them (the engine's own
defaults: on a T4 the skinny-GEMM table, which quantized projections skip).
For each concurrency in --concurrency, one untimed warm round, then
--rounds timed rounds. Round r runs the arms in order r of all orders of
the arms (three arms: six orders, so --rounds 6 runs each once and every
arm takes every position twice). In each arm --waves x concurrency requests go
out --concurrency at a time, each decoding exactly --max-tokens tokens
(ignore_eos), and tok/s is tokens over wall time for the arm.

For each mode and concurrency: the paired ratio, mode tok/s over fp16 tok/s
in the same round, per round; its mean, min and max; its mean over the
rounds where the mode ran before fp16 and over those where it ran after;
and each arm's tok/s per round. A mode whose load or warm-up raises
is recorded with its error and left out of the ratios; an error in a
timed round ends the run.

The report is written before the first build, then rewritten after every
build, warm-up and round, with "complete": false until the last round;
each of those steps also prints one line with the seconds since start.
A run cut short (a cap, a crash) leaves the rounds it finished.

    uv run python -m bench.weight_quant_served --device cuda \\
        --engine paged_fused_graph --modes int8 int4 --concurrency 1 8
    uv run python -m bench.weight_quant_served --tiny --device cpu --rounds 2 \\
        --waves 2 --max-tokens 8 --label smoke
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

PROMPTS = [
    "Explain how a hash table handles collisions.",
    "Write a Python function that checks whether a string is a palindrome.",
    "Summarize the causes of the French Revolution in three sentences.",
    "What should I pack for a week of hiking in the mountains?",
    "Describe how a refrigerator keeps food cold.",
    "List three ways to make a small apartment feel bigger.",
    "How does compound interest work? Give an example.",
    "Write a haiku about the first snow of winter.",
]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--device", default=None)
    p.add_argument("--engine", default="paged_fused_graph")
    p.add_argument("--modes", nargs="+", default=["int8", "int4"])
    p.add_argument("--group-size", type=int, default=128)
    p.add_argument("--concurrency", nargs="+", type=int, default=[1, 8])
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument(
        "--waves", type=int, default=8, help="requests per arm = waves x concurrency"
    )
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--max-batch", type=int, default=8)
    p.add_argument("--num-blocks", type=int, default=512)
    p.add_argument(
        "--tiny", action="store_true", help="the tests' random 2-layer model"
    )
    p.add_argument("--label", default=None)
    p.add_argument("--out", default=None)
    return p.parse_args(argv)


def orders(arms: tuple[str, ...]) -> list[tuple[str, ...]]:
    """Every order of the arms, fp16 first in the first one."""
    return list(itertools.permutations(arms))


def run_arm(svc, prompts: list[str], n: int, concurrency: int, max_tokens: int) -> dict:
    def one(i):
        return svc.generate(
            prompts[i % len(prompts)], max_tokens=max_tokens, ignore_eos=True
        )

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        rs = list(ex.map(one, range(n)))
    sec = time.perf_counter() - t0
    toks = sum(r.get("tokens", 0) for r in rs)
    bad = [r.get("status") for r in rs if r.get("status") != "done"]
    return {
        "seconds": sec,
        "tokens": toks,
        "tok_s": toks / sec if sec else 0.0,
        "not_done": len(bad),
    }


def rounds_for(
    services: dict, a, concurrency: int, prompts: list[str], on_round=None
) -> list[dict]:
    """The timed rounds at one concurrency; services maps arm -> service,
    fp16 first. on_round(rounds so far) runs after every round."""
    arms = tuple(services)
    perms = orders(arms)
    out = []
    for r in range(a.rounds):
        order = perms[r % len(perms)]
        res = {}
        for arm in order:
            res[arm] = run_arm(
                services[arm], prompts, a.waves * concurrency, concurrency, a.max_tokens
            )
        out.append({"round": r, "order": list(order), "arms": res})
        if on_round is not None:
            on_round(out)
    return out


def ratios(rounds: list[dict], mode: str) -> dict:
    """mode tok/s over fp16 tok/s per round, and by whether mode ran first."""
    per = []
    for x in rounds:
        r = x["arms"][mode]["tok_s"] / x["arms"]["fp16"]["tok_s"]
        before = x["order"].index(mode) < x["order"].index("fp16")
        per.append({"round": x["round"], "ratio": r, "mode_first": before})

    def mean(v):
        return statistics.fmean(v) if v else None

    rs = [p["ratio"] for p in per]
    return {
        "per_round": per,
        "mean": mean(rs),
        "min": min(rs) if rs else None,
        "max": max(rs) if rs else None,
        "mode_first": mean([p["ratio"] for p in per if p["mode_first"]]),
        "mode_second": mean([p["ratio"] for p in per if not p["mode_first"]]),
        "n_mode_first": sum(p["mode_first"] for p in per),
    }


def _runner(a, mode):
    if a.tiny:
        from server.weight_quant import quantize_model
        from tests.tiny import tiny_runner

        m = tiny_runner()
        if mode:
            m.quant_report = quantize_model(
                m.model, mode, group_size=min(a.group_size, 32), dtype=m.dtype
            )
            m.quant = mode
        return m
    from server.model import ModelRunner

    return ModelRunner(a.model, a.device, quant=mode, group_size=a.group_size)


def build(a, log=print) -> tuple[dict, dict]:
    """arm -> service for every arm that loads and warms up; arm -> error
    for the others. fp16 must load."""
    from server.service import InferenceService

    services, errors = {}, {}
    for arm in ("fp16", *a.modes):
        try:
            m = _runner(a, None if arm == "fp16" else arm)
            svc = InferenceService(
                m, engine=a.engine, max_batch=a.max_batch, num_blocks=a.num_blocks
            )
            svc.generate(PROMPTS[0], max_tokens=4, ignore_eos=True)
            services[arm] = svc
            svc._wq_runner = m
            log(f"built {arm}")
        except Exception as ex:  # noqa: BLE001
            if arm == "fp16":
                raise
            errors[arm] = f"{type(ex).__name__}: {ex}"[:400]
            log(f"{arm} failed to build: {errors[arm][:120]}")
    return services, errors


def cell_of(rs: list[dict], live) -> dict:
    return {
        "rounds": rs,
        "ratio": {m: ratios(rs, m) for m in live if m != "fp16"},
        "tok_s": {arm: [x["arms"][arm]["tok_s"] for x in rs] for arm in live},
        "not_done": sum(v["not_done"] for x in rs for v in x["arms"].values()),
    }


def measure(a, services: dict, errors: dict, cells=None, save=None, log=print) -> dict:
    """cells is filled in place and save() runs after every warm-up and
    round, so a run cut short leaves the rounds it finished."""
    cells = {} if cells is None else cells
    save = save or (lambda: None)
    for c in a.concurrency:
        live = dict(services)
        for arm in list(live):  # warm round: graphs for this batch size
            try:
                run_arm(live[arm], PROMPTS, max(c, 2), c, min(a.max_tokens, 16))
            except Exception as ex:  # noqa: BLE001
                if arm == "fp16":
                    raise
                errors[f"{arm}@c{c}"] = f"{type(ex).__name__}: {ex}"[:400]
                del live[arm]
        log(f"c{c} warm round done: {list(live)}")
        save()

        def on_round(rs, c=c, live=live):
            cells[str(c)] = cell_of(rs, live)
            x = rs[-1]
            toks = ", ".join(f"{k} {v['tok_s']:.1f}" for k, v in x["arms"].items())
            log(f"c{c} round {x['round']} {'/'.join(x['order'])}: tok/s {toks}")
            save()

        rounds_for(live, a, c, PROMPTS, on_round)
    return cells


def main(argv=None) -> int:
    a = parse_args(argv)
    import torch

    from bench.constrained_suite import machine

    env = {**machine(), "torch": torch.__version__}
    if torch.cuda.is_available():
        env["gpu"] = torch.cuda.get_device_name(0)
        env["capability"] = list(torch.cuda.get_device_capability(0))
    out = a.out or (
        "results/weight_quant_served" + (f"_{a.label}" if a.label else "") + ".json"
    )
    t0 = time.perf_counter()

    def log(msg):
        print(f"[{time.perf_counter() - t0:7.1f}s] {msg}", flush=True)

    report = {
        "args": vars(a),
        "environment": env,
        "complete": False,
        "arms": [],
        "errors": {},
        "info": {},
        "cells": {},
    }

    from server.kernels import int8_gemv

    # launches before this run: the counter is per process, and a caller
    # (pytest, after the CUDA tests) may have launched the kernel already
    calls0 = int8_gemv.KERNEL_CALLS

    def save():
        report["seconds"] = time.perf_counter() - t0
        # the int8 GEMV's launches in this run and its table's shapes: 0
        # launches after an int8 round on CUDA means the kernel did not run
        # (torch's kernel or the prefill path did)
        report["int8_gemv"] = {
            "kernel_calls": int8_gemv.KERNEL_CALLS - calls0,
            "table_entries": len(int8_gemv._TABLE),
        }
        tmp = out + ".tmp"
        with open(tmp, "w") as f:
            f.write(json.dumps(report, indent=1) + "\n")
        os.replace(tmp, out)

    save()
    services, errors = build(a, log)
    report["errors"] = errors
    report["arms"] = list(services)
    for arm, s in services.items():
        m = s._wq_runner
        report["info"][arm] = {
            "quant": getattr(m, "quant", None),
            "device": str(getattr(m, "device", None)),
            "dtype": str(getattr(m, "dtype", None)),
        }
    save()
    try:
        cells = measure(a, services, errors, report["cells"], save, log)
    finally:
        for s in services.values():
            s.stop()
    report["complete"] = True
    save()
    for c, cell in cells.items():
        for m, r in cell["ratio"].items():
            print(
                f"c{c} {m}/fp16: "
                + json.dumps({k: r[k] for k in r if k != "per_round"})
            )
    if errors:
        print("errors:", json.dumps(errors))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
