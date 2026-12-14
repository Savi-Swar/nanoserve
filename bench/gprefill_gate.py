"""The exactness gate for the captured prefill as the graphed engines'
default (docs/gprefill_default.md).

For paged_fused_graph and paged_fused_graph_compiled at max batch 1, 8 and
32, each cell builds the engine twice on the same model: once with
NANOSERVE_GRAPH_PREFILL=0 and once as it starts with the variable unset.
Each build serves twice the max batch in greedy requests of the short
prompts (bench.compare's, encoded as the server encodes them), all queued
before the worker starts, at four lengths by request index (as
bench.fused_attn_bench's gate), so later admissions join as rows leave.

A cell passes when every request's tokens match between the two builds,
every request ran its full length, the off build has no captured prefill,
the default build has one, and it replayed a captured prefill at least
once (an admission with no bucket runs eagerly, and a cell where every
admission did would check nothing). No timing.

    python -m bench.gprefill_gate --max-tokens 128 --out OUT/gp_gate.json
"""

from __future__ import annotations

import argparse
import json
import os
import threading

ENGINES = ("paged_fused_graph", "paged_fused_graph_compiled")
BATCHES = (1, 8, 32)
VAR = "NANOSERVE_GRAPH_PREFILL"


def gate_lengths(n: int, max_tokens: int) -> list[int]:
    """Tokens per request: max_tokens down in steps of an eighth, by request
    index mod 4, so rows of one batch leave at four different steps."""
    step = max(1, max_tokens // 8)
    return [max_tokens - step * (i % 4) for i in range(n)]


def gate_once(runner, eng_cls, prompts, max_batch: int, max_tokens: int) -> dict:
    """One engine build and one pass over the requests, all queued before the
    worker starts: the tokens, whether the state built a captured prefill
    and how many admissions replayed it."""
    from server.request import Request, SamplingParams

    per = (max(map(len, prompts)) + max_tokens) // 16 + 2
    eng = eng_cls(runner, max_batch=max_batch, num_blocks=per * max_batch + 32)
    gp = getattr(eng.state, "_graph_prefill", None)
    r0 = gp.replays if gp is not None else 0
    done = threading.Semaphore(0)
    eng.on_finish = lambda req: done.release()
    lengths = gate_lengths(len(prompts), max_tokens)
    reqs = [
        Request(
            i,
            "",
            SamplingParams(max_tokens=n, temperature=0.0, ignore_eos=True),
            prompt_ids=list(p),
        )
        for i, (p, n) in enumerate(zip(prompts, lengths))
    ]
    for q in reqs:
        eng.submit(q)
    eng.start()
    try:
        for _ in reqs:
            if not done.acquire(timeout=600):
                raise RuntimeError("engine stalled")
    finally:
        eng.stop()
    return {
        "tokens": [list(q.output_tokens) for q in reqs],
        "graph_prefill": gp is not None,
        # True: replayed from CUDA graphs; False: the padded forward run
        # eagerly (NANOSERVE_GRAPH_PREFILL=padded); None: no bucketed prefill
        "capture": bool(gp.capture) if gp is not None else None,
        "replays": (gp.replays - r0) if gp is not None else 0,
    }


def first_divergence(a: list[list[int]], b: list[list[int]]) -> dict | None:
    """The first row whose tokens differ and the index they differ at."""
    for row, (x, y) in enumerate(zip(a, b)):
        if x != y:
            at = next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), None)
            return {"row": row, "at": min(len(x), len(y)) if at is None else at}
    return None


def gate_cell(runner, eng_cls, prompts, max_batch: int, max_tokens: int) -> dict:
    """The engine with the variable at 0, then unset. The variable is put
    back as it was afterwards."""
    saved = os.environ.get(VAR)
    try:
        os.environ[VAR] = "0"
        off = gate_once(runner, eng_cls, prompts, max_batch, max_tokens)
        os.environ.pop(VAR, None)
        on = gate_once(runner, eng_cls, prompts, max_batch, max_tokens)
    finally:
        if saved is None:
            os.environ.pop(VAR, None)
        else:
            os.environ[VAR] = saved
    lengths = gate_lengths(len(prompts), max_tokens)
    exact = sum(x == y for x, y in zip(off["tokens"], on["tokens"]))
    cell = {
        "max_batch": max_batch,
        "requests": len(prompts),
        "prompt_tokens": [len(p) for p in prompts],
        "tokens_per_request": lengths,
        "rows_token_exact": exact,
        "first_divergence": first_divergence(off["tokens"], on["tokens"]),
        "rows_full_length": sum(len(t) == n for t, n in zip(on["tokens"], lengths)),
        "graph_prefill_off": off["graph_prefill"],
        "graph_prefill_default": on["graph_prefill"],
        "replays_off": off["replays"],
        "replays_default": on["replays"],
    }
    cell["pass"] = (
        exact == len(prompts)
        and cell["rows_full_length"] == len(prompts)
        and not cell["graph_prefill_off"]
        and cell["graph_prefill_default"]
        and cell["replays_default"] > 0
    )
    return cell


def gate(model: str, max_tokens: int, device: str = "cuda", dtype=None) -> dict:
    import torch

    from bench.compare import WORKLOADS
    from server.engine import ENGINES as ALL
    from server.model import ModelRunner

    runner = ModelRunner(model, device=device, dtype=dtype or torch.float16)
    unset = os.environ.get(VAR, "") == ""
    short = WORKLOADS["short"]
    cells = []
    for name in ENGINES:
        for B in BATCHES:
            prompts = [runner.encode(short[i % len(short)]) for i in range(2 * B)]
            cell = {"engine": name} | gate_cell(
                runner, ALL[name], prompts, B, max_tokens
            )
            print(json.dumps({k: v for k, v in cell.items() if k != "prompt_tokens"}),
                  flush=True)  # fmt: skip
            cells.append(cell)
    return {
        "variable_unset": unset,
        "cells": cells,
        "all_pass": unset and all(c["pass"] for c in cells),
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    from bench.provenance import git_state

    out = gate(a.model, a.max_tokens)
    out["args"] = vars(a)
    out["environment"] = git_state()
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"all_pass={out['all_pass']}", flush=True)
    return 0 if out["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
