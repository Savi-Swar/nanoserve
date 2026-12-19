"""Tensor parallel on a real checkpoint: greedy agreement and step time.

Runs the same chat-templated prompts, greedy, EOS ignored, through the
fused paged engine path twice: unsharded on one device, then split across
--tp ranks (server/tensor_parallel.py). Reports the fraction of rows whose
tokens are identical, the first position where any row diverges (the
expected cause is the fp16 all-reduce summing in a different order than one
matmul, so near-ties flip late in a sequence; not yet isolated by a run with
an fp32 all-reduce. A sharding bug would diverge at token 0), the control channel's token-mismatch count, and decode tok/s
for both: one full-batch warm-up (with every decode-kernel specialization
compiled first) and then --runs timed repetitions per path, mean and
min-max. Both paths run the same dtype, asserted: the first two Kaggle runs
built the single-device baseline on "cuda:0", which pick_dtype then mapped to
fp32 against fp16 ranks, so their speedup and row agreement were invalid.
Writes results/tp_check[_label].json.

    python -m bench.tp_check --model Qwen/Qwen2.5-3B-Instruct --tp 2      # 2 GPUs
    python -m bench.tp_check --model Qwen/Qwen2.5-0.5B-Instruct --device cpu \\
        --batch 4 --max-tokens 16 --label smoke                           # gloo on CPU
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import statistics
import time

import torch
import torch.multiprocessing as mp

from bench.spec_draft_study import PROMPTS, environment, render


def _prompts(tok, n):
    flat = [p for g in PROMPTS.values() for p in g]
    return [render(tok, flat[i % len(flat)]) for i in range(n)]


def _state(runner, prompts, max_tokens, graphs=False, compile_layers=False):
    """The fused paged state. Eager: a fresh one per run, as before. With
    graphs (docs/tp_graph.md): one state per runner, built on the first call
    with blocks for --max-tokens and its buckets recorded once, then reused
    (every row is evicted at the end of a run)."""
    from server.engine import graph_buckets_for
    from server.kernels import paged_attention_triton as pat
    from server.paged_exec import PagedBatchState

    st = getattr(runner, "_tp_check_state", None)
    if st is not None:
        return st
    pat.use_triton_attention(runner.model)
    pat.warm_decode_kernels(runner.model, block_size=16)
    per = (max(map(len, prompts)) + max_tokens) // 16 + 2
    kw = {}
    if graphs:
        kw = {
            "graphs": True,
            "graph_buckets": graph_buckets_for(len(prompts)),
            "graph_compile": compile_layers,
        }
    st = PagedBatchState(runner, num_blocks=per * len(prompts) + 8, fused=True, **kw)
    if graphs:
        runner._tp_check_state = st
    return st


def _run(runner, prompts, max_tokens, a=None):
    from server.request import Request, SamplingParams

    graphs = bool(a is not None and a.graphs)
    st = _state(
        runner,
        prompts,
        a.max_tokens if graphs else max_tokens,
        graphs,
        bool(a is not None and a.compile),
    )
    reqs = [
        Request(
            i,
            "",
            SamplingParams(max_tokens=max_tokens, temperature=0.0, ignore_eos=True),
            prompt_ids=list(p),
        )
        for i, p in enumerate(prompts)
    ]
    runner.sync()
    t0 = time.perf_counter()
    st.add(reqs)
    while st.size:
        done = sorted(st.step())
        if done:
            st.evict(done)
    runner.sync()
    wall = time.perf_counter() - t0
    return [r.output_tokens for r in reqs], sum(
        len(r.output_tokens) for r in reqs
    ) / wall


def _replays(runner) -> int:
    st = getattr(runner, "_tp_check_state", None)
    return 0 if st is None else st.graph_steps


def _timed(runner, prompts, a):
    """Full-batch warm-up, then --runs timed runs: (first run's tokens, tok/s list)."""
    _run(runner, prompts, 8, a)
    out, tps = None, []
    for _ in range(a.runs):
        toks, t = _run(runner, prompts, a.max_tokens, a)
        out = out or toks
        tps.append(t)
    return out, tps


def _spread(v):
    return {"mean": statistics.fmean(v), "min": min(v), "max": max(v), "runs": v}


def _rank(rank, a, port, q):
    from server.tensor_parallel import (
        close_process,
        init_process,
        load_runner,
        worker_loop,
    )

    cuda = a.device == "cuda"
    group, tp = init_process(rank, a.tp, port, "cuda" if cuda else "cpu")
    dev = f"cuda:{rank}" if cuda else "cpu"
    dtype = torch.float16 if cuda else torch.float32
    r = load_runner(a.model, rank, a.tp, group, tp, dev, dtype)
    r.sync = (lambda: torch.cuda.synchronize(rank)) if cuda else (lambda: None)
    assert r.dtype == dtype, (r.dtype, dtype)
    try:
        if rank == 0:
            prompts = _prompts(r.tokenizer, a.batch)
            out, tps = _timed(r, prompts, a)
            tp.send(("stop",))
            q.put(("lead", out, tps, _replays(r)))
        else:
            worker_loop(r)
            q.put(("worker", tp.mismatches))
    finally:
        close_process(tp)


def _reap(procs, wait_s: float = 60.0) -> None:
    """Join the ranks; one still alive after wait_s would keep this process
    (and a GPU) waiting at exit, so it is killed, and its exit code
    (negative) fails the check."""
    for pr in procs:
        pr.join(timeout=wait_s)
    for pr in procs:
        if pr.is_alive():
            pr.kill()
            pr.join(timeout=30)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--tp", type=int, default=2)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--runs", type=int, default=3, help="timed runs per path")
    p.add_argument("--label", default=None)
    p.add_argument(
        "--graphs",
        action="store_true",
        help="both paths decode through CUDA graphs, recorded once per bucket",
    )
    p.add_argument(
        "--compile",
        action="store_true",
        help="with --graphs: the graphs built from compiled decoder layers",
    )
    a = p.parse_args(argv)

    from server.model import ModelRunner

    dev = "cuda:0" if a.device == "cuda" else "cpu"
    dtype = torch.float16 if a.device == "cuda" else torch.float32
    single = ModelRunner(a.model, device=dev, dtype=dtype)
    # both paths must run the same dtype, or the speedup and the row
    # agreement compare fp32 with fp16 (the first Kaggle runs did)
    assert single.dtype == dtype and next(single.model.parameters()).dtype == dtype
    prompts = _prompts(single.tokenizer, a.batch)
    ref, ref_tps = _timed(single, prompts, a)
    ref_replays = _replays(single)
    del single
    if a.device == "cuda":
        torch.cuda.empty_cache()

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_rank, args=(r, a, port, q)) for r in range(a.tp)]
    for pr in procs:
        pr.start()
    got = {}
    for _ in range(2 if a.tp > 1 else 1):
        m = q.get(timeout=3600)
        got[m[0]] = m[1:]
    _reap(procs)
    out, tp_tps, tp_replays = got["lead"]
    exact = sum(x == y for x, y in zip(ref, out))
    first = None
    for x, y in zip(ref, out):
        for i, (u, v) in enumerate(zip(x, y)):
            if u != v:
                first = i if first is None else min(first, i)
                break
    res = {
        "env": environment(a),
        "args": vars(a),
        "rows": len(ref),
        "rows_token_exact": exact,
        "first_divergence": first,
        "control_mismatches": got.get("worker", [0])[0],
        "cpu_count": os.cpu_count(),
        "dtype": str(dtype),
        "single_tok_s": _spread(ref_tps),
        "tp_tok_s": _spread(tp_tps),
        "speedup": statistics.fmean(tp_tps) / statistics.fmean(ref_tps),
        "ranges_overlap": min(tp_tps) <= max(ref_tps) and min(ref_tps) <= max(tp_tps),
        "exitcodes": [pr.exitcode for pr in procs],
        # decode steps that replayed a captured graph, per path (0 when
        # eager); a --graphs run whose counts are 0 did not test graphs
        "graph_steps": {"single": ref_replays, "tp": tp_replays},
    }
    name = "tp_check" + (f"_{a.label}" if a.label else "")
    path = os.path.join(os.path.dirname(__file__), "..", "results", f"{name}.json")
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "env"}, indent=1))
    ok = all(c == 0 for c in res["exitcodes"]) and res["control_mismatches"] == 0
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
