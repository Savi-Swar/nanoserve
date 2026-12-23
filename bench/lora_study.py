"""Multi-LoRA throughput cost: 50 adapters in one batch vs the plain model.

Roadmap metric: 50 LoRA adapters hot-swapped with under 5% throughput cost.
Same model, same paged engine path, same prompts, greedy, EOS ignored, every
row decoding --max-tokens. Conditions per run (order rotates between runs):

    base      the plain model, no adapter code in the forward at all
              (LoRABank.detach(): the original nn.Linear modules)
    idle      the bank installed, every row on slot 0 (base model):
              what serving LoRA costs requests that use none
    mixed     --adapters synthetic rank --rank adapters on q/k/v/o loaded;
              row i uses adapter i mod --adapters, so a batch of 32 carries
              32 different adapters
    hotswap   mixed, plus one adapter unloaded and a fresh one loaded every
              --swap-every decode steps while the batch decodes (rows on a
              draining adapter keep it until they finish)

With --kernel-ab three more conditions run in the same rotation, so the
delta kernel (server/kernels/lora_delta.py) is compared with the two-matmul
path inside one process:

    idle_k, mixed_k,     the same, with the bank's decode deltas through the
    hotswap_k            kernel; the file records how many forwards took the
                         Triton kernel and how many its torch reference.
                         Eager, idle_k is idle (no row has an adapter, so
                         neither path runs); under graphs every row runs the
                         adapter math, so idle_k is the base rows' cost on the
                         graphed engine's default path

With --swap-ab (needs --kernel-ab) three more hot-swap arms on the kernel
path run in the same rotation, a 2x2 over where a swap's work happens:

    hotswap_k    (above) load() inline on the decode loop's thread; the
                 bank copies each adapter from pageable memory, blocking
    hotswap_kt   load() on a worker thread, as a server's HTTP thread calls
                 it; the copy as hotswap_k
    hotswap_ka   load() inline; the bank stages into pinned buffers and
                 copies on a side stream (LoRABank(async_copy=True)),
                 committing the slot when the copy's event has completed
    hotswap_kat  both: load() on the worker thread, the copy async

Every timed run records the host time spent in the bank's load() (staging)
and apply_pending() (where the copies are issued) inside its timed window.

With --fixed-ab (needs --swap-ab) four more arms go after the delta kernel's
fixed cost, in the same rotation:

    idle_ks       idle_k with the all-base skip (LoRABank.skip_idle): the
                  graphed state also records each bucket without the adapter
                  math and replays that recording while every row is on
                  slot 0, so an idle batch launches no delta at all
    mixed_kq,     mixed_k, hotswap_k and hotswap_kat with q, k and v's
    hotswap_kq,   deltas in one launch per layer (LoRABank.set_qkv_fused,
    hotswap_katq  server/kernels/lora_delta.py lora_qkv_delta_) instead of
                  three

Each timed run also records the GPU clock over its timed part alone
(gpu_timed: the watch's samples read between the run's start and end), apart
from gpu_during (the whole window, graph capture included).
--only runs a subset of the conditions (base always included).

With --int8-ab (needs --swap-ab) two more arms run the same adapters from a
second bank, LoRABank(quant="int8") (int8 weights, per-rank fp32 scales:
half the bytes a row reads), on the same model in the same process; the two
banks take turns wrapping its projections:

    mixed_k8      mixed_k on the int8 bank
    hotswap_kat8  hotswap_kat on the int8 bank (its loads quantize on the
                  worker thread as they stage)

Every condition's output tokens from its first timed run are written
(tokens), so an int8 arm's rows can be compared with its fp16 arm's, and
each run checks that its rows' tokens equal that first run's
(tokens_stable). An int8 arm must launch the int8 kernel and no other arm
may (refusal, on CUDA).

With --graphs every condition, base included, runs on the state engine
paged_fused_graph serves with (fused attention, CUDA-graph decode bucketed up
to --batch), so the cost is graphed-with-adapters against graphed-plain.
Each run builds a fresh state after its condition has set the model up, so
each captures its own graphs: base records the plain nn.Linear modules, the
others the bank's capturable path. Each condition's row counts the decode
steps that replayed a graph and those that ran the eager fused forward
instead. Off CUDA nothing is captured and every step is the eager fused one
(the count says so). On CUDA a condition that replayed no graph, or had any
timed decode step that did not replay, measured something other than the
graphed path: the file is still written, with "valid": false and the reason,
and the study exits 1. Under graphs the delta launch counts are the kernel
calls Python made (capture, eager steps), not the replays.

Reported: output tokens/s mean and min-max per condition, and each
condition's cost vs base, marked "within noise" when the ranges overlap.

    uv run python -m bench.lora_study --device mps --batch 32 --runs 5
    uv run python -m bench.lora_study --model Qwen/Qwen2.5-0.5B-Instruct \\
        --batch 4 --adapters 6 --runs 1 --max-tokens 16 --label smoke
    uv run python -m bench.lora_study --device cuda --graphs --label t4_graphs

--quality instead measures what int8 adapter weights cost in output
(QUALITY_DOC below).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import torch

from bench.spec_draft_study import PROMPTS, environment, render

CONDITIONS = ("base", "idle", "mixed", "hotswap")
KERNEL_CONDITIONS = ("idle_k", "mixed_k", "hotswap_k")


SWAP_CONDITIONS = ("hotswap_kt", "hotswap_ka", "hotswap_kat")
FIXED_CONDITIONS = ("idle_ks", "mixed_kq", "hotswap_kq", "hotswap_katq")
INT8_CONDITIONS = ("mixed_k8", "hotswap_kat8")
# each int8 arm against the fp16 arm it repeats on the int8 bank
INT8_VS = {"mixed_k8": "mixed_k", "hotswap_kat8": "hotswap_kat"}


def conditions(
    kernel_ab: bool,
    swap_ab: bool = False,
    fixed_ab: bool = False,
    int8_ab: bool = False,
) -> tuple[str, ...]:
    out = CONDITIONS + (KERNEL_CONDITIONS if kernel_ab else ())
    out += SWAP_CONDITIONS if swap_ab else ()
    out += FIXED_CONDITIONS if fixed_ab else ()
    return out + (INT8_CONDITIONS if int8_ab else ())


def only(conds: tuple[str, ...], names: str | None) -> tuple[str, ...]:
    """conds restricted to the comma-separated names (base kept first, as
    every cost is against it), in conds' order. Unknown names raise."""
    if not names:
        return conds
    want = {n.strip() for n in names.split(",") if n.strip()}
    unknown = want - set(conds)
    if unknown:
        raise ValueError(f"--only: not a condition of this run: {sorted(unknown)}")
    return tuple(c for c in conds if c == "base" or c in want)


def arm(cond: str) -> tuple[str, bool, bool, bool]:
    """(condition, kernel path, async copy, load() on a worker thread)."""
    name, _, suf = cond.partition("_")
    return name, "k" in suf, "a" in suf, "t" in suf


def int8(cond: str) -> bool:
    """Does the condition run on the int8 bank?"""
    return "8" in cond.partition("_")[2]


def levers(cond: str) -> tuple[bool, bool]:
    """(q/k/v deltas in one launch, all-base skip) for a condition."""
    suf = cond.partition("_")[2]
    return "q" in suf, "s" in suf


# host seconds inside the bank's load() and apply_pending() during the last
# run_once's timed window (load() on the worker thread too, for a _t arm)
LAST_HOST: dict = {}
# every row's output tokens from the last run_once, in prompt order
LAST_TOKENS: list = []


def _swap(bank, k: int, pool) -> None:
    """Hot swap number k: out with a loaded adapter, in with a fresh one.
    The victim is picked here, so on a worker thread the swaps keep the
    inline order."""
    live = bank.names()
    bank.unload(live[k % len(live)])
    bank.load(f"hot{k}", pool[k % len(pool)])


# each kernel condition against the condition it replaces
KERNEL_VS = {"idle_k": "idle", "mixed_k": "mixed", "hotswap_k": "hotswap"}


def ranges_overlap(a: list[float], b: list[float]) -> bool:
    return not (min(a) > max(b) or max(a) < min(b))


def kernel_vs_matmul(tps: dict[str, list[float]]) -> dict[str, dict]:
    """For each kernel condition run: its throughput change against the
    two-matmul condition it replaces, and whether the run ranges overlap
    (then the change is within noise)."""
    out = {}
    for k, m in KERNEL_VS.items():
        if k in tps and m in tps:
            out[k] = {
                "vs": m,
                "change": statistics.mean(tps[k]) / statistics.mean(tps[m]) - 1.0,
                "within_noise": ranges_overlap(tps[k], tps[m]),
            }
    return out


def condition_rows(tps: dict[str, list[float]], launches: dict) -> dict[str, dict]:
    """The result file's row per condition: runs, spread, cost against base
    (and whether it is within the base runs' range), delta launches, and for
    a kernel condition its change against the two-matmul one (vs_matmul)."""
    base = tps["base"]
    rows = {}
    for c, v in tps.items():
        rows[c] = {
            "delta_launches": launches[c],
            "tok_s": v,
            "mean": statistics.mean(v),
            "min": min(v),
            "max": max(v),
            "cost_vs_base": 1.0 - statistics.mean(v) / statistics.mean(base),
            "within_noise": c != "base" and ranges_overlap(v, base),
        }
    for c, r in kernel_vs_matmul(tps).items():
        rows[c]["vs_matmul"] = r
    return rows


def token_agreement(want: list[list[int]], got: list[list[int]]) -> dict:
    """Rows of got whose tokens equal want's, and per row the index of the
    first token that differs (its length when none does)."""
    first = []
    for w, g in zip(want, got, strict=True):
        n = next((i for i, (x, y) in enumerate(zip(w, g)) if x != y), None)
        first.append(min(len(w), len(g)) if n is None else n)
    same = sum(w == g for w, g in zip(want, got))
    return {"rows": len(want), "identical": same, "first_diff": first}


def rotation(conds: tuple[str, ...], run: int) -> tuple[str, ...]:
    """Run `run`'s order: the list rotated by one more each run, so every
    condition takes every position."""
    k = run % len(conds)
    return conds[k:] + conds[:k]


def state_kwargs(a) -> dict:
    """PagedBatchState arguments past the pool size. Without --graphs, none:
    the eager gather state. With it, what GraphPagedEngine (server/engine.py)
    passes: the fused path, graphs bucketed up to the batch, and the graphed
    prefill on (with adapters the prefill stays eager; at batch 32 the
    prompts are past its token cap either way)."""
    if not a.graphs:
        return {}
    from server.engine import graph_buckets_for

    return {
        "fused": True,
        "graphs": True,
        "graph_buckets": graph_buckets_for(a.batch),
        "graph_prefill_default": True,
    }


def run_once(runner, bank, cond, prompts, a, pool):
    """One condition's batch decoded to the end. Returns tokens/s, hot swaps,
    and decode steps {"graph": replayed a graph, "eager": ran the eager
    forward}. The prefill runs in state.add, before the loop, and is in
    neither count."""
    from server.paged_exec import PagedBatchState
    from server.request import Request, SamplingParams

    qkv, bank.skip_idle = levers(cond)
    cond, bank.kernel, bank.async_copy, thread = arm(cond)
    if cond == "base":
        bank.set_qkv_fused(False)
        bank.detach()
        runner.lora = None
    else:
        bank.attach()
        bank.set_qkv_fused(qkv)
        runner.lora = bank
    names = sorted(bank.slots)
    reqs = []
    for i, p in enumerate(prompts):
        r = Request(
            i,
            "",
            SamplingParams(max_tokens=a.max_tokens, temperature=0.0, ignore_eos=True),
            prompt_ids=list(p),
        )
        if cond in ("mixed", "hotswap"):
            r.adapter = names[i % len(names)]
        reqs.append(r)
    per_seq = (max(map(len, prompts)) + a.max_tokens) // 16 + 2
    # built after the modules and bank.kernel are set for this condition:
    # with graphs it captures here, so its recording is this condition's
    # forward, and it dies with this call, so no other condition replays it.
    # The bank's slot tensor (make_static) is allocated once at the largest
    # bucket and only written in place; detach() leaves it alone.
    state = PagedBatchState(
        runner, num_blocks=per_seq * len(prompts) + 8, **state_kwargs(a)
    )
    g = state._graphed
    alt0 = getattr(g, "alt_steps", 0)
    swaps = 0
    host = {"load_s": 0.0, "loads": 0, "apply_s": 0.0, "applies": 0}
    real_load, real_apply = bank.load, bank.apply_pending

    def timed(fn, key, count):
        def call(*x, **k):
            t = time.perf_counter()
            try:
                return fn(*x, **k)
            finally:
                host[key] += time.perf_counter() - t
                host[count] += 1

        return call

    bank.load, bank.apply_pending = (
        timed(real_load, "load_s", "loads"),
        timed(real_apply, "apply_s", "applies"),
    )
    worker = ThreadPoolExecutor(1) if thread else None
    jobs = []
    runner.sync()
    t0 = time.perf_counter()
    state.add(reqs)
    step = 0
    steps = {"graph": 0, "eager": 0, "alt": 0}
    while state.size:
        # each step() is one decode forward: it replayed if it moved the
        # state's counter, so anything else that moves it is not counted here
        replayed = state.graph_steps
        done = sorted(state.step())
        replayed = state.graph_steps - replayed
        assert replayed in (0, 1), replayed
        steps["graph" if replayed else "eager"] += 1
        if done:
            state.evict(done)
        step += 1
        if cond == "hotswap" and step % a.swap_every == 0:
            if worker is not None:
                jobs.append(worker.submit(_swap, bank, swaps, pool))
            else:
                _swap(bank, swaps, pool)
            swaps += 1
    for j in jobs:  # every load the run asked for is done inside the window
        j.result()
    runner.sync()
    t1 = time.perf_counter()
    wall = t1 - t0
    # replays of the all-base recording (a subset of steps["graph"])
    steps["alt"] = getattr(g, "alt_steps", 0) - alt0
    bank.load, bank.apply_pending = real_load, real_apply
    LAST_HOST.clear()
    LAST_HOST.update(
        host,
        load_thread=thread,
        async_copy=bank.async_copy,
        qkv_layers=len(bank._qkv),
        t0=t0,
        t1=t1,
    )
    if worker is not None:
        worker.shutdown()
    if cond == "hotswap":
        # put the original 50 back for the next run
        bank.drain()
        for n in list(bank.slots):
            if n.startswith("hot"):
                bank.unload(n)
        bank.drain()
        for k in range(a.adapters):
            if f"a{k}" not in bank.slots:
                bank.load(f"a{k}", pool[k])
        bank.drain()
    bank.async_copy = False
    bank.skip_idle = False
    LAST_TOKENS[:] = [list(r.output_tokens) for r in reqs]
    toks = sum(len(r.output_tokens) for r in reqs)
    return toks / wall, swaps, steps


def refusal(
    steps: dict[str, dict], captured: bool, launches: dict | None = None
) -> str | None:
    """Why a --graphs result is not the graphed path, or None. Only when the
    state captured: off CUDA every step is eager by design. A condition that
    replayed no graph measured the eager fused step instead, and one with
    eager decode steps measured a mix, so its cost is not graphed-vs-graphed."""
    if not captured:
        return None
    why = []
    none = [c for c, v in steps.items() if v["graph"] == 0]
    if none:
        why.append("replayed no graph: " + ", ".join(none))
    some = [f"{c} {v['eager']}" for c, v in steps.items() if v["eager"]]
    if some:
        why.append("timed decode steps that did not replay: " + ", ".join(some))
    # the all-base recording: every replay of a skip arm, none of any other
    short = [
        f"{c} {v.get('alt', 0)} of {v['graph']}"
        for c, v in steps.items()
        if levers(c)[1] and v.get("alt", 0) != v["graph"]
    ]
    if short:
        why.append(
            "skip arm replays not on the all-base recording: " + ", ".join(short)
        )
    stray = [
        f"{c} {v['alt']}"
        for c, v in steps.items()
        if not levers(c)[1] and v.get("alt", 0)
    ]
    if stray:
        why.append("all-base replays in an arm without the skip: " + ", ".join(stray))
    # the int8 arms launch the int8 kernel and only it; no other arm does
    for c, n in (launches or {}).items():
        if int8(c) and (n.get("int8", 0) == 0 or n["int8"] != n["kernel"]):
            why.append(
                f"{c} did not launch only the int8 kernel "
                f"({n.get('int8', 0)} of {n['kernel']}, {n['reference']} reference)"
            )
        elif not int8(c) and n.get("int8", 0):
            why.append(f"{c} launched the int8 kernel {n['int8']} times")
    return "; ".join(why) or None


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--device", default=None)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--adapters", type=int, default=50)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--swap-every", type=int, default=8)
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument(
        "--kernel-ab",
        action="store_true",
        help="also run idle, mixed and hotswap with the delta kernel",
    )
    p.add_argument(
        "--swap-ab",
        action="store_true",
        help="also run the hot-swap arms hotswap_kt, hotswap_ka, hotswap_kat",
    )
    p.add_argument(
        "--fixed-ab",
        action="store_true",
        help="also run idle_ks, mixed_kq, hotswap_kq, hotswap_katq",
    )
    p.add_argument(
        "--int8-ab",
        action="store_true",
        help="also run mixed_k8 and hotswap_kat8 on an int8 bank",
    )
    p.add_argument("--only", default=None, help="comma-separated conditions")
    p.add_argument(
        "--graphs",
        action="store_true",
        help="every condition on the paged_fused_graph state (CUDA graphs)",
    )
    p.add_argument("--label", default=None)
    p.add_argument("--out", default=None, help="result path (default results/)")
    a = p.parse_args(argv)
    if a.swap_ab and not a.kernel_ab:
        p.error("--swap-ab compares against hotswap_k: it needs --kernel-ab")
    if a.fixed_ab and not a.swap_ab:
        p.error("--fixed-ab compares against hotswap_kat: it needs --swap-ab")
    if a.int8_ab and not a.swap_ab:
        p.error("--int8-ab compares against hotswap_kat: it needs --swap-ab")
    return a


QUALITY_DOC = """What int8 adapter weights cost in output: each adapter's next-token
logits from the fp16 bank against the same adapter from the int8 bank
(LoRABank(quant="int8")), teacher-forced over one fixed text.

The adapters are the study's (bench/lora_study.py: rank --rank on q/k/v/o,
alpha 2 x rank, seed k, std 0.02). For every adapter, one row per adapter
in chunks of --chunk, the model reads the same --tokens tokens three ways:
the plain model, the fp16 bank and the int8 bank. Per adapter and pooled:

    top1_int8      share of positions where int8's argmax equals fp16's
    top1_adapter   share where fp16's argmax equals the plain model's: how
                   much the adapter itself moves the output, the scale
                   top1_int8 is read against
    kl_int8        mean KL(fp16 || int8) over positions, in nats
    kl_adapter     mean KL(fp16 || plain)
    max_logit_diff the largest |fp16 - int8| logit

The forward is the prefill path (the bank's gather, int8 dequantized to the
model's dtype), not the decode kernel; the kernel's arithmetic against the
same dequantized weights is tests/test_lora_int8.py's.

    python -m bench.lora_study --quality --device cuda --label t4
"""


def quality_text(runner, n: int) -> list[int]:
    """The first n tokens of the study's prompts, joined: held-out text no
    adapter was fitted to (the adapters are random)."""
    from bench.spec_draft_study import PROMPTS

    flat = " ".join(p for g in PROMPTS.values() for p in g)
    ids = list(runner.encode(flat))
    while len(ids) < n:
        ids += ids
    return ids[:n]


def pool_quality(rows: list[dict]) -> dict:
    """The quality run's pooled figures over its adapters: means of top-1
    and KL, the largest logit difference, the lowest int8 top-1."""
    pooled = {
        k: statistics.fmean(r[k] for r in rows)
        for k in ("top1_int8", "top1_adapter", "kl_int8", "kl_adapter")
    }
    pooled["max_logit_diff"] = max(r["max_logit_diff"] for r in rows)
    pooled["min_top1_int8"] = min(r["top1_int8"] for r in rows)
    return pooled


def logit_compare(ref: torch.Tensor, got: torch.Tensor) -> dict:
    """ref, got: [rows, T, V] logits. Per row: top-1 agreement, mean KL(ref
    || got) and the largest |ref - got|."""
    ref, got = ref.float(), got.float()
    lr, lg = ref.log_softmax(-1), got.log_softmax(-1)
    kl = (lr.exp() * (lr - lg)).sum(-1).mean(-1)  # [rows]
    top1 = (ref.argmax(-1) == got.argmax(-1)).float().mean(-1)
    diff = (ref - got).abs().amax(dim=(1, 2))
    return {"top1": top1.tolist(), "kl": kl.tolist(), "max_diff": diff.tolist()}


def quality(runner, a) -> dict:
    from server.lora import LoRABank, random_adapter

    model = runner.model
    pool = [
        random_adapter(model, r=a.rank, alpha=2.0 * a.rank, seed=k, std=a.std)
        for k in range(a.adapters)
    ]
    banks = {}
    for q in (None, "int8"):
        b = LoRABank(
            model, max_adapters=a.adapters, max_rank=a.rank, kernel=False, quant=q
        )
        for k in range(a.adapters):
            b.load(f"a{k}", pool[k])
        # drain, not apply_pending: on CUDA the first loads copy async
        # and land in slots only once their copy completes
        b.drain()
        b.detach()
        banks[q] = b
    ids = torch.tensor(quality_text(runner, a.tokens), device=runner.device)
    rows = []
    with torch.no_grad():
        for lo in range(0, a.adapters, a.chunk):
            names = [f"a{k}" for k in range(lo, min(lo + a.chunk, a.adapters))]
            x = ids.expand(len(names), -1)
            plain = model(input_ids=x, use_cache=False).logits
            out = {}
            for q, b in banks.items():
                b.attach()
                runner.lora = b
                b.set_rows([b.slots[n] for n in names])
                out[q] = model(input_ids=x, use_cache=False).logits
                b.set_rows([0] * len(names))
                b.detach()
                runner.lora = None
            i8 = logit_compare(out[None], out["int8"])
            ad = logit_compare(out[None], plain)
            for j, n in enumerate(names):
                rows.append(
                    {
                        "adapter": n,
                        "top1_int8": i8["top1"][j],
                        "top1_adapter": ad["top1"][j],
                        "kl_int8": i8["kl"][j],
                        "kl_adapter": ad["kl"][j],
                        "max_logit_diff": i8["max_diff"][j],
                    }
                )
            del plain, out
    pooled = pool_quality(rows)
    pooled["slot_bytes"] = {
        "fp": banks[None].slot_bytes(),
        "int8": banks["int8"].slot_bytes(),
    }
    return {"pooled": pooled, "adapters": rows}


def quality_main(argv=None) -> int:
    p = argparse.ArgumentParser(description=QUALITY_DOC.splitlines()[0])
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--device", default=None)
    p.add_argument("--adapters", type=int, default=50)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--tokens", type=int, default=256)
    p.add_argument("--std", type=float, default=0.02, help="the study's adapters")
    p.add_argument("--chunk", type=int, default=5)
    p.add_argument("--label", default=None)
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    from bench.spec_draft_study import environment
    from server.model import ModelRunner

    runner = ModelRunner(a.model, device=a.device)
    res = quality(runner, a)
    env = environment(a)
    env.update(
        model=a.model,
        device=str(runner.device),
        dtype=str(runner.dtype),
        torch=torch.__version__,
    )
    out = {"env": env, "args": vars(a), **res}
    name = "lora_int8_quality" + (f"_{a.label}" if a.label else "")
    path = a.out or os.path.join(
        os.path.dirname(__file__), "..", "results", f"{name}.json"
    )
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    pooled = res["pooled"]
    print(
        f"{a.adapters} adapters, {a.tokens} tokens: top-1 int8 vs fp16 "
        f"{pooled['top1_int8']:.4f} (min {pooled['min_top1_int8']:.4f}), "
        f"fp16 adapter vs plain {pooled['top1_adapter']:.4f}; KL int8 "
        f"{pooled['kl_int8']:.2e}, adapter {pooled['kl_adapter']:.2e}"
    )
    print(f"wrote {os.path.normpath(path)}")
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--quality" in argv:
        argv.remove("--quality")
        return quality_main(argv)
    a = parse_args(argv)
    from server.lora import LoRABank, random_adapter
    from server.model import ModelRunner

    runner = ModelRunner(a.model, device=a.device)
    # a hot-swapped-out adapter keeps its slot until its rows finish, so the
    # bank needs one spare slot per swap in a run
    spare = a.max_tokens // a.swap_every + 2
    bank = LoRABank(
        runner.model, max_adapters=a.adapters + spare, max_rank=a.rank, kernel=False
    )
    conds = only(conditions(a.kernel_ab, a.swap_ab, a.fixed_ab, a.int8_ab), a.only)
    pool = [
        random_adapter(runner.model, r=a.rank, alpha=2.0 * a.rank, seed=k, std=0.02)
        for k in range(a.adapters)
    ]
    for k in range(a.adapters):
        bank.load(f"a{k}", pool[k])
    # every load landed in its slot (on CUDA the first ones copy async)
    bank.drain()
    banks = {False: bank}
    if any(int8(c) for c in conds):
        # the int8 bank wraps the plain projections: built while the fp16
        # bank is off the model, then the fp16 bank goes back on. Each
        # condition attaches the bank it runs (run_once)
        bank.detach()
        banks[True] = LoRABank(
            runner.model,
            max_adapters=a.adapters + spare,
            max_rank=a.rank,
            kernel=False,
            quant="int8",
        )
        for k in range(a.adapters):
            banks[True].load(f"a{k}", pool[k])
        banks[True].drain()
        banks[True].detach()
        bank.attach()
    from server.kernels import fused_rope_attention as fra

    if a.graphs:
        # the fused state reads the pool through the nanoserve attention,
        # switched and warmed as FusedPagedEngine does. The fused rope launch
        # is the engine's choice with adapters loaded (off unless
        # NANOSERVE_FUSED_ATTN turns it on; the bank is set on the runner
        # first, as the service does), and the same for every condition, so
        # base differs from the others only by the adapters
        runner.lora = bank
        from server.kernels.paged_attention_triton import (
            use_triton_attention,
            warm_decode_kernels,
        )

        use_triton_attention(
            runner.model, fused_rope=fra.FUSED_ATTN or fra.engine_default(runner)
        )
        warm_decode_kernels(runner.model, block_size=16)
    tok = runner.tokenizer
    flat = [p for g in PROMPTS.values() for p in g]
    prompts = [render(tok, flat[i % len(flat)]) for i in range(a.batch)]
    env = environment(a)
    env.update(
        model=a.model,
        device=str(runner.device),
        dtype=str(runner.dtype),
        torch=torch.__version__,
        lora_params_per_adapter=sum(
            A.numel() + B.numel() for A, B in pool[0]["weights"].values()
        ),
        graphs=a.graphs,
    )
    if a.graphs:
        from server.paged_exec import _graphs_on

        env["graph_buckets"] = state_kwargs(a)["graph_buckets"]
        # False off CUDA: the state captures nothing and steps eagerly
        env["graphs_captured"] = _graphs_on(runner)
        env["fused_attn"] = fra.served_flag(runner.model)

    env["slot_bytes"] = {
        ("int8" if q else "fp"): b.slot_bytes() for q, b in banks.items()
    }

    small = argparse.Namespace(**{**vars(a), "max_tokens": 4})
    for cond in conds:  # warm every condition (MPS graph caches, Triton JIT)
        run_once(runner, banks[int8(cond)], cond, prompts[:2], small, pool)
    for q, b in banks.items():
        if not any(arm(c)[2] and int8(c) == q for c in conds):
            continue
        # the warmups swap nothing (4 tokens < --swap-every): fill the bank's
        # pinned pool once here, so no timed run pays for pinned allocation
        b.async_copy = True
        b.load("warm", pool[0])
        b.drain()
        b.unload("warm")
        b.drain()
        b.async_copy = False

    from bench.compare import GpuWatch, foreign_processes
    from bench.quiet import gate
    from server.kernels import lora_delta

    tps = {c: [] for c in conds}
    launches = {
        c: {"kernel": 0, "reference": 0, "qkv": 0, "qkv_reference": 0, "int8": 0}
        for c in conds
    }
    tokens: dict[str, list] = {}
    stable = {c: True for c in conds}
    steps = {c: {"graph": 0, "eager": 0, "alt": 0} for c in conds}
    attn = {}
    gates = []
    swaps = 0
    for run in range(a.runs):
        for cond in rotation(conds, run):
            gates.append({"run": run, "cond": cond, **gate(f"run {run} {cond}")})
            before = (
                lora_delta.KERNEL_CALLS,
                lora_delta.REFERENCE_CALLS,
                lora_delta.QKV_CALLS,
                lora_delta.QKV_REFERENCE_CALLS,
                lora_delta.INT8_CALLS,
            )
            # the GPU's clock while it ran (None without nvidia-smi); the
            # samples include the state's graph capture before the timed loop
            with GpuWatch() as watch:
                t, s, n = run_once(runner, banks[int8(cond)], cond, prompts, a, pool)
            if cond not in tokens:
                tokens[cond] = [list(r) for r in LAST_TOKENS]
            elif LAST_TOKENS != tokens[cond]:
                stable[cond] = False
            gates[-1]["gpu_during"] = watch.summary()
            # the clock over the timed part alone (no capture, no restore)
            gates[-1]["gpu_timed"] = watch.summary_between(
                LAST_HOST["t0"], LAST_HOST["t1"]
            )
            gates[-1]["swap_host"] = {
                k: v for k, v in LAST_HOST.items() if k not in ("t0", "t1")
            }
            for k in n:
                steps[cond][k] += n[k]
            # what the model ran with, read off its attention modules: the
            # served kernel ("0": none) and whether the fused rope launch is
            # installed. Set once before the runs, so every run of a condition
            # reads the same
            attn[cond] = {
                "fused_attn": fra.served_flag(runner.model),
                "fused_rope": fra.installed(runner.model),
            }
            launches[cond]["kernel"] += lora_delta.KERNEL_CALLS - before[0]
            launches[cond]["reference"] += lora_delta.REFERENCE_CALLS - before[1]
            launches[cond]["qkv"] += lora_delta.QKV_CALLS - before[2]
            launches[cond]["qkv_reference"] += (
                lora_delta.QKV_REFERENCE_CALLS - before[3]
            )
            launches[cond]["int8"] += lora_delta.INT8_CALLS - before[4]
            tps[cond].append(t)
            swaps = max(swaps, s)
        print(f"run {run}: " + "  ".join(f"{c} {tps[c][-1]:.1f}" for c in conds))

    env["row_gates"] = gates
    env["load_avg_end"] = os.getloadavg()
    env["foreign_cpu_end"], env["foreign_mem_end"] = foreign_processes()
    rows = condition_rows(tps, launches)
    for c in rows:
        rows[c]["decode_steps"] = steps[c]
        rows[c].update(attn[c])
    ab = {c: r["vs_matmul"] for c, r in rows.items() if "vs_matmul" in r}
    env["lora_kernel_cfg"] = bank.cfg
    env["lora_qkv_cfg"] = bank.qkv_cfg
    why = refusal(steps, a.graphs and env["graphs_captured"], launches)
    out = {
        "valid": why is None,
        "invalid_reason": why,
        "env": env,
        "args": vars(a),
        "swaps_per_run": swaps,
        "conditions": rows,
        "tokens": tokens,
        "tokens_stable": stable,
        "int8_vs_fp16": {
            c: token_agreement(tokens[f], tokens[c])
            for c, f in INT8_VS.items()
            if c in tokens and f in tokens
        },
    }
    name = "lora_study" + (f"_{a.label}" if a.label else "")
    path = a.out or os.path.join(
        os.path.dirname(__file__), "..", "results", f"{name}.json"
    )
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print()
    print(
        f"B={a.batch}, {a.adapters} adapters rank {a.rank}, {swaps} hot swaps per run"
    )
    print("| condition | tok/s mean (min–max) | cost vs base |")
    print("|---|---|---|")
    for c, r in rows.items():
        cost = "baseline" if c == "base" else f"{100 * r['cost_vs_base']:.1f}%"
        if r["within_noise"]:
            cost += " (within noise)"
        print(f"| {c} | {r['mean']:.1f} ({r['min']:.1f}–{r['max']:.1f}) | {cost} |")
    for c, r in ab.items():
        note = " (within noise)" if r["within_noise"] else ""
        print(f"{c} vs {r['vs']}: {100 * r['change']:+.1f}% tok/s{note}")
    if a.graphs:
        print(
            "decode steps graph/eager: "
            + "  ".join(f"{c} {v['graph']}/{v['eager']}" for c, v in steps.items())
        )
        if not env["graphs_captured"]:
            print("no step replayed a graph: off CUDA nothing is captured")
    print(f"\nwrote {os.path.normpath(path)}")
    if why:
        print(f"INVALID: {why}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
