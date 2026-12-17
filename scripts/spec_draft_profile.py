"""Profile draft-model speculative decoding: where a round's time goes and
how acceptance falls with draft position.

Target and draft as in bench/spec_draft_study.py (Qwen2.5-1.5B-Instruct
drafted by Qwen2.5-0.5B-Instruct, batch 1, greedy, the same three prompt
groups, EOS ignored). Three measurements, written to one JSON for
bench/spec_draft_profile_summary.py:

    costs    per-forward times on one context: the target's one-token step,
             its verify forward of n tokens (n = 1 .. longest draft + 1), the
             draft model's one-token step and its catch-up forward of n
             tokens. Median of --reps after two warm-up repetitions.
    served   the policy the README row measured (adaptive draft length up to
             --k) against plain decoding, --runs runs in alternating order,
             with every round's draft, verify and total time and how many
             drafted tokens it accepted.
    fixed    one run per fixed draft length in --fixed, between two plain
             runs: the survival curve at the longest, and a check of the
             summary's model at the others.

Every clock read follows a call that waits for the device (int(argmax),
.tolist()), so the per-forward times are not queue times.

    uv run python scripts/spec_draft_profile.py --device cuda --out results/x
    uv run python scripts/spec_draft_profile.py --target Qwen/Qwen2.5-0.5B \\
        --draft Qwen/Qwen2.5-0.5B --device cpu --runs 1 --max-tokens 16 \\
        --fixed 2,4 --reps 3 --out /tmp/smoke
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import statistics
import subprocess
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

WARM = 2  # repetitions dropped before the timed ones
CATCHUP = 4  # longest catch-up forward timed


def run_engine(eng, prompts: list[list[int]], max_tokens: int, sync) -> dict:
    """Serve the prompts one after another. tok_s is over the whole wall time
    (prefill included, the README row's definition); step_s is seconds per
    token after each request's first."""
    from server.request import Request, SamplingParams

    outs, toks, decode_s, decode_toks = [], 0, 0.0, 0
    sync()
    t0 = time.perf_counter()
    for i, ids in enumerate(prompts):
        r = Request(
            i,
            "",
            SamplingParams(max_tokens=max_tokens, temperature=0.0, ignore_eos=True),
            prompt_ids=list(ids),
        )
        r.status = "queued"
        eng._process(r)
        outs.append(list(r.output_tokens))
        toks += len(r.output_tokens)
        decode_s += r.finish_time - r.first_token_time
        decode_toks += len(r.output_tokens) - 1
    sync()
    return {
        "outs": outs,
        "tok_s": toks / (time.perf_counter() - t0),
        "step_s": decode_s / decode_toks,
    }


def exact_rows(a: list[list[int]], b: list[list[int]]) -> int:
    return sum(x == y for x, y in zip(a, b))


def stat(xs: list[float]) -> dict:
    q = statistics.quantiles(xs, n=10) if len(xs) >= 2 else [xs[0]] * 9
    return {
        "median": 1e3 * statistics.median(xs),
        "p10": 1e3 * q[0],
        "p90": 1e3 * q[8],
        "n": len(xs),
    }


def graph_costs(g, ids: list[int], reps: int, warm: int) -> dict:
    """The graphed drafter's forwards on the same context: one replay per
    token, so a catch-up of n tokens is n replays; with merge_catchup, also
    the two-token catch-up as one step."""
    g.budget = warm + CATCHUP + 8
    g.start(ids)
    context = list(ids) + [ids[-1]]
    context += g.propose(context, warm)
    base = len(context) - 1

    def many(n):
        out = []
        for _ in range(WARM + reps):
            g.commit(base)
            t0 = time.perf_counter()
            x = None
            for t in context[-1:] * n:
                x = g._feed(t)
            int(x)
            out.append(time.perf_counter() - t0)
            g.cur = base + n  # what _feed wrote; the next commit drops it
        return out[WARM:]

    def merged():
        out = []
        for _ in range(WARM + reps):
            g.commit(base)
            t0 = time.perf_counter()
            int(g._feed_two(context[-1:] * 2))
            out.append(time.perf_counter() - t0)
            g.cur = base + 2
        return out[WARM:]

    costs = {
        "draft_step_ms": stat(many(1)),
        "draft_catchup_ms": {str(n): stat(many(n)) for n in range(1, CATCHUP + 1)},
    }
    if getattr(g, "merge", False):
        # the two catch-up tokens as one step (GraphedDrafter(merge_catchup))
        costs["draft_merged2_ms"] = stat(merged())
    return costs


def graph_plain(g, prompts: list[list[int]], max_tokens: int, sync) -> dict:
    """Plain greedy decoding of the target through the graphed step, one
    replay per token: the fastest plain decode this repository has at batch
    1. Seconds per token after each request's first, and the tokens."""
    outs, decode_s, toks = [], 0.0, 0
    g.acquire()  # the target's eager forwards run on its own attention
    try:
        for ids in prompts:
            g.budget = max_tokens + 8
            g.start(ids)
            first = g.st.reqs[0].output_tokens[0]  # the state's own first token
            sync()
            t0 = time.perf_counter()
            rest = g.propose(list(ids) + [first], max_tokens - 1)
            decode_s += time.perf_counter() - t0
            toks += len(rest)
            outs.append([first] + rest)
    finally:
        g.release()
    return {"outs": outs, "step_s": decode_s / toks, "feeds": g.feeds}


def verify_costs(v, ids: list[int], max_n: int, reps: int, warm: int) -> dict:
    """The graphed verify on the same context: `warm` greedy tokens fed one
    step at a time, then n tokens verified in one step and dropped again."""
    v.budget = warm + max_n + 8
    v.acquire()
    try:
        toks = [v.start(ids)]
        for _ in range(warm + max_n):
            toks.append(v.verify([toks[-1]])[0])
        base = len(ids) + warm
        v.commit(base)
        ahead = toks[warm:]

        def many(n):
            out = []
            for _ in range(WARM + reps):
                t0 = time.perf_counter()
                v.verify(ahead[:n])  # its argmax waits for the device
                out.append(time.perf_counter() - t0)
                v.commit(base)
            return out[WARM:]

        return {"verify_ms": {str(n): stat(many(n)) for n in range(1, max_n + 1)}}
    finally:
        v.release()


def measure_costs(target, draft, ids: list[int], max_n: int, reps: int, warm: int):
    """Per-forward seconds on one context: `ids` plus `warm` greedy tokens."""

    def clock(fn):
        t0 = time.perf_counter()
        fn()
        return time.perf_counter() - t0

    def setup(m):
        logits, cache, cur = m.prefill(ids)
        toks = [int(logits.argmax(-1))]
        for _ in range(warm + max(max_n, CATCHUP)):
            logits, cache, cur = m.decode(toks[-1], cache, cur)
            toks.append(int(logits.argmax(-1)))
        # keep the cache at the context; toks[warm + 1:] are what follows it
        base = len(ids) + warm
        m.crop_cache(cache, base)
        return cache, base, toks[warm:]

    def many(m, cache, base, toks, n):
        def go():
            logits, _, _ = m.decode_many(toks[:n], cache, base)
            logits.argmax(-1).tolist()

        out = []
        for _ in range(WARM + reps):
            out.append(clock(go))
            m.crop_cache(cache, base)
        return out[WARM:]

    def step(m, cache, base, toks):
        def go():
            logits, _, _ = m.decode(toks[0], cache, base)
            int(logits.argmax(-1))

        out = []
        for _ in range(WARM + reps):
            out.append(clock(go))
            m.crop_cache(cache, base)
        return out[WARM:]

    tc, tb, tt = setup(target)
    dc, db, dt = setup(draft)
    return {
        "context_len": tb,
        "reps": reps,
        "plain_step_ms": stat(step(target, tc, tb, tt)),
        "verify_ms": {
            str(n): stat(many(target, tc, tb, tt, n)) for n in range(1, max_n + 1)
        },
        "draft_step_ms": stat(step(draft, dc, db, dt)),
        "draft_catchup_ms": {
            str(n): stat(many(draft, dc, db, dt, n)) for n in range(1, CATCHUP + 1)
        },
    }


def gpu_name() -> str | None:
    try:
        return (
            subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
            )
            .strip()
            .splitlines()[0]
        )
    except (OSError, subprocess.CalledProcessError, IndexError):
        return None


def compact(rounds: list[dict]) -> list[list]:
    """One row per round for the raw file: drafted, accepted, then draft,
    verify and round milliseconds, catch-up tokens and milliseconds."""
    return [
        [
            r["drafted"],
            r["accepted"],
            round(1e3 * r["draft_s"], 3),
            round(1e3 * r["verify_s"], 3),
            round(1e3 * r["round_s"], 3),
            r.get("catchup_tokens"),
            round(1e3 * r["catchup_s"], 3) if "catchup_s" in r else None,
        ]
        for r in rounds
    ]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--target", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--draft", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--device", default=None)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--k", type=int, default=6, help="served policy's longest draft")
    p.add_argument("--fixed", default="1,2,3,4,6,8,12", help="fixed draft lengths")
    p.add_argument("--reps", type=int, default=30)
    p.add_argument("--groups", nargs="+", default=None)
    p.add_argument(
        "--draft-graph",
        action="store_true",
        help="step the draft model through the CUDA-graphed decode path",
    )
    p.add_argument(
        "--draft-compile",
        action="store_true",
        help="with --draft-graph: torch.compile'd layers inside the recording",
    )
    p.add_argument(
        "--merge-catchup",
        action="store_true",
        help="with --draft-graph: the drafter's two catch-up tokens after a "
        "fully accepted round in one step",
    )
    p.add_argument(
        "--verify-graph",
        action="store_true",
        help="verify each round through the target's CUDA-graphed decode step",
    )
    p.add_argument(
        "--verify-compile",
        action="store_true",
        help="with --verify-graph: torch.compile'd layers inside the recording",
    )
    p.add_argument(
        "--plain-graph",
        action="store_true",
        help="also time plain greedy decoding of the target through the graphed step",
    )
    p.add_argument(
        "--plain-compile",
        action="store_true",
        help="with --plain-graph: torch.compile'd layers inside the recording",
    )
    p.add_argument(
        "--pair-graphed",
        action="store_true",
        help="with --plain-graph: each served run also times the graphed plain "
        "decode, next to the speculative one",
    )
    p.add_argument("--out", required=True, help="directory for the two JSON files")
    a = p.parse_args(argv)
    if (a.pair_graphed or a.plain_compile) and not a.plain_graph:
        p.error("--pair-graphed and --plain-compile need --plain-graph")
    return a


def main(argv=None) -> int:
    a = parse_args(argv)
    from bench.provenance import git_state
    from bench.spec_draft_profile_summary import aggregate
    from bench.spec_draft_study import PROMPTS, render
    from server.engine import NaiveEngine
    from server.model import ModelRunner
    from server.spec_draft import DraftSpecEngine, GraphedDrafter, GraphedVerifier

    fixed = sorted({int(k) for k in a.fixed.split(",")})
    groups = a.groups or list(PROMPTS)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    env = {
        "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu": gpu_name(),
        "load_avg": os.getloadavg(),
        # seconds east of UTC: nvidia-smi stamps its samples in local time
        "utc_offset_s": time.localtime().tm_gmtoff,
        **git_state(),
    }
    print("environment:", json.dumps(env), flush=True)
    target = ModelRunner(a.target, device=a.device)
    target.warmup()
    draft = (
        target
        if a.draft == a.target
        else ModelRunner(a.draft, device=a.device, dtype=target.dtype)
    )
    if draft is not target:
        if draft.tokenizer.get_vocab() != target.tokenizer.get_vocab():
            raise SystemExit("draft and target tokenizers differ")
        draft.warmup()

    first = render(target.tokenizer, PROMPTS[groups[0]][0])
    costs = measure_costs(target, draft, first, max(fixed) + 1, a.reps, warm=64)
    gd = (
        GraphedDrafter(draft, compile=a.draft_compile, merge_catchup=a.merge_catchup)
        if a.draft_graph
        else False
    )
    if gd:
        costs["eager_draft_step_ms"] = costs["draft_step_ms"]
        costs.update(graph_costs(gd, first, a.reps, warm=64))
    gv = False
    if a.verify_graph:
        # one verifier for every engine, its rows for the longest draft
        gv = GraphedVerifier(
            target, max_k=max(max(fixed), a.k), compile=a.verify_compile
        )
        gv.release()
        costs["eager_verify_ms"] = costs["verify_ms"]
        costs.update(verify_costs(gv, first, max(fixed) + 1, a.reps, warm=64))
    pg = None
    if a.plain_graph:
        pg = GraphedDrafter(target, compile=a.plain_compile)
        pg.release()
    print("costs:", json.dumps(costs), flush=True)

    res, raw = {}, {}
    pair = a.pair_graphed and pg is not None
    for g in groups:
        prompts = [render(target.tokenizer, p) for p in PROMPTS[g]]

        def timed(fn):
            # the arm's wall-clock window (epoch seconds), for the GPU samples
            t0 = time.time()
            got = fn()
            return got, [t0, time.time()]

        def plain():
            return run_engine(NaiveEngine(target), prompts, a.max_tokens, target.sync)

        def gplain():
            return graph_plain(pg, prompts, a.max_tokens, target.sync)

        def spec(**kw):
            eng = DraftSpecEngine(
                target,
                draft_model=draft,
                profile=True,
                draft_graph=gd,
                verify_graph=gv,
                **kw,
            )
            return eng, run_engine(eng, prompts, a.max_tokens, target.sync)

        runs, rounds, start_s = [], [], 0.0
        for run in range(a.runs):
            order = ["plain", "spec"] if run % 2 == 0 else ["spec", "plain"]
            if pair:
                # the graphed plain decode sits next to the speculative one
                # in both orders
                order = ["plain", "gplain", "spec"]
                order = order if run % 2 == 0 else order[::-1]
            got, win = {}, {}
            for name in order:
                if name == "plain":
                    got[name], win[name] = timed(plain)
                elif name == "gplain":
                    got[name], win[name] = timed(gplain)
                else:
                    (eng, got[name]), win[name] = timed(lambda: spec(max_k=a.k))
                    rounds.append(eng.rounds)
                    start_s += eng.start_s
            paired = (
                {
                    "gplain_step_s": got["gplain"]["step_s"],
                    "vs_graphed_plain": got["gplain"]["step_s"] / got["spec"]["step_s"],
                    "gplain_rows_exact": exact_rows(
                        got["plain"]["outs"], got["gplain"]["outs"]
                    ),
                }
                if pair
                else {}
            )
            runs.append(
                {
                    "order": order,
                    "plain_tok_s": got["plain"]["tok_s"],
                    "spec_tok_s": got["spec"]["tok_s"],
                    "speedup": got["spec"]["tok_s"] / got["plain"]["tok_s"],
                    "plain_step_s": got["plain"]["step_s"],
                    "spec_step_s": got["spec"]["step_s"],
                    "decode_speedup": got["plain"]["step_s"] / got["spec"]["step_s"],
                    "rows_exact": exact_rows(got["plain"]["outs"], got["spec"]["outs"]),
                    "rows": len(prompts),
                    **paired,
                    "windows": win,
                }
            )
            print(f"{g} served run {run}:", json.dumps(runs[-1]), flush=True)
        ref, ref_win = timed(plain)
        fx, fraw = {}, {}
        for k in fixed:
            (eng, got), fwin = timed(lambda: spec(max_k=k, start_k=k, adapt=False))
            fx[str(k)] = {
                "window": fwin,
                "start_s": eng.start_s,
                "tok_s": got["tok_s"],
                "step_s": got["step_s"],
                "rows_exact": exact_rows(ref["outs"], got["outs"]),
                "rounds": aggregate(eng.rounds),
            }
            fraw[str(k)] = compact(eng.rounds)
            print(
                f"{g} fixed k={k}: x{ref['step_s'] / got['step_s']:.3f} decode, "
                f"{fx[str(k)]['rounds']['committed'] / len(eng.rounds):.2f} tok/round",
                flush=True,
            )
        after, after_win = timed(plain)
        graphed = None
        if pg is not None:
            gp, gp_win = timed(gplain)
            graphed = {
                "window": gp_win,
                "step_s": gp["step_s"],
                "rows_exact": exact_rows(ref["outs"], gp["outs"]),
                # so far: forwards asked of the graphed target, and replays
                "feeds": gp["feeds"],
                "graph_steps": pg.graph_steps,
            }
            print(f"{g} graphed plain: {1 / gp['step_s']:.1f} tok/s", flush=True)
        res[g] = {
            "plain_graph": graphed,
            "draft_graph_steps": gd.graph_steps if gd else 0,
            "served": {
                "runs": runs,
                "rounds": aggregate([r for rs in rounds for r in rs]),
                # the drafter's prefill of each prompt, summed over the runs
                "start_s": start_s,
                "requests": a.runs * len(prompts),
            },
            "fixed": fx,
            "plain_bracket_step_s": [ref["step_s"], after["step_s"]],
            "plain_bracket_tok_s": [ref["tok_s"], after["tok_s"]],
            "plain_bracket_windows": [ref_win, after_win],
        }
        raw[g] = {"served": [compact(rs) for rs in rounds], "fixed": fraw}

    env["load_avg_end"] = os.getloadavg()
    args = {**vars(a), "fixed": fixed, "groups": groups}
    args.pop("out")
    (out / "spec_draft_profile.json").write_text(
        json.dumps(
            {
                "environment": env,
                "args": args,
                "target_device": str(target.device),
                "dtype": str(target.dtype),
                "costs": costs,
                # every forward the graphed drafter was asked for, and how
                # many of them replayed a recording
                "drafter": {"feeds": gd.feeds, "graph_steps": gd.graph_steps}
                | {"merged": gd.merged}
                if gd
                else None,
                # the same for the target's graphed verify steps
                "verifier": {"feeds": gv.feeds, "graph_steps": gv.graph_steps}
                if gv
                else None,
                "groups": res,
            },
            indent=1,
        )
        + "\n"
    )
    (out / "spec_draft_profile_rounds.json").write_text(json.dumps(raw) + "\n")
    print(f"wrote {out}/spec_draft_profile.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
