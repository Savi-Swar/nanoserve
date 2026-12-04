"""Draft-model speculative decoding: speedup over plain greedy decoding.

Target and draft from the same tokenizer family (default Qwen2.5-1.5B-Instruct
drafted by Qwen2.5-0.5B-Instruct), batch 1, greedy, chat-templated prompts in
three groups (code, structured rewrite, open prose: acceptance differs a lot
between them), EOS ignored so every request decodes exactly --max-tokens.
Each run times the plain engine and the speculative engine on the same
prompts, alternating order between runs, and records how many outputs are
token-identical and where the first one diverges (fp16 near-ties; --strict
aborts instead, for CPU fp32 runs). Reports tokens/s mean and min-max per engine, the speedup
per run, acceptance rate and tokens per target forward, with the load average
and foreign processes at start and end (bench.compare's quiet-machine
helpers). Roadmap target: 1.8x or better on greedy generation. `--lookup N`
runs the hybrid drafter (prompt lookup on the last N tokens first, the draft
model only on a miss); write it under its own `--label`.

    uv run python -m bench.spec_draft_study --device mps --runs 5
    uv run python -m bench.spec_draft_study --target Qwen/Qwen2.5-0.5B \\
        --draft Qwen/Qwen2.5-0.5B --device cpu --runs 1 --max-tokens 16 --label smoke
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import statistics
import subprocess
import time

PROMPTS = {
    "code": [
        "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring.",
        "Write a Python class for a stack with push, pop, peek and is_empty methods.",
        "Write a SQL query that returns the ten customers with the highest total order value.",
    ],
    "rewrite": [
        "Convert this list to a markdown table with columns name and age: Alice 31, Bob 25, Carol 47, Dan 38.",
        "Repeat the following sentence exactly three times: The quick brown fox jumps over the lazy dog.",
        "Rewrite in formal English: hey, cant make it today, can we move the meeting to tmrw at 3?",
    ],
    "prose": [
        "Tell me a short story about a lighthouse keeper.",
        "Explain why the sky is blue to a ten-year-old.",
        "What are the trade-offs between renting and buying a home?",
    ],
}


def environment(a) -> dict:
    env = {
        "date": datetime.datetime.now().astimezone().isoformat(timespec="minutes"),
        "load_avg": os.getloadavg(),
    }
    try:
        env["git"] = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            text=True,
            cwd=os.path.dirname(__file__),
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        env["git"] = None
    try:
        from bench.compare import foreign_processes, memory_state

        env["foreign_cpu"], env["foreign_mem"] = foreign_processes()
        env["swap_used_mb"], env["mem_available_mb"] = memory_state()
    except Exception:  # noqa: BLE001 - best effort
        pass
    return env


def render(tok, prompt: str) -> list[int]:
    text = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    return tok(text, add_special_tokens=False)["input_ids"]


def time_engine(eng, prompts: list[list[int]], max_tokens: int, sync):
    from server.request import Request, SamplingParams

    outs, toks = [], 0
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
        outs.append(r.output_tokens)
        toks += len(r.output_tokens)
    sync()
    return outs, toks / (time.perf_counter() - t0)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--target", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--draft", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--device", default=None)
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--k", type=int, default=6, help="longest draft")
    p.add_argument("--groups", nargs="+", default=list(PROMPTS))
    p.add_argument("--label", default=None)
    p.add_argument(
        "--lookup",
        type=int,
        default=0,
        help="hybrid drafting: prompt lookup on the last N tokens first (0 = off)",
    )
    p.add_argument(
        "--strict",
        action="store_true",
        help="abort when any speculative output differs from plain (use on CPU fp32)",
    )
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    from server.engine import NaiveEngine
    from server.model import ModelRunner
    from server.spec_draft import DraftSpecEngine

    env = environment(a)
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

    results = {}
    for g in a.groups:
        prompts = [render(target.tokenizer, p) for p in PROMPTS[g]]
        rows = []
        for run in range(a.runs):
            plain = NaiveEngine(target)
            spec = DraftSpecEngine(
                target, draft_model=draft, max_k=a.k, lookup=a.lookup
            )
            order = [("plain", plain), ("spec", spec)]
            if run % 2:
                order.reverse()
            got = {}
            for name, eng in order:
                got[name] = time_engine(eng, prompts, a.max_tokens, target.sync)
            # greedy is exact in exact arithmetic; in fp16 the k-token
            # verify forward rounds differently from k one-token steps, so a
            # near-tie can flip late in a sequence (CPU fp32 is the exactness
            # oracle: tests/test_spec_draft.py). Record, abort only if --strict.
            exact, first_div = 0, None
            for pa, sp in zip(got["plain"][0], got["spec"][0]):
                if pa == sp:
                    exact += 1
                    continue
                i = next(
                    (j for j, (x, y) in enumerate(zip(pa, sp)) if x != y),
                    min(len(pa), len(sp)),
                )
                first_div = i if first_div is None else min(first_div, i)
            if exact < len(prompts) and a.strict:
                raise SystemExit(
                    f"{g} run {run}: speculative output differs from plain"
                )
            s = spec.stats()
            row = {
                "rows_exact": exact,
                "rows": len(prompts),
                "first_divergence": first_div,
                "plain_tok_s": got["plain"][1],
                "spec_tok_s": got["spec"][1],
                "speedup": got["spec"][1] / got["plain"][1],
                "accept_rate": s["draft_accept_rate"],
                "tokens_per_forward": s["tokens_per_forward"],
                "lookup_rounds": s["lookup_rounds"],
                "lookup_accepted": s["lookup_accepted"],
                "load_avg": os.getloadavg()[0],
            }
            rows.append(row)
            print(
                f"{g} run {run}: plain {row['plain_tok_s']:.1f} tok/s, "
                f"spec {row['spec_tok_s']:.1f} tok/s, x{row['speedup']:.2f}, "
                f"accept {row['accept_rate']:.2f}, "
                f"{row['tokens_per_forward']:.2f} tok/fwd, "
                f"exact {row['rows_exact']}/{row['rows']}, load {row['load_avg']:.1f}",
                flush=True,
            )

        def agg(k):
            v = [r[k] for r in rows]
            return {"mean": statistics.fmean(v), "min": min(v), "max": max(v)}

        divs = [
            r["first_divergence"] for r in rows if r["first_divergence"] is not None
        ]
        results[g] = {
            "runs": rows,
            "rows_exact_min": min(r["rows_exact"] for r in rows),
            "first_divergence_min": min(divs) if divs else None,
            **{
                k: agg(k)
                for k in (
                    "plain_tok_s",
                    "spec_tok_s",
                    "speedup",
                    "accept_rate",
                    "tokens_per_forward",
                )
            },
        }

    print(
        "\n| prompts | plain tok/s | spec tok/s | speedup | accept | tok/forward "
        "| exact rows (min) | first divergence |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for g, r in results.items():

        def cell(k, f="{:.1f}"):
            return f"{f.format(r[k]['mean'])} ({f.format(r[k]['min'])}–{f.format(r[k]['max'])})"

        print(
            f"| {g} | {cell('plain_tok_s')} | {cell('spec_tok_s')} | "
            f"{cell('speedup', '{:.2f}')}x | {cell('accept_rate', '{:.2f}')} | "
            f"{cell('tokens_per_forward', '{:.2f}')} | "
            f"{r['rows_exact_min']}/{len(PROMPTS[g])} | {r['first_divergence_min']} |"
        )
    env["load_avg_end"] = os.getloadavg()
    out = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "results",
        f"spec_draft{'_' + a.label if a.label else ''}.json",
    )
    with open(out, "w") as f:
        json.dump(
            {
                "environment": env,
                "args": vars(a),
                "target_device": str(target.device),
                "dtype": str(target.dtype),
                "results": results,
            },
            f,
            indent=2,
        )
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
