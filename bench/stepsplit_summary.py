"""The stepsplit T4 run, summarised from its committed results.

One Kaggle T4 session at the merge of the stream-end fix (09cb0bb) served
grounded-edit (32 prompts, 256 tokens, c1 and c4, 2 runs) in the order
vLLM, fix, base, base, fix, vLLM, where "base" is the fix's first parent
(ee73a1c, the stream close that waited out a 250 ms poll) served from a
second worktree in the same session:

- results/stepsplit_t4_vllm_first.json: vLLM n-gram, then nanoserve (fix)
- results/stepsplit_t4_base_1.json, _base_2.json: nanoserve (base)
- results/stepsplit_t4_nanoserve_first.json: nanoserve (fix), then vLLM

and, in the same session, vLLM's verify round in-process
(results/stepprof_t4_vllm_spec.json), nanoserve's offline step
(results/stepprof_t4_stepsplit.json) and nanoserve's loop profile while
serving (results/stepsplit_t4_loopprof/).

    python -m bench.stepsplit_summary
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics

from bench.step_breakdown import _cell, served_step_ms

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = ("vllm_first", "base_1", "base_2", "nanoserve_first")
NS = "nanoserve/spec_graph+earliest2-6"
VL = "vllm/cuda+ngram"
# which file holds which commit's nanoserve rows
FIX = ("vllm_first", "nanoserve_first")
BASE = ("base_1", "base_2")


def _load(path: str) -> dict:
    with open(os.path.join(ROOT, path)) as f:
        return json.load(f)


def _runs(d: dict, server: str, c: int) -> list[float]:
    cell = _cell(d, server, c)
    return [r["tokens_per_s"] for r in cell["runs"]] if cell else []


def _ttft_ms_of(sample: dict) -> float:
    return 1e3 * (sample["t_first"] - sample["t_send"])


def _ttft_ms(run: dict) -> float:
    return statistics.fmean(_ttft_ms_of(s) for s in run["samples"])


def _side(data: dict, names, server: str, c: int) -> dict:
    per_file = {n: statistics.fmean(_runs(data[n], server, c)) for n in names}
    runs = [x for n in names for x in _runs(data[n], server, c)]
    steps = [served_step_ms(data[n], server, c) for n in names]
    cells = {n: _cell(data[n], server, c) for n in names}
    # a server's first run in a file against its later ones: vLLM's first
    # is its slowest (its later runs re-serve cached prompts), so ratios are
    # given on first and on second runs too
    first = {n: cells[n]["runs"][0]["tokens_per_s"] for n in names}
    second = {n: cells[n]["runs"][1]["tokens_per_s"] for n in names}
    tokens = [
        r["completion_tokens"] / r["requests"] for n in names for r in cells[n]["runs"]
    ]
    return {
        "first_run_tok_s": first,
        "second_run_tok_s": second,
        "first_run_is_slowest": all(
            first[n] < min(_runs(data[n], server, c)[1:]) for n in names
        ),
        "ttft_ms_by_run": [
            statistics.fmean(_ttft_ms(cells[n]["runs"][i]) for n in names)
            for i in range(len(cells[names[0]]["runs"]))
        ],
        "tokens_per_request": statistics.fmean(tokens),
        # every run sends the same prompts and the warmup the first
        # `warmup` of them, so a run-0 request past those is a prompt's first
        # sight by this server; vLLM's prefix cache (on by default) serves
        # repeats, and its TTFT halves on them
        "ttft_ms_first_sight": statistics.fmean(
            _ttft_ms_of(s)
            for n in names
            for s in cells[n]["runs"][0]["samples"]
            if s["prompt_id"] >= data[n]["args"]["warmup"]
        ),
        # run 0's warmup prompts: already served once, by the warmup
        "ttft_ms_warmup_prompts_run0": statistics.fmean(
            _ttft_ms_of(s)
            for n in names
            for s in cells[n]["runs"][0]["samples"]
            if s["prompt_id"] < data[n]["args"]["warmup"]
        ),
        "first_sight_requests": sum(
            s["prompt_id"] >= data[n]["args"]["warmup"]
            for n in names
            for s in cells[n]["runs"][0]["samples"]
        ),
        "tok_s": per_file,
        "tok_s_mean": statistics.fmean(runs),
        "tok_s_min": min(runs),
        "tok_s_max": max(runs),
        "spread_pct": 100 * (max(runs) - min(runs)) / statistics.fmean(runs),
        "served_step_ms": statistics.fmean(s["mean"] for s in steps),
        "steps_per_request": steps[0]["steps_per_request"],
        "ttft_ms": statistics.fmean(s["ttft_mean_ms"] for s in steps),
    }


def _identical(data: dict) -> dict:
    by_prompt: dict[int, set] = {}
    errors = 0
    for d in data.values():
        for cell in d["cells"]:
            for r in cell["runs"]:
                errors += r["errors"]
                for s in r["samples"]:
                    by_prompt.setdefault(s["prompt_id"], set()).add(s["text_sha"])
    return {
        "prompts": len(by_prompt),
        "prompts_with_more_than_one_text": sum(len(v) > 1 for v in by_prompt.values()),
        "errors": errors,
    }


def _loop(pattern: str, batch: str) -> dict:
    """Step-weighted mean of the loop profile at one batch size, over the
    profile files (one per fix server process)."""
    rows = []
    for f in sorted(glob.glob(os.path.join(ROOT, pattern))):
        with open(f) as fh:
            b = json.load(fh)["by_batch"].get(batch)
        if b:
            rows.append(b)
    n = sum(r["steps"] for r in rows)
    keys = ("admit_ms", "step_ms", "deliver_ms", "loop_ms")
    out = {"passes": n} | {k: sum(r[k] * r["steps"] for r in rows) / n for k in keys}
    out["admit_share"] = out["admit_ms"] / out["loop_ms"]
    return out


def build() -> dict:
    data = {n: _load(f"results/stepsplit_t4_{n}.json") for n in FILES}
    out: dict = {
        "commits": {
            "fix": data["vllm_first"]["environment"]["git"],
            "base": data["base_1"]["environment"]["git"],
        },
        "outputs": _identical(data),
        "served": {},
    }
    for c in (1, 4):
        fix = _side(data, FIX, NS, c)
        base = _side(data, BASE, NS, c)
        vllm = _side(data, FIX, VL, c)
        out["served"][f"c{c}"] = {
            "fix": fix,
            "base": base,
            "vllm_ngram": vllm,
            "fix_over_vllm": {n: fix["tok_s"][n] / vllm["tok_s"][n] for n in FIX},
            "fix_over_vllm_mean": fix["tok_s_mean"] / vllm["tok_s_mean"],
            "fix_over_vllm_first_runs": {
                n: fix["first_run_tok_s"][n] / vllm["first_run_tok_s"][n] for n in FIX
            },
            "fix_over_vllm_second_runs": {
                n: fix["second_run_tok_s"][n] / vllm["second_run_tok_s"][n] for n in FIX
            },
            # request time the fix saves: tokens per request at each rate
            "request_s_saved": base["tokens_per_request"] / base["tok_s_mean"]
            - fix["tokens_per_request"] / fix["tok_s_mean"],
            "fix_over_base": fix["tok_s_mean"] / base["tok_s_mean"],
            "base_over_vllm_mean": base["tok_s_mean"] / vllm["tok_s_mean"],
            "fix_range_inside_vllm_range": vllm["tok_s_min"] <= fix["tok_s_min"]
            and fix["tok_s_max"] <= vllm["tok_s_max"],
        }
    out["loop_c4_batch4"] = _loop("results/stepsplit_t4_loopprof/*.json", "4")
    nprof = _load("results/stepprof_t4_stepsplit.json")["results"]
    vprof = _load("results/stepprof_t4_vllm_spec.json")["results"]
    out["offline_step_ms"] = {
        f"{e}_B{B}": statistics.fmean(
            r["step_ms_mean"] for r in nprof if r["engine"] == e and r["B"] == B
        )
        for e in ("spec_graph", "paged_fused_graph_compiled")
        for B in (1, 4)
    } | {f"vllm_ngram_round_B{r['B']}": r["step_ms"] for r in vprof}
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--out", default=os.path.join(ROOT, "results", "stepsplit_t4_summary.json")
    )
    a = p.parse_args(argv)
    res = build()
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    for c, r in res["served"].items():
        print(
            f"{c}: fix {r['fix']['tok_s_mean']:.1f} tok/s, base "
            f"{r['base']['tok_s_mean']:.1f}, vLLM {r['vllm_ngram']['tok_s_mean']:.1f} "
            f"({r['vllm_ngram']['tok_s_min']:.1f}-{r['vllm_ngram']['tok_s_max']:.1f}); "
            f"fix/vLLM {r['fix_over_vllm_mean']:.3f}, fix/base {r['fix_over_base']:.3f}"
        )
    print(f"outputs {res['outputs']}; wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
