"""Attention v2 on a T4, summarised from its committed results.

One Kaggle T4 session at c79b7f7 (the verify-attention kernel behind
NANOSERVE_VERIFY_ATTN) ran, in order:

- tests/test_verify_attention.py and tests/test_spec_graph.py on CUDA;
- results/verify_attn_bench_t4.json: one layer's verify attention by the
  per-row paged kernel, the verify kernel and SDPA over pre-gathered K/V;
- results/spec_check_t4_verify_attn.json: spec_graph with the flag on
  against the compiled graphed engine, token by token;
- results/stepprof_t4_attnv2_{off,on}.json: spec_graph's offline step;
- served grounded-edit (earliest2-6, c1 and c4, 2 runs) in the order
  vLLM + flag on, flag off, flag off, flag on + vLLM:
  results/attnv2_t4_{vllm_first,off_1,off_2,nanoserve_first}.json.

    python -m bench.attnv2_summary
"""

from __future__ import annotations

import argparse
import json
import os
import statistics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = ("vllm_first", "off_1", "off_2", "nanoserve_first")
ON, OFF = ("vllm_first", "nanoserve_first"), ("off_1", "off_2")
NS = "nanoserve/spec_graph+earliest2-6"
# a microbench cell is noisy when its verify kernel's repetitions spread by
# more than this fraction of their median
NOISY_SPREAD = 0.1
VL = "vllm/cuda+ngram"


def _load(path: str) -> dict:
    with open(os.path.join(ROOT, path)) as f:
        return json.load(f)


def _cell(d: dict, server: str, c: int) -> dict | None:
    for cell in d["cells"]:
        if cell["server"] == server and cell["concurrency"] == c:
            return cell
    return None


def _side(data: dict, names, server: str, c: int) -> dict:
    by_file = [
        [r["tokens_per_s"] for r in _cell(data[n], server, c)["runs"]] for n in names
    ]
    runs = [x for f in by_file for x in f]
    return {
        "tok_s_runs": runs,
        "tok_s_mean": statistics.fmean(runs),
        "tok_s_min": min(runs),
        "tok_s_max": max(runs),
        # each file's first run and its second run apart: the mean above
        # mixes the two
        "tok_s_first_runs_mean": statistics.fmean(f[0] for f in by_file),
        "tok_s_second_runs_mean": statistics.fmean(f[1] for f in by_file),
    }


def _texts(data: dict) -> dict:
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


def build() -> dict:
    data = {n: _load(f"results/attnv2_t4_{n}.json") for n in FILES}
    flags = {
        n: data[n]["environment"].get("nanoserve_env", {}).get("NANOSERVE_VERIFY_ATTN")
        for n in FILES
    }
    bench = _load("results/verify_attn_bench_t4.json")
    micro = [
        {
            "B": c["B"],
            "rows": c["rows"],
            "ctx": c["ctx"],
            **{f"{k}_us": v["median_us"] for k, v in c["us"].items()},
            **{f"{k}_min_us": v["min_us"] for k, v in c["us"].items()},
            **{f"{k}_max_us": v["max_us"] for k, v in c["us"].items()},
            "verify_rep_spread": (
                c["us"]["verify"]["max_us"] - c["us"]["verify"]["min_us"]
            )
            / c["us"]["verify"]["median_us"],
            "verify_over_per_row": c["us"]["verify"]["median_us"]
            / c["us"]["per_row"]["median_us"],
            "max_abs_diff_vs_per_row": c["max_abs_diff_vs_per_row"],
        }
        for c in bench["cells"]
    ]
    quiet = [
        m["verify_over_per_row"]
        for m in micro
        if m["verify_rep_spread"] <= NOISY_SPREAD
    ]
    prof = {}
    for side in ("off", "on"):
        rows = _load(f"results/stepprof_t4_attnv2_{side}.json")["results"]
        prof[side] = {
            f"B{B}": statistics.fmean(
                r["step_ms_mean"]
                for r in rows
                if r["engine"] == "spec_graph" and r["B"] == B
            )
            for B in sorted({r["B"] for r in rows})
        }
    served = {}
    for c in (1, 4):
        on = _side(data, ON, NS, c)
        off = _side(data, OFF, NS, c)
        vl = _side(data, ON, VL, c)
        served[f"c{c}"] = {
            "on": on,
            "off": off,
            "vllm_ngram": vl,
            "on_over_off": on["tok_s_mean"] / off["tok_s_mean"],
            "off_over_vllm": off["tok_s_mean"] / vl["tok_s_mean"],
            "every_on_run_below_every_off_run": on["tok_s_max"] < off["tok_s_min"],
        }
    return {
        "commit": data["vllm_first"]["environment"]["git"],
        "flag_by_file": flags,
        "cuda_tests": "37 passed (kernel log; not a committed file)",
        "spec_check_divergences": len(
            _load("results/spec_check_t4_verify_attn.json")["divergences"]
        ),
        "outputs": _texts(data),
        "microbench": micro,
        "microbench_config": bench["cells"][0].get("verify_config"),
        "microbench_reps": bench["args"]["reps"],
        "microbench_noisy_spread": NOISY_SPREAD,
        "microbench_noisy_cells": [
            {
                k: m[k]
                for k in (
                    "B",
                    "rows",
                    "ctx",
                    "verify_us",
                    "verify_min_us",
                    "verify_max_us",
                    "verify_rep_spread",
                )
            }
            for m in micro
            if m["verify_rep_spread"] > NOISY_SPREAD
        ],
        "verify_over_per_row_quiet_min": min(quiet),
        "verify_over_per_row_quiet_max": max(quiet),
        "offline_step_ms": prof,
        "served": served,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--out", default=os.path.join(ROOT, "results", "attnv2_t4_summary.json")
    )
    a = p.parse_args(argv)
    res = build()
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    for m in res["microbench"]:
        print(
            f"B={m['B']} rows={m['rows']} ctx={m['ctx']}: per_row {m['per_row_us']:.1f} us, "
            f"verify {m['verify_us']:.1f} ({m['verify_min_us']:.1f}-{m['verify_max_us']:.1f}), "
            f"sdpa {m['sdpa_us']:.1f}"
        )
    print("offline step ms", res["offline_step_ms"])
    for c, r in res["served"].items():
        print(
            f"{c}: on {r['on']['tok_s_mean']:.1f}, off {r['off']['tok_s_mean']:.1f}, "
            f"vLLM {r['vllm_ngram']['tok_s_mean']:.1f}; on/off {r['on_over_off']:.3f}"
        )
    print(f"outputs {res['outputs']}; wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
