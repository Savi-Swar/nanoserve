"""TTFT on a Colab T4 (the ttftmin phase), summarised from its committed results.

One Colab T4 session (notebooks/colab_ttft_t4.ipynb, unpacked by
scripts/colab_ttft.py) served grounded-edit (earliest2-6, 32 prompts after 8
warmup prompts, c1 and c4, 3 runs) with nanoserve at the admit fix and vLLM
n-gram with its prefix cache off, in the order V F then F V:
results/ttft_t4_colab_nopc_{vllm_first,nanoserve_first}.json. Then
bench.ttft_split at the fix: results/ttft_split_t4_colab_fix.json.

Warm numbers drop each server's first run in each file (run 0); with vLLM's
prefix cache off and none in nanoserve, no request on either side is served
from a cache. Run 0's first sight of a prompt (prompt_id >= warmup) is
reported apart. The prediction is results/ttft_prediction_t4.md (b7a08cf).

    python -m bench.ttft_colab_summary
"""

from __future__ import annotations

import argparse
import json
import os
import statistics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = ("nopc_vllm_first", "nopc_nanoserve_first")
PREDICTION = {"nanoserve_c1_ms": [55.0, 62.0], "vllm_nopc_c1_ms": 90.9, "gap_ms": 30.0}


def _load(path: str, root: str) -> dict | None:
    p = os.path.join(root, path)
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def _ttft(s: dict) -> float:
    return 1e3 * (s["t_first"] - s["t_send"])


def _cells(d: dict, prefix: str, c: int) -> list[dict]:
    return [
        x
        for x in d["cells"]
        if x["server"].startswith(prefix) and x["concurrency"] == c
    ]


def _side(data: dict, prefix: str, c: int) -> dict | None:
    cells = {n: _cells(d, prefix, c) for n, d in data.items()}
    cells = {n: v[0] for n, v in cells.items() if v}
    if not cells:
        return None
    warm_s = [s for cl in cells.values() for r in cl["runs"][1:] for s in r["samples"]]
    warm_ttft = [_ttft(s) for s in warm_s if not s.get("error")]
    warm_tok = [r["tokens_per_s"] for cl in cells.values() for r in cl["runs"][1:]]
    first = [
        _ttft(s)
        for n, cl in cells.items()
        for s in cl["runs"][0]["samples"]
        if s["prompt_id"] >= data[n]["args"]["warmup"] and not s.get("error")
    ]
    return {
        "server": next(iter(cells.values()))["server"],
        "files": sorted(cells),
        "runs_per_file": {n: len(cl["runs"]) for n, cl in cells.items()},
        "warm_runs": sum(len(cl["runs"]) - 1 for cl in cells.values()),
        "ttft_ms_warm_mean": statistics.fmean(warm_ttft) if warm_ttft else None,
        "ttft_ms_warm_median": statistics.median(warm_ttft) if warm_ttft else None,
        "ttft_ms_warm_by_file": {
            n: statistics.fmean(_ttft(s) for r in cl["runs"][1:] for s in r["samples"])
            for n, cl in cells.items()
            if len(cl["runs"]) > 1
        },
        "ttft_ms_by_run": {
            n: [statistics.fmean(_ttft(s) for s in r["samples"]) for r in cl["runs"]]
            for n, cl in cells.items()
        },
        "ttft_ms_first_sight_run0": statistics.fmean(first) if first else None,
        "first_sight_requests": len(first),
        "tok_s_warm_runs": warm_tok,
        "tok_s_warm_mean": statistics.fmean(warm_tok) if warm_tok else None,
        "errors": sum(r["errors"] for cl in cells.values() for r in cl["runs"]),
    }


def _texts(data: dict) -> dict:
    by_prompt: dict[int, set] = {}
    for d in data.values():
        for cell in d["cells"]:
            for r in cell["runs"]:
                for s in r["samples"]:
                    if s.get("text_sha"):
                        by_prompt.setdefault(s["prompt_id"], set()).add(s["text_sha"])
    return {
        "prompts": len(by_prompt),
        "prompts_with_more_than_one_text": sum(len(v) > 1 for v in by_prompt.values()),
    }


def build(root: str = ROOT) -> dict:
    data = {
        n: d
        for n in FILES
        if (d := _load(f"results/ttft_t4_colab_{n}.json", root)) is not None
    }
    env = _load("results/ttft_t4_colab_env.json", root) or {}
    served = {}
    for c in (1, 4):
        ns = _side(data, "nanoserve/", c)
        vl = _side(data, "vllm/", c)
        row = {"nanoserve": ns, "vllm_nopc": vl}
        if ns and vl and ns["ttft_ms_warm_mean"] and vl["ttft_ms_warm_mean"]:
            row["ttft_warm_gap_ms"] = vl["ttft_ms_warm_mean"] - ns["ttft_ms_warm_mean"]
            row["tok_s_nanoserve_over_vllm"] = (
                ns["tok_s_warm_mean"] / vl["tok_s_warm_mean"]
            )
        served[f"c{c}"] = row
    split = _load("results/ttft_split_t4_colab_fix.json", root)
    c1 = served["c1"]
    scored = None
    if c1.get("nanoserve") and c1.get("vllm_nopc"):
        lo, hi = PREDICTION["nanoserve_c1_ms"]
        ns_ms = c1["nanoserve"]["ttft_ms_warm_mean"]
        scored = {
            "nanoserve_c1_warm_ms": ns_ms,
            "within_predicted_range": lo <= ns_ms <= hi,
            "vllm_nopc_c1_warm_ms": c1["vllm_nopc"]["ttft_ms_warm_mean"],
            "gap_ms": c1["ttft_warm_gap_ms"],
        }
    return {
        "platform": env.get("platform"),
        "gpu": (env.get("gpu") or {}).get("gpus"),
        "driver": (env.get("gpu") or {}).get("driver"),
        "driver_cuda": (env.get("gpu") or {}).get("driver_cuda"),
        "versions": env.get("versions"),
        "protocol": env.get("protocol"),
        "run": {
            k: (env.get("run") or {}).get(k)
            for k in ("returncode", "timed_out", "elapsed_s", "error")
        },
        "files_present": sorted(data),
        "commit": {n: d["environment"].get("git") for n, d in data.items()},
        "served": served,
        "outputs": _texts(data),
        "prediction": PREDICTION,
        "scored": scored,
        "ttft_split": split,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--out", default=os.path.join(ROOT, "results", "ttft_t4_colab_summary.json")
    )
    a = p.parse_args(argv)
    res = build()
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    for c, row in res["served"].items():
        for side in ("nanoserve", "vllm_nopc"):
            s = row[side]
            if s:
                print(
                    f"{c} {side}: TTFT warm {s['ttft_ms_warm_mean']:.1f} ms "
                    f"(first sight {s['ttft_ms_first_sight_run0'] or float('nan'):.1f}), "
                    f"tok/s warm {s['tok_s_warm_mean']:.1f}, runs {s['runs_per_file']}"
                )
        if "ttft_warm_gap_ms" in row:
            print(
                f"{c}: vLLM - nanoserve TTFT {row['ttft_warm_gap_ms']:.1f} ms, "
                f"tok/s ratio {row['tok_s_nanoserve_over_vllm']:.3f}"
            )
    print("scored:", res["scored"], "outputs:", res["outputs"], "run:", res["run"])
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
