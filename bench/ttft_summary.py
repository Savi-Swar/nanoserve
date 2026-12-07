"""TTFT on a T4 after the admit fix, summarised from committed results.

Two platforms ran the same served protocol (grounded-edit, earliest2-6, 32
prompts after 8 warmup prompts, c1 and c4, 3 runs per cell):

- kaggle: the Kaggle kernel's ttft phase (scripts/kaggle_vllm_compare.py).
  vLLM n-gram with and without its prefix cache and nanoserve at the fix,
  in the order V F then F V (results/ttft_t4_{vllm_first,nanoserve_first}),
  with nanoserve at the base served alone between them
  (results/ttft_t4_base_{1,2}); bench.ttft_split at the fix and at the base
  (results/ttft_split_t4_{fix,base}).
- colab: notebooks/colab_ttft_t4.ipynb's ttftmin phase. nanoserve at the
  fix against vLLM n-gram without its prefix cache, V F then F V
  (results/ttft_t4_colab_nopc_{vllm_first,nanoserve_first}), and
  results/ttft_split_t4_colab_fix.

Warm numbers drop each server's first run in each file (run 0). With
vLLM's prefix cache off, and none in nanoserve, no request on either side is
served from a cache. Run 0's first sight of a prompt (prompt_id >= warmup)
is reported apart, and so are the warm runs over those same prompts, so the
two can be compared on one prompt set. The prediction is
results/ttft_prediction_t4.md (b7a08cf).

    python -m bench.ttft_summary --platform kaggle
    python -m bench.ttft_summary --platform colab
"""

from __future__ import annotations

import argparse
import json
import os
import statistics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PREDICTION = {"nanoserve_c1_ms": [55.0, 62.0], "vllm_nopc_c1_ms": 90.9, "gap_ms": 30.0}
PLATFORMS = {
    "kaggle": {
        "fix": ("ttft_t4_vllm_first", "ttft_t4_nanoserve_first"),
        "base": ("ttft_t4_base_1", "ttft_t4_base_2"),
        "split": {"fix": "ttft_split_t4_fix", "base": "ttft_split_t4_base"},
        "env": None,
    },
    "colab": {
        "fix": ("ttft_t4_colab_nopc_vllm_first", "ttft_t4_colab_nopc_nanoserve_first"),
        "base": (),
        "split": {"fix": "ttft_split_t4_colab_fix"},
        "env": "ttft_t4_colab_env",
    },
}
SERVERS = {
    "nanoserve": lambda s: s.startswith("nanoserve/"),
    "vllm_nopc": lambda s: s.startswith("vllm/") and s.endswith("-nopc"),
    "vllm_pc": lambda s: s.startswith("vllm/") and not s.endswith("-nopc"),
}
OTHERS = ("vllm_nopc", "vllm_pc", "nanoserve_base")


def _load(path: str, root: str) -> dict | None:
    p = os.path.join(root, path)
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def _ttft(s: dict) -> float:
    return 1e3 * (s["t_first"] - s["t_send"])


def _mean(xs: list[float]) -> float | None:
    return statistics.fmean(xs) if xs else None


def _cells(d: dict, match, c: int) -> list[dict]:
    return [x for x in d["cells"] if match(x["server"]) and x["concurrency"] == c]


def _side(data: dict, match, c: int) -> dict | None:
    cells = {n: _cells(d, match, c) for n, d in data.items()}
    cells = {n: v[0] for n, v in cells.items() if v}
    if not cells:
        return None
    warmup = {n: data[n]["args"]["warmup"] for n in cells}
    ok = [
        (n, i, s)
        for n, cl in cells.items()
        for i, r in enumerate(cl["runs"])
        for s in r["samples"]
        if not s.get("error")
    ]
    warm = [_ttft(s) for n, i, s in ok if i > 0]
    warm_tok = [r["tokens_per_s"] for cl in cells.values() for r in cl["runs"][1:]]
    return {
        "server": next(iter(cells.values()))["server"],
        "files": sorted(cells),
        "runs_per_file": {n: len(cl["runs"]) for n, cl in cells.items()},
        "warm_runs": sum(len(cl["runs"]) - 1 for cl in cells.values()),
        "ttft_ms_warm_mean": _mean(warm),
        "ttft_ms_warm_median": statistics.median(warm) if warm else None,
        "ttft_ms_warm_by_file": {
            n: _mean([_ttft(s) for m, i, s in ok if m == n and i > 0]) for n in cells
        },
        "ttft_ms_by_run": {
            n: [
                _mean([_ttft(s) for s in r["samples"] if not s.get("error")])
                for r in cl["runs"]
            ]
            for n, cl in cells.items()
        },
        "ttft_ms_first_sight_run0": _mean(
            [_ttft(s) for n, i, s in ok if i == 0 and s["prompt_id"] >= warmup[n]]
        ),
        "first_sight_requests": sum(
            1 for n, i, s in ok if i == 0 and s["prompt_id"] >= warmup[n]
        ),
        # the warm runs over the same prompts as first sight: one prompt set
        "ttft_ms_warm_same_prompts": _mean(
            [_ttft(s) for n, i, s in ok if i > 0 and s["prompt_id"] >= warmup[n]]
        ),
        "tok_s_warm_runs": warm_tok,
        "tok_s_warm_mean": _mean(warm_tok),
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


def _split_digest(d: dict | None) -> dict | None:
    """One admit of a workload prompt (the text cells) and the prefill
    forward at every length: admit, encode, and forward with all-position
    against last-position logits, plus the forward's CPU issue time."""
    if not d:
        return None
    text = [c for c in d["cells"] if c["as_text"]]
    fwd = [c["forward"][k] for c in d["cells"] for k in ("keep_all", "keep_last")]
    return {
        "admit_ms_workload": _mean([c["admit_ms"] for c in text]),
        "encode_ms_workload": _mean([c["split"]["encode_ms"] for c in text]),
        "encode_calls": sorted({c["split"]["encode_calls"] for c in text}),
        "forward_keep_all_minus_keep_last_ms_workload": _mean(
            [
                c["forward"]["keep_all"]["total_ms"]
                - c["forward"]["keep_last"]["total_ms"]
                for c in text
            ]
        ),
        "forward_issue_ms_mean": _mean([f["issue_ms"] for f in fwd]),
        "forward_issue_ms_min": min(f["issue_ms"] for f in fwd),
        "forward_issue_ms_max": max(f["issue_ms"] for f in fwd),
    }


def _files(names, root: str) -> dict:
    return {n: d for n in names if (d := _load(f"results/{n}.json", root)) is not None}


def build(platform: str, root: str = ROOT) -> dict:
    cfg = PLATFORMS[platform]
    fix = _files(cfg["fix"], root)
    base = _files(cfg["base"], root)
    env = (_load(f"results/{cfg['env']}.json", root) if cfg["env"] else None) or {}
    served = {}
    for c in (1, 4):
        row = {k: _side(fix, m, c) for k, m in SERVERS.items()}
        row["nanoserve_base"] = _side(base, SERVERS["nanoserve"], c) if base else None
        ns = row["nanoserve"]
        for k in OTHERS:
            o = row[k]
            if ns and o and ns["ttft_ms_warm_mean"] and o["ttft_ms_warm_mean"]:
                row[f"ttft_warm_gap_ms_{k}_minus_fix"] = (
                    o["ttft_ms_warm_mean"] - ns["ttft_ms_warm_mean"]
                )
                row[f"tok_s_fix_over_{k}"] = (
                    ns["tok_s_warm_mean"] / o["tok_s_warm_mean"]
                )
        served[f"c{c}"] = row
    c1 = served["c1"]
    scored = None
    if c1["nanoserve"] and c1["vllm_nopc"]:
        lo, hi = PREDICTION["nanoserve_c1_ms"]
        ns_ms = c1["nanoserve"]["ttft_ms_warm_mean"]
        scored = {
            "nanoserve_c1_warm_ms": ns_ms,
            "within_predicted_range": lo <= ns_ms <= hi,
            "vllm_nopc_c1_warm_ms": c1["vllm_nopc"]["ttft_ms_warm_mean"],
            "gap_ms": c1.get("ttft_warm_gap_ms_vllm_nopc_minus_fix"),
        }
    every = {**fix, **base}
    gpu = env.get("gpu") or {}
    return {
        "platform": env.get("platform") or platform,
        "gpu": gpu.get("gpus"),
        "driver": gpu.get("driver"),
        "driver_cuda": gpu.get("driver_cuda"),
        "versions": env.get("versions"),
        "protocol": env.get("protocol"),
        "run": {
            k: (env.get("run") or {}).get(k)
            for k in ("returncode", "timed_out", "elapsed_s", "error")
        },
        "files_present": sorted(every),
        "commit": {n: d["environment"].get("git") for n, d in every.items()},
        "served": served,
        "outputs": _texts(every),
        "prediction": PREDICTION,
        "scored": scored,
        "split_digest": {
            k: _split_digest(_load(f"results/{v}.json", root))
            for k, v in cfg["split"].items()
        },
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--platform", choices=sorted(PLATFORMS), required=True)
    p.add_argument("--root", default=ROOT)
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    out = a.out or os.path.join(a.root, "results", f"ttft_t4_{a.platform}_summary.json")
    res = build(a.platform, a.root)
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    for c, row in res["served"].items():
        for side in ("nanoserve", *OTHERS):
            s = row[side]
            if s:
                fs = s["ttft_ms_first_sight_run0"]
                print(
                    f"{c} {side:14s} TTFT warm {s['ttft_ms_warm_mean']:.1f} ms "
                    f"(first sight {fs if fs is None else round(fs, 1)}, "
                    f"warm same prompts {s['ttft_ms_warm_same_prompts']:.1f}), "
                    f"tok/s warm {s['tok_s_warm_mean']:.1f}, runs {s['runs_per_file']}"
                )
        for k in OTHERS:
            if f"ttft_warm_gap_ms_{k}_minus_fix" in row:
                print(
                    f"{c}: {k} minus fix TTFT {row[f'ttft_warm_gap_ms_{k}_minus_fix']:.1f} ms, "
                    f"fix/{k} tok/s {row[f'tok_s_fix_over_{k}']:.3f}"
                )
    print("scored:", res["scored"], "outputs:", res["outputs"], "run:", res["run"])
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
