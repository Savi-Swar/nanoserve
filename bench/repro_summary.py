"""Summarise one scripts/repro_t4.py session from its output directory.

    python -m bench.repro_summary <OUT> [--out <OUT>/summary.json]

Reads the bench.compare files the script wrote:

- headline_{vllm,nanoserve}_first.json: vLLM and nanoserve with its prefix
  cache on shared-prefix, c 8 and 32. Per order and concurrency: the ratio
  of mean tokens/s, whether the min-max ranges are apart, and the GPU as
  sampled during the runs.
- ablate_<config>_{a,b}.json: nanoserve alone, one configuration per file,
  every configuration once in block a and once, in reverse order, in block b.
  Per configuration and concurrency: the runs of both blocks pooled, each
  block's mean, and against `full`: the ratio of pooled means, whether the
  pooled ranges are apart, and whether both blocks moved the same way.

and setup.result.json and cuda.result.json when present. A file that is
missing or has no runs for a cell is listed under `missing`.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics

ORDERS = ("vllm_first", "nanoserve_first")
BLOCKS = ("a", "b")
ABLATE_REF = "full"
NANOSERVE_PREFIX = "nanoserve/paged_fused_graph_compiled+prefix"


def _load(path: str) -> dict | None:
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def runs_of(d: dict | None, server: str, c: int) -> list[dict]:
    """The runs of `server`'s cell at concurrency c; none if absent."""
    for cell in (d or {}).get("cells", []):
        if cell["server"] == server and cell["concurrency"] == c:
            return cell.get("runs", [])
    return []


def nanoserve_runs(d: dict | None, c: int) -> list[dict]:
    """The one nanoserve cell at concurrency c (an ablation file has one
    nanoserve server, whatever its engine and prefix setting)."""
    if not d:
        return []
    cells = [
        x
        for x in d.get("cells", [])
        if x["concurrency"] == c and x["server"].startswith("nanoserve/")
    ]
    return cells[0].get("runs", []) if len(cells) == 1 else []


def tps(runs: list[dict]) -> list[float]:
    return [r["tokens_per_s"] for r in runs]


def stats(values: list[float]) -> dict:
    mean = statistics.fmean(values)
    return {
        "runs": len(values),
        "mean": mean,
        "min": min(values),
        "max": max(values),
        "spread_pct": 100 * (max(values) - min(values)) / mean,
    }


def apart(a: dict, b: dict) -> bool:
    """Min-max ranges that do not overlap, bench.compare's noise rule."""
    return a["min"] > b["max"] or b["min"] > a["max"]


def gpu_during(runs: list[dict]) -> dict | None:
    """The GPU over these runs, from each run's in-run samples."""
    ds = [r["gpu_during"] for r in runs if r.get("gpu_during")]
    if not ds:
        return None
    seen = sorted({n for d in ds for n in d["throttle_seen"]})
    return {
        "runs_sampled": len(ds),
        "sm_mhz_min": min(d["sm_mhz_min"] for d in ds),
        "sm_mhz_max": max(d["sm_mhz_max"] for d in ds),
        "temp_c_max": max(d["temp_c_max"] for d in ds),
        "throttle_seen": seen,
        "runs_slowed": sum(1 for d in ds if d.get("throttle_share")),
    }


def headline(out_dir: str, missing: list) -> dict:
    res: dict = {}
    for o in ORDERS:
        d = _load(os.path.join(out_dir, f"headline_{o}.json"))
        for c in (8, 32):
            ns = runs_of(d, NANOSERVE_PREFIX, c)
            vl = runs_of(d, "vllm/cuda", c)
            if not ns or not vl:
                missing.append(f"headline_{o} c{c}")
                continue
            a, b = stats(tps(ns)), stats(tps(vl))
            res.setdefault(str(c), {})[o] = {
                "nanoserve_prefix": a | {"gpu": gpu_during(ns)},
                "vllm": b | {"gpu": gpu_during(vl)},
                "ratio": a["mean"] / b["mean"],
                "apart": apart(a, b),
            }
    return res


def ablate(out_dir: str, missing: list) -> dict:
    names = sorted(
        {
            os.path.basename(p)[len("ablate_") : -len("_a.json")]
            for p in glob.glob(os.path.join(out_dir, "ablate_*_[ab].json"))
        }
    )
    res: dict = {}
    for n in names:
        for c in (8, 32):
            per_block = {}
            for blk in BLOCKS:
                runs = nanoserve_runs(
                    _load(os.path.join(out_dir, f"ablate_{n}_{blk}.json")), c
                )
                if runs:
                    per_block[blk] = runs
                else:
                    missing.append(f"ablate_{n}_{blk} c{c}")
            if not per_block:
                continue
            pooled = [r for blk in per_block.values() for r in blk]
            res.setdefault(n, {})[str(c)] = stats(tps(pooled)) | {
                "block_mean": {
                    b: statistics.fmean(tps(r)) for b, r in per_block.items()
                },
                "gpu": gpu_during(pooled),
            }
    ref = res.get(ABLATE_REF, {})
    for n, by_c in res.items():
        if n == ABLATE_REF:
            continue
        for c, x in by_c.items():
            if c not in ref:
                continue
            r = ref[c]
            signs = {
                (x["block_mean"][b] > r["block_mean"][b])
                for b in BLOCKS
                if b in x["block_mean"] and b in r["block_mean"]
            }
            x["vs_full"] = {
                "ratio": x["mean"] / r["mean"],
                "apart": apart(x, r),
                # every block moved the same way against full
                "same_sign_in_every_block": len(signs) == 1
                and len(x["block_mean"]) == len(r["block_mean"]) == len(BLOCKS),
            }
    return res


def build(out_dir: str) -> dict:
    missing: list = []
    return {
        "setup": _load(os.path.join(out_dir, "setup.result.json")),
        "cuda": _load(os.path.join(out_dir, "cuda.result.json")),
        "headline": headline(out_dir, missing),
        "ablate": ablate(out_dir, missing),
        "missing": missing,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out_dir")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    s = build(a.out_dir)
    path = a.out or os.path.join(a.out_dir, "summary.json")
    with open(path, "w") as f:
        json.dump(s, f, indent=1)
        f.write("\n")
    for c, by_o in s["headline"].items():
        for o, x in by_o.items():
            print(
                f"headline c{c} {o}: nanoserve+prefix / vLLM = {x['ratio']:.3f}"
                f"{'' if x['apart'] else ' (ranges overlap)'}"
            )
    for n, by_c in s["ablate"].items():
        for c, x in by_c.items():
            v = x.get("vs_full")
            tail = (
                f" = {v['ratio']:.3f} of full{'' if v['apart'] else ' (overlap)'}"
                if v
                else ""
            )
            print(f"ablate {n} c{c}: {x['mean']:.1f} tok/s{tail}")
    if s["missing"]:
        print("missing:", ", ".join(s["missing"]))
    print("wrote", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
