"""Score the T4 session of int8 LoRA adapter weights
(scripts/kaggle_lora_int8.py) against its prediction (docs/lora_int8_t4.md).

Reads one session's out directory: setup.result.json, tests.result.json,
graphs.result.json (the study's rc), quality.result.json (the quality
run's rc), the study file (lora_study_t4_int8.json) and the quality file
(lora_int8_quality_t4.json). Items 1 to 7 and the row are the doc's.

- A cost is the study's cost_vs_base fraction; the doc's bands are
  percentages of the same.
- A paired gain of X over Y: 100 * (X tok/s / Y tok/s in the same run - 1),
  in points, per run; its mean over all runs, and its mean over the runs
  in each order (X before Y in the run's rotation, and after).
- Band edges are inclusive; "at least" is inclusive, "under" strict.
- The row is met when items 1 and 6 hold and the mixed_k8 and hotswap_kat8
  costs are both under 5.0%; missed when item 1 holds and either cost is
  5.0% or more, or item 6 fails; not called when item 1 fails.

Each condition's timed-part clock and power, the host time of the swapping
arms and idle_ks's cost are reported unscored. A partial session (a file
missing, an rc not 0) fails item 1 and is not called; nothing here raises
on one.

    python -m bench.lora_int8_t4_summary out --ref <12-char sha> \\
        --out results/lora_int8_t4/summary.json
"""

from __future__ import annotations

import argparse
import json
import os

from bench.lora_kdef_t4_summary import _d, _in, _load, _mean, _num
from bench.lora_qkv_t4_summary import gain, power_timed, timed_clocks
from bench.lora_study import rotation
from bench.lora_swap_t4_summary import host, per_run

STUDY_JSON = "lora_study_t4_int8.json"
QUALITY_JSON = "lora_int8_quality_t4.json"
SETUP_RCS = ("rc_uv", "rc_clone", "rc_checkout", "rc_sync")
# the study's conditions in its rotation order (bench.lora_study.only)
CONDITIONS = ("base", "mixed_k", "hotswap_kat", "idle_ks", "mixed_k8", "hotswap_kat8")
INT8_ARMS = ("mixed_k8", "hotswap_kat8")
SWAPPING = ("hotswap_kat", "hotswap_kat8")
PAIRS = {"mixed": ("mixed_k8", "mixed_k"), "hotswap": ("hotswap_kat8", "hotswap_kat")}
# the session as written (the doc's step 3)
ARGS = {
    "graphs": True,
    "kernel_ab": True,
    "swap_ab": True,
    "fixed_ab": True,
    "int8_ab": True,
    "only": "mixed_k,hotswap_kat,idle_ks,mixed_k8,hotswap_kat8",
    "batch": 32,
    "runs": 18,
    "adapters": 50,
    "rank": 16,
    "swap_every": 8,
    "max_tokens": 128,
    "model": "Qwen/Qwen2.5-1.5B-Instruct",
}
QUALITY_ARGS = {
    "adapters": 50,
    "rank": 16,
    "tokens": 256,
    "std": 0.02,
    "model": "Qwen/Qwen2.5-1.5B-Instruct",
}
# both banks at the config each tuned to in the profile (16 warps; served: 4)
KERNEL_CFG = {"block_k": 256, "block_n": 256, "n_split": 0, "num_warps": 16}
SWAPS = 15  # (128 tokens: 127 decode steps) // 8

# the prediction (docs/lora_int8_t4.md)
MIXED_GAIN = (0.6, 1.8)  # item 2, points of mixed_k8 over mixed_k
SWAP_GAIN = (0.5, 2.2)  # item 3, points of hotswap_kat8 over hotswap_kat
MIXED_K8 = (0.034, 0.052)  # item 4, cost
KAT8 = (0.040, 0.058)  # item 5, cost
TOP1 = 0.995  # item 6, pooled top-1 agreement int8 vs fp16, at least
TOP1_MIN = 0.97  # item 6, every adapter's, at least
KL_SHARE = 0.002  # item 6, kl_int8 at most this share of kl_adapter
IDENTICAL = 20  # item 7, mixed_k8 rows of 32 with mixed_k's tokens, at least
TARGET = 0.05  # the row: mixed_k8 and hotswap_kat8 both under 5.0%


def first_in_order(x: str, y: str, runs: int) -> list[bool]:
    """Per run: does x run before y in that run's rotation?"""
    return [
        rotation(CONDITIONS, r).index(x) < rotation(CONDITIONS, r).index(y)
        for r in range(runs)
    ]


def ordered_gain(tps: dict, x: str, y: str, runs) -> dict | None:
    """gain(x over y) with its mean in each order: "first" over the runs
    where x ran before y, "second" over the others."""
    g = gain(tps, x, y)
    if g is None or not isinstance(runs, int) or len(g["runs"]) != runs:
        return None
    first = first_in_order(x, y, runs)
    return {
        **g,
        "first": _mean([v for v, f in zip(g["runs"], first) if f]),
        "second": _mean([v for v, f in zip(g["runs"], first) if not f]),
        "n_first": sum(first),
    }


def quality(q: dict | None) -> dict:
    p = _d(_d(q).get("pooled"))
    rows = _d(q).get("adapters")
    return {
        "present": q is not None,
        "args": {k: _d(_d(q).get("args")).get(k) for k in QUALITY_ARGS},
        "adapters": len(rows) if isinstance(rows, list) else None,
        **{
            k: _num(p.get(k))
            for k in (
                "top1_int8",
                "min_top1_int8",
                "top1_adapter",
                "kl_int8",
                "kl_adapter",
                "max_logit_diff",
            )
        },
    }


def session(out_dir: str) -> dict:
    j = lambda n: _load(os.path.join(out_dir, n))  # noqa: E731
    setup = j("setup.result.json") or {}
    tests = j("tests.result.json")
    graphs = j("graphs.result.json")
    qres = j("quality.result.json")
    study = j(STUDY_JSON)
    st = _d(study)
    conds = {}
    for c, r in _d(st.get("conditions")).items():
        r = _d(r)
        steps = _d(r.get("decode_steps"))
        launches = _d(r.get("delta_launches"))
        conds[c] = {
            "mean": _num(r.get("mean")),
            "cost": _num(r.get("cost_vs_base")),
            "graph": _num(steps.get("graph")),
            "eager": _num(steps.get("eager")),
            "alt": _num(steps.get("alt")),
            "kernel": _num(launches.get("kernel")),
            "reference": _num(launches.get("reference")),
            "int8": _num(launches.get("int8")),
        }
    tps = per_run(study)
    runs = _d(st.get("args")).get("runs")
    mhz = timed_clocks(study)
    agree = {}
    for c, v in _d(st.get("int8_vs_fp16")).items():
        v = _d(v)
        agree[c] = {k: v.get(k) for k in ("rows", "identical", "first_diff")}
    return {
        "setup": {
            k: setup.get(k)
            for k in ("sha", "dirty", *SETUP_RCS, "torch", "triton", "gpu")
        },
        "tests": None
        if tests is None
        else {k: tests.get(k) for k in ("rc", "ok", "last", "failed")},
        "rc": None if graphs is None else graphs.get("rc"),
        "quality_rc": None if qres is None else qres.get("rc"),
        "present": study is not None,
        "valid": st.get("valid"),
        "invalid_reason": st.get("invalid_reason"),
        "args": {k: _d(st.get("args")).get(k) for k in ARGS},
        "env": {
            k: _d(st.get("env")).get(k)
            for k in ("git", "git_dirty", "graphs_captured", "lora_kernel_cfg")
        },
        "slot_bytes": _d(st.get("env")).get("slot_bytes"),
        "swaps_per_run": st.get("swaps_per_run"),
        "tokens_stable": st.get("tokens_stable"),
        "agreement": agree,
        "conditions": conds,
        "gains": {k: ordered_gain(tps, *v, runs) for k, v in PAIRS.items()},
        "timed_mhz": {c: None if v is None else _mean(v) for c, v in mhz.items()},
        "timed_power_w": power_timed(study),
        "host": host(study),
        "quality": quality(j(QUALITY_JSON)),
    }


def item_1(s: dict, ref: str) -> dict:
    """The session ran as written: the pinned commit, a clean tree, the CUDA
    tests passed, the study rc 0 with its file and "valid": true, run as the
    doc writes it, all six conditions with their numbers, the int8 arms on
    the int8 kernel only and no other arm on it, every swapping arm's timed
    run with 15 swaps and 15 loads, every condition's tokens the same in
    every run, a timed-part clock for every run, and the quality run rc 0
    with its file, as written, for all 50 adapters."""
    st = s["setup"]
    sha = st.get("sha")
    t = s["tests"] or {}
    c = s["conditions"]
    h = s["host"]
    q = s["quality"]
    full = set(c) == set(CONDITIONS)
    checks = {
        "sha": bool(ref) and isinstance(sha, str) and sha.startswith(ref),
        "clean": st.get("dirty") == "",
        "setup_rc": all(st.get(k) == 0 for k in SETUP_RCS),
        "tests": t.get("ok") is True and t.get("rc") == 0,
        "rc": s["rc"] == 0,
        "file": s["present"],
        "valid": s["valid"] is True,
        "as_written": s["args"] == ARGS and s["env"]["lora_kernel_cfg"] == KERNEL_CFG,
        "conditions": full
        and all(c[k]["mean"] is not None and c[k]["cost"] is not None for k in c),
        "int8_kernel": full
        and all(
            (c[k]["int8"] or 0) > 0
            and c[k]["int8"] == c[k]["kernel"]
            and c[k]["reference"] == 0
            if k in INT8_ARMS
            else c[k]["int8"] == 0
            for k in CONDITIONS
        ),
        "swaps": s["swaps_per_run"] == SWAPS
        and all(
            h.get(a) is not None and h[a]["loads"] == [SWAPS] * ARGS["runs"]
            for a in SWAPPING
        ),
        "tokens_stable": isinstance(s["tokens_stable"], dict)
        and set(s["tokens_stable"]) == set(CONDITIONS)
        and all(v is True for v in s["tokens_stable"].values()),
        "clock": set(s["timed_mhz"]) == set(CONDITIONS)
        and all(v is not None for v in s["timed_mhz"].values()),
        "quality": s["quality_rc"] == 0
        and q["present"]
        and q["args"] == QUALITY_ARGS
        and q["adapters"] == QUALITY_ARGS["adapters"]
        and None not in (q["top1_int8"], q["min_top1_int8"], q["kl_int8"]),
    }
    return {"hit": all(checks.values()), "checks": checks}


def _cost(s: dict, c: str):
    return _d(s["conditions"].get(c)).get("cost")


def _gain_item(g: dict | None, band) -> dict:
    """The mean gain in the band, and in each order a mean that is also in
    it: the gain holds whichever arm runs first."""
    hit = (
        g is not None
        and _in(g["mean"], band)
        and _in(g["first"], band)
        and _in(g["second"], band)
    )
    return {
        "hit": hit,
        **(
            {"gain": None}
            if g is None
            else {k: g[k] for k in ("mean", "first", "second", "n_first")}
        ),
    }


def quality_hit(q: dict) -> bool:
    return (
        q["top1_int8"] is not None
        and q["top1_int8"] >= TOP1
        and q["min_top1_int8"] is not None
        and q["min_top1_int8"] >= TOP1_MIN
        and q["kl_int8"] is not None
        and q["kl_adapter"] is not None
        and q["kl_int8"] <= KL_SHARE * q["kl_adapter"]
    )


def row(s: dict, one: dict) -> dict:
    k8, kat8 = _cost(s, "mixed_k8"), _cost(s, "hotswap_kat8")
    out = {"mixed_k8": k8, "hotswap_kat8": kat8}
    if not one["hit"] or k8 is None or kat8 is None:
        return {"row": "not called", **out}
    met = k8 < TARGET and kat8 < TARGET and quality_hit(s["quality"])
    return {"row": "met" if met else "missed", **out}


def items(s: dict, ref: str, predicted_row: str) -> tuple[dict, dict]:
    one = item_1(s, ref)
    q = s["quality"]
    mixed = _d(s["agreement"].get("mixed_k8"))
    rw = row(s, one)
    it = {
        "1": one,
        "2": _gain_item(s["gains"]["mixed"], MIXED_GAIN),
        "3": _gain_item(s["gains"]["hotswap"], SWAP_GAIN),
        "4": {
            "hit": _in(_cost(s, "mixed_k8"), MIXED_K8),
            "mixed_k8": _cost(s, "mixed_k8"),
        },
        "5": {
            "hit": _in(_cost(s, "hotswap_kat8"), KAT8),
            "hotswap_kat8": _cost(s, "hotswap_kat8"),
        },
        "6": {
            "hit": quality_hit(q),
            **{
                k: q[k] for k in ("top1_int8", "min_top1_int8", "kl_int8", "kl_adapter")
            },
        },
        "7": {
            "hit": isinstance(mixed.get("identical"), int)
            and mixed.get("rows") == ARGS["batch"]
            and mixed["identical"] >= IDENTICAL,
            "identical": mixed.get("identical"),
            "rows": mixed.get("rows"),
        },
        "8": {"hit": rw["row"] == predicted_row, "row": rw["row"]},
    }
    return it, rw


def unscored(s: dict) -> dict:
    """Each condition's timed-part clock and power, the fp16 arms' and
    idle_ks's costs (fp16 at the tuned config, int8 aside), and the swapping
    arms' host time."""
    return {
        "clock": {
            c: {
                "timed_mhz": s["timed_mhz"].get(c),
                "timed_power_w": s["timed_power_w"].get(c),
            }
            for c in CONDITIONS
        },
        "idle_ks": _cost(s, "idle_ks"),
        "fp16": {c: _cost(s, c) for c in ("mixed_k", "hotswap_kat")},
        "host": {a: s["host"].get(a) for a in SWAPPING},
    }


PREDICTED_ROW = "met"


def summarize(out_dir: str, ref: str) -> dict:
    s = session(out_dir)
    it, rw = items(s, ref, PREDICTED_ROW)
    return {"ref": ref, "items": it, "row": rw, "unscored": unscored(s), "session": s}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out_dir")
    p.add_argument("--ref", required=True, help="the pinned commit's sha prefix")
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    res = summarize(a.out_dir, a.ref)
    if a.out:
        with open(a.out, "w") as f:
            f.write(json.dumps(res, indent=1) + "\n")
    print(
        json.dumps(
            {
                "items": {k: v["hit"] for k, v in res["items"].items()},
                "row": res["row"]["row"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
