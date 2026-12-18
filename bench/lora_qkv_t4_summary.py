"""Score the T4 session of the LoRA delta kernel's fixed-cost levers
(scripts/kaggle_lora_qkv.py) against its prediction (docs/lora_qkv_t4.md).

Reads one session's out directory: setup.result.json, tests.result.json,
graphs.result.json (the study's rc) and the study file
(lora_study_t4_qkv.json). Items 1 to 7 and the row are the doc's.

- A cost is the study's cost_vs_base fraction; the doc's bands are
  percentages of the same.
- A paired gain of X over Y: the mean over runs of 100 * (X tok/s / Y tok/s
  in the same run - 1), in points. Per MHz: each run's tok/s over that
  run's timed-part mean SM clock (env.row_gates[i].gpu_timed.sm_mhz_mean).
- An arm's timed clock: the mean over its runs of that clock.
- Band edges are inclusive; "at least" is inclusive, "under" strict.
- The row is met when item 1 holds and the mixed_kq and hotswap_katq costs
  are both under 5.0%, missed when item 1 holds and either is 5.0% or
  more, and not called when item 1 fails.

Each condition's window and timed-part clock and power are reported
unscored. A partial session (a file missing, an rc not 0) fails item 1 and
is not called; nothing here raises on one.

    python -m bench.lora_qkv_t4_summary out --ref <12-char sha> \\
        --out results/lora_qkv_t4/summary.json
"""

from __future__ import annotations

import argparse
import json
import os

from bench.lora_kdef_t4_summary import _d, _in, _load, _mean, _num
from bench.lora_swap_t4_summary import host, per_run

STUDY_JSON = "lora_study_t4_qkv.json"
SETUP_RCS = ("rc_uv", "rc_clone", "rc_checkout", "rc_sync")
SWAP_ARMS = ("hotswap_k", "hotswap_kt", "hotswap_ka", "hotswap_kat")
FIXED_ARMS = ("idle_ks", "mixed_kq", "hotswap_kq", "hotswap_katq")
FUSED_ARMS = ("mixed_kq", "hotswap_kq", "hotswap_katq")
SWAPPING = (*SWAP_ARMS, "hotswap_kq", "hotswap_katq")
CONDITIONS = (
    "base",
    "idle",
    "mixed",
    "hotswap",
    "idle_k",
    "mixed_k",
    *SWAP_ARMS,
    *FIXED_ARMS,
)
# the session as written (the doc's step 3)
ARGS = {
    "graphs": True,
    "kernel_ab": True,
    "swap_ab": True,
    "fixed_ab": True,
    "only": None,
    "batch": 32,
    "runs": 14,
    "adapters": 50,
    "rank": 16,
    "swap_every": 8,
    "max_tokens": 128,
    "model": "Qwen/Qwen2.5-1.5B-Instruct",
}
KERNEL_CFG = {"block_k": 256, "block_n": 256, "n_split": 0, "num_warps": 4}
QKV_CFG = {"block_k": 512, "block_n": 256, "q_split": 0, "num_warps": 4}
SWAPS = 15  # (128 tokens: 127 decode steps) // 8

# the prediction (docs/lora_qkv_t4.md)
IDLE_KS = (-0.010, 0.010)  # item 2, cost
SKIP_GAIN = (2.0, 5.5)  # item 2, points over idle_k, positive in every run
FUSE_GAIN = (0.2, 1.5)  # item 3, points over mixed_k
FUSE_POSITIVE = 10  # item 3, runs of 14 with a positive gain
MIXED_KQ = (0.038, 0.060)  # item 4
SWAP_GAIN = (0.0, 1.5)  # item 5, points over hotswap_kat
KATQ = (0.040, 0.066)  # item 5
SKIP_CLOCK = 25.0  # item 6, MHz from base
FUSE_CLOCK = 30.0  # item 6, MHz from mixed_k
FUSE_PER_MHZ = 0.1  # item 6, points
TARGET = 0.05  # the row: mixed_kq and hotswap_katq both under 5.0%


def timed_clocks(study: dict | None) -> dict:
    """{condition: [timed-part mean SM clock of run 0, 1, ...]}, or None for
    a condition without exactly one record per run 0..runs-1, each with a
    clock."""
    s = _d(study)
    n = _d(s.get("args")).get("runs")
    gates = _d(s.get("env")).get("row_gates")
    by: dict = {}
    for g in gates if isinstance(gates, list) else []:
        g = _d(g)
        if isinstance(g.get("cond"), str):
            by.setdefault(g["cond"], []).append(g)
    out = {}
    for c, gs in by.items():
        runs = [g.get("run") for g in gs]
        ok = (
            isinstance(n, int)
            and not isinstance(n, bool)
            and all(isinstance(r, int) and not isinstance(r, bool) for r in runs)
            and sorted(runs) == list(range(n))
        )
        if not ok:
            out[c] = None
            continue
        by_run = {g["run"]: _num(_d(g.get("gpu_timed")).get("sm_mhz_mean")) for g in gs}
        xs = [by_run[r] for r in range(n)]
        out[c] = None if None in xs or 0.0 in xs else xs
    return out


def gain(tps: dict, x: str, y: str, mhz: dict | None = None) -> dict | None:
    """{"runs": [points], "mean": points} of x over y paired by run; per MHz
    when mhz (timed_clocks) is given. None where a list is missing."""
    a, b = tps.get(x), tps.get(y)
    if a is None or b is None:
        return None
    if mhz is not None:
        fa, fb = mhz.get(x), mhz.get(y)
        if fa is None or fb is None:
            return None
        a = [t / f for t, f in zip(a, fa)]
        b = [t / f for t, f in zip(b, fb)]
    runs = [100.0 * (p / q - 1.0) for p, q in zip(a, b)]
    return {"runs": runs, "mean": _mean(runs)}


def power_timed(study: dict | None) -> dict:
    """{condition: mean timed-part power over its runs} (unscored)."""
    by: dict = {}
    for g in _d(_d(study).get("env")).get("row_gates") or []:
        g = _d(g)
        if isinstance(g.get("cond"), str):
            by.setdefault(g["cond"], []).append(
                _num(_d(g.get("gpu_timed")).get("power_w_mean"))
            )
    return {c: _mean(xs) for c, xs in by.items()}


def session(out_dir: str) -> dict:
    j = lambda n: _load(os.path.join(out_dir, n))  # noqa: E731
    setup = j("setup.result.json") or {}
    tests = j("tests.result.json")
    graphs = j("graphs.result.json")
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
            "qkv": _num(launches.get("qkv")),
            "qkv_reference": _num(launches.get("qkv_reference")),
        }
    tps = per_run(study)
    mhz = timed_clocks(study)
    pairs = {
        "idle_ks/idle_k": ("idle_ks", "idle_k"),
        "mixed_kq/mixed_k": ("mixed_kq", "mixed_k"),
        "hotswap_katq/hotswap_kat": ("hotswap_katq", "hotswap_kat"),
        "hotswap_kq/hotswap_k": ("hotswap_kq", "hotswap_k"),
    }
    return {
        "setup": {
            k: setup.get(k)
            for k in ("sha", "dirty", *SETUP_RCS, "torch", "triton", "gpu")
        },
        "tests": None
        if tests is None
        else {k: tests.get(k) for k in ("rc", "ok", "last", "failed")},
        "rc": None if graphs is None else graphs.get("rc"),
        "present": study is not None,
        "valid": st.get("valid"),
        "invalid_reason": st.get("invalid_reason"),
        "args": {k: _d(st.get("args")).get(k) for k in ARGS},
        "env": {
            k: _d(st.get("env")).get(k)
            for k in (
                "git",
                "git_dirty",
                "graphs_captured",
                "lora_kernel_cfg",
                "lora_qkv_cfg",
            )
        },
        "swaps_per_run": st.get("swaps_per_run"),
        "conditions": conds,
        "gains": {k: gain(tps, *v) for k, v in pairs.items()},
        "gains_per_mhz": {k: gain(tps, *v, mhz) for k, v in pairs.items()},
        "timed_mhz": {c: None if v is None else _mean(v) for c, v in mhz.items()},
        "timed_power_w": power_timed(study),
        "host": host(study),
    }


def item_1(s: dict, ref: str) -> dict:
    """The session ran as written: the pinned commit, a clean tree, the CUDA
    tests passed, the study rc 0 with its file and "valid": true, run as the
    doc writes it, all fourteen conditions with their numbers, the fused
    arms on the fused kernel and never its fallback (the others on
    neither), idle_ks on the all-base recording every step, every swapping
    arm's timed run with 15 swaps and 15 loads, and a timed-part clock for
    every run."""
    st = s["setup"]
    sha = st.get("sha")
    t = s["tests"] or {}
    c = s["conditions"]
    h = s["host"]
    checks = {
        "sha": bool(ref) and isinstance(sha, str) and sha.startswith(ref),
        "clean": st.get("dirty") == "",
        "setup_rc": all(st.get(k) == 0 for k in SETUP_RCS),
        "tests": t.get("ok") is True and t.get("rc") == 0,
        "rc": s["rc"] == 0,
        "file": s["present"],
        "valid": s["valid"] is True,
        "as_written": s["args"] == ARGS
        and s["env"]["lora_kernel_cfg"] == KERNEL_CFG
        and s["env"]["lora_qkv_cfg"] == QKV_CFG,
        "conditions": set(c) == set(CONDITIONS)
        and all(c[k]["mean"] is not None and c[k]["cost"] is not None for k in c),
        "fused": set(c) == set(CONDITIONS)
        and all(
            (c[k]["qkv"] or 0) > 0 if k in FUSED_ARMS else c[k]["qkv"] == 0
            for k in CONDITIONS
        )
        and all(c[k]["qkv_reference"] == 0 for k in CONDITIONS),
        "skip": c.get("idle_ks", {}).get("alt") is not None
        and c["idle_ks"]["alt"] == c["idle_ks"]["graph"]
        and (c["idle_ks"]["graph"] or 0) > 0,
        "swaps": s["swaps_per_run"] == SWAPS
        and all(
            h.get(a) is not None and h[a]["loads"] == [SWAPS] * ARGS["runs"]
            for a in SWAPPING
        ),
        "clock": set(s["timed_mhz"]) == set(CONDITIONS)
        and all(v is not None for v in s["timed_mhz"].values()),
    }
    return {"hit": all(checks.values()), "checks": checks}


def _cost(s: dict, c: str):
    return _d(s["conditions"].get(c)).get("cost")


def _g(s: dict, key: str, per_mhz: bool = False):
    g = (s["gains_per_mhz"] if per_mhz else s["gains"]).get(key)
    return g


def row(s: dict, one: dict) -> dict:
    kq, katq = _cost(s, "mixed_kq"), _cost(s, "hotswap_katq")
    if not one["hit"] or kq is None or katq is None:
        return {"row": "not called", "mixed_kq": kq, "hotswap_katq": katq}
    met = kq < TARGET and katq < TARGET
    return {"row": "met" if met else "missed", "mixed_kq": kq, "hotswap_katq": katq}


def _within(a, b, d) -> bool:
    return a is not None and b is not None and abs(a - b) <= d


def items(s: dict, ref: str) -> tuple[dict, dict]:
    one = item_1(s, ref)
    skip = _g(s, "idle_ks/idle_k")
    fuse = _g(s, "mixed_kq/mixed_k")
    swap = _g(s, "hotswap_katq/hotswap_kat")
    fuse_mhz = _g(s, "mixed_kq/mixed_k", per_mhz=True)
    mhz = s["timed_mhz"]
    rw = row(s, one)
    it = {
        "1": one,
        "2": {
            "hit": _in(_cost(s, "idle_ks"), IDLE_KS)
            and skip is not None
            and _in(skip["mean"], SKIP_GAIN)
            and all(x > 0 for x in skip["runs"]),
            "idle_ks": _cost(s, "idle_ks"),
            "gain": None if skip is None else skip["mean"],
            "positive_runs": None if skip is None else sum(x > 0 for x in skip["runs"]),
        },
        "3": {
            "hit": fuse is not None
            and _in(fuse["mean"], FUSE_GAIN)
            and sum(x > 0 for x in fuse["runs"]) >= FUSE_POSITIVE,
            "gain": None if fuse is None else fuse["mean"],
            "positive_runs": None if fuse is None else sum(x > 0 for x in fuse["runs"]),
        },
        "4": {
            "hit": _in(_cost(s, "mixed_kq"), MIXED_KQ),
            "mixed_kq": _cost(s, "mixed_kq"),
        },
        "5": {
            "hit": swap is not None
            and _in(swap["mean"], SWAP_GAIN)
            and _in(_cost(s, "hotswap_katq"), KATQ),
            "gain": None if swap is None else swap["mean"],
            "hotswap_katq": _cost(s, "hotswap_katq"),
        },
        "6": {
            "hit": _within(mhz.get("idle_ks"), mhz.get("base"), SKIP_CLOCK)
            and _within(mhz.get("mixed_kq"), mhz.get("mixed_k"), FUSE_CLOCK)
            and fuse_mhz is not None
            and fuse_mhz["mean"] >= FUSE_PER_MHZ,
            "idle_ks_minus_base_mhz": None
            if None in (mhz.get("idle_ks"), mhz.get("base"))
            else mhz["idle_ks"] - mhz["base"],
            "mixed_kq_minus_mixed_k_mhz": None
            if None in (mhz.get("mixed_kq"), mhz.get("mixed_k"))
            else mhz["mixed_kq"] - mhz["mixed_k"],
            "per_mhz_gain": None if fuse_mhz is None else fuse_mhz["mean"],
        },
        "7": {"hit": rw["row"] == "missed", "row": rw["row"]},
    }
    return it, rw


def clock(s: dict) -> dict:
    """Unscored: each condition's timed-part mean SM clock and power."""
    return {
        c: {
            "timed_mhz": s["timed_mhz"].get(c),
            "timed_power_w": s["timed_power_w"].get(c),
        }
        for c in CONDITIONS
    }


def summarize(out_dir: str, ref: str) -> dict:
    s = session(out_dir)
    it, rw = items(s, ref)
    return {"ref": ref, "items": it, "row": rw, "clock": clock(s), "session": s}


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
