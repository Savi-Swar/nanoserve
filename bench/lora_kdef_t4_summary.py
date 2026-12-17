"""Score the T4 session of the delta kernel as the graphed LoRA default
(scripts/kaggle_lora_kdef.py) against its prediction (docs/lora_kdef_t4.md).

Reads one session's out directory: setup.result.json, tests.result.json,
graphs.result.json (the study's rc) and the study file
(lora_study_t4_kdef.json). Items 1 to 7 and the row are the doc's: costs are
the study's own cost_vs_base fractions (the doc's bands are percentages of
the same), band edges are inclusive, and the row is met when item 1 holds
and the mixed_k and hotswap_k costs are both under 5.0%, missed when item 1
holds and either is 5.0% or more, and not called when item 1 fails.

A condition's clock is the mean over its timed runs of the run's mean SM
clock (env.row_gates[i].gpu_during.sm_mhz_mean); a condition with a run
lacking that sample has no clock, and item 6 fails. Unscored, under "clock",
each condition's clock, mean power, throttle share and clock-adjusted cost
(one minus its tokens/s per MHz over the plain model's), and whether the
adjusted costs of mixed_k and hotswap_k are both under 5% while the measured
row is missed. A partial session (a file missing, an rc not 0) fails item 1
and is not called; nothing here raises on one.

    python -m bench.lora_kdef_t4_summary out --ref <12-char sha> \\
        --out results/lora_kdef_t4/summary.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics

STUDY_JSON = "lora_study_t4_kdef.json"
PARTS = ("graphs",)
SETUP_RCS = ("rc_uv", "rc_clone", "rc_checkout", "rc_sync")
CONDITIONS = ("base", "idle", "mixed", "hotswap", "idle_k", "mixed_k", "hotswap_k")
KERNEL_ARMS = ("idle_k", "mixed_k", "hotswap_k")
# the session as written (the doc's step 3)
ARGS = {
    "graphs": True,
    "kernel_ab": True,
    "batch": 32,
    "runs": 5,
    "model": "Qwen/Qwen2.5-1.5B-Instruct",
}
KERNEL_CFG = {"block_k": 256, "block_n": 256, "n_split": 0, "num_warps": 4}

# the prediction (docs/lora_kdef_t4.md), as fractions
IDLE_K = (0.03, 0.08)  # item 2
MIXED_K = (0.04, 0.08)  # item 3
HOTSWAP_K = (0.06, 0.11)  # item 4
IDLE_MIN = 0.15  # item 5
TARGET = 0.05  # the row: both of mixed_k and hotswap_k under 5.0%


def _load(path: str) -> dict | None:
    try:
        with open(path) as f:
            d = json.load(f)
    except (OSError, ValueError):
        return None
    return d if isinstance(d, dict) else None


def _num(v) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return float(v) if math.isfinite(v) else None


def _in(v, band) -> bool:
    return v is not None and band[0] <= v <= band[1]


def _d(x) -> dict:
    return x if isinstance(x, dict) else {}


def _mean(xs: list) -> float | None:
    """The mean, or None when there is none or any value is missing."""
    return None if not xs or None in xs else statistics.fmean(xs)


def conditions(study: dict | None) -> dict:
    """{condition: {mean, cost, graph, eager}} from the study file."""
    out = {}
    for c, r in _d(_d(study).get("conditions")).items():
        r = _d(r)
        steps = _d(r.get("decode_steps"))
        out[c] = {
            "mean": _num(r.get("mean")),
            "cost": _num(r.get("cost_vs_base")),
            "graph": _num(steps.get("graph")),
            "eager": _num(steps.get("eager")),
        }
    return out


def samples(study: dict | None) -> dict:
    """{condition: {mhz, power_w, throttle_share, runs}}: each the mean over
    the condition's timed runs of that run's gpu_during value, None if a run
    lacks it. Each run of a condition must have one entry in env.row_gates,
    for runs 0 to args.runs - 1; otherwise every value is None."""
    s = _d(study)
    runs = _d(s.get("args")).get("runs")
    want = list(range(runs)) if isinstance(runs, int) and runs > 0 else None
    gates = _d(s.get("env")).get("row_gates")
    by: dict = {}
    for g in gates if isinstance(gates, list) else []:
        g = _d(g)
        if isinstance(g.get("cond"), str):
            by.setdefault(g["cond"], []).append(g)
    out = {}
    for c in dict.fromkeys([*CONDITIONS, *by]):
        gs = by.get(c, [])
        idx = [g.get("run") for g in gs]
        idx = [i if isinstance(i, int) and not isinstance(i, bool) else -1 for i in idx]
        whole = want is not None and sorted(idx) == want

        def mean(key):
            return _mean([_num(_d(g.get("gpu_during")).get(key)) for g in gs])

        out[c] = {
            "mhz": mean("sm_mhz_mean") if whole else None,
            "power_w": mean("power_w_mean") if whole else None,
            "throttle_share": mean("throttle_share") if whole else None,
            "runs": len(gs),
        }
    return out


def session(out_dir: str) -> dict:
    j = lambda n: _load(os.path.join(out_dir, n))  # noqa: E731
    setup = j("setup.result.json") or {}
    tests = j("tests.result.json")
    graphs = j("graphs.result.json")
    study = j(STUDY_JSON)
    st = _d(study)
    return {
        "setup": {
            k: setup.get(k)
            for k in ("sha", "dirty", *SETUP_RCS, "torch", "triton", "gpu", "nproc")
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
            for k in ("git", "git_dirty", "graphs_captured", "lora_kernel_cfg")
        },
        "conditions": conditions(study),
        "gpu": samples(study),
    }


def item_1(s: dict, ref: str) -> dict:
    """The session ran as written: the pinned commit, a clean tree, the CUDA
    tests passed, the study rc 0 with its file and "valid": true, run as the
    doc writes it (flags, model, kernel config), with all seven conditions
    and their numbers."""
    st = s["setup"]
    sha = st.get("sha")
    t = s["tests"] or {}
    c = s["conditions"]
    checks = {
        "sha": bool(ref) and isinstance(sha, str) and sha.startswith(ref),
        "clean": st.get("dirty") == "",
        "setup_rc": all(st.get(k) == 0 for k in SETUP_RCS),
        "tests": t.get("ok") is True and t.get("rc") == 0,
        "rc": s["rc"] == 0,
        "file": s["present"],
        "valid": s["valid"] is True,
        "as_written": s["args"] == ARGS and s["env"]["lora_kernel_cfg"] == KERNEL_CFG,
        "conditions": set(c) == set(CONDITIONS)
        and all(c[k]["mean"] is not None and c[k]["cost"] is not None for k in c),
    }
    return {"hit": all(checks.values()), "checks": checks}


def _cost(s: dict, c: str):
    return (s["conditions"].get(c) or {}).get("cost")


def row(s: dict, one: dict) -> dict:
    """The doc's rule for the row, on the kernel arms' measured costs."""
    mk, hk = _cost(s, "mixed_k"), _cost(s, "hotswap_k")
    if not one["hit"] or mk is None or hk is None:
        return {"row": "not called", "mixed_k": mk, "hotswap_k": hk}
    met = mk < TARGET and hk < TARGET
    return {"row": "met" if met else "missed", "mixed_k": mk, "hotswap_k": hk}


def item_6(s: dict) -> dict:
    """Each kernel arm's clock below the plain model's; a missing clock
    fails it."""
    mhz = {c: s["gpu"][c]["mhz"] for c in ("base", *KERNEL_ARMS)}
    b = mhz["base"]
    hit = b is not None and all(mhz[k] is not None and mhz[k] < b for k in KERNEL_ARMS)
    return {"hit": hit, "mhz": mhz}


def items(s: dict, ref: str) -> tuple[dict, dict]:
    one = item_1(s, ref)
    rw = row(s, one)
    ik, mk = _cost(s, "idle_k"), _cost(s, "mixed_k")
    hk, idle = _cost(s, "hotswap_k"), _cost(s, "idle")
    return {
        "1": one,
        "2": {"hit": _in(ik, IDLE_K), "idle_k": ik},
        "3": {"hit": _in(mk, MIXED_K), "mixed_k": mk},
        "4": {"hit": _in(hk, HOTSWAP_K), "hotswap_k": hk},
        "5": {"hit": idle is not None and idle >= IDLE_MIN, "idle": idle},
        "6": item_6(s),
        "7": {"hit": rw["row"] == "missed", "row": rw["row"]},
    }, rw


def adjusted_cost(tps: float | None, mhz: float | None, tps_base, mhz_base):
    """One minus the condition's tokens/s per MHz over the plain model's."""
    if None in (tps, mhz, tps_base, mhz_base) or mhz <= 0 or mhz_base <= 0:
        return None
    if tps_base <= 0:
        return None
    return 1 - (tps / mhz) / (tps_base / mhz_base)


def clock(s: dict, rw: dict) -> dict:
    """Unscored: per condition its clock, mean power, throttle share, the
    measured cost and the clock-adjusted one; and the doc's sentence."""
    c, g = s["conditions"], s["gpu"]
    tb = (c.get("base") or {}).get("mean")
    mb = g["base"]["mhz"]
    per = {}
    for k in CONDITIONS:
        x = g[k]
        per[k] = {
            "mhz": x["mhz"],
            "power_w": x["power_w"],
            "throttle_share": x["throttle_share"],
            "cost": (c.get(k) or {}).get("cost"),
            "adjusted_cost": adjusted_cost(
                (c.get(k) or {}).get("mean"), x["mhz"], tb, mb
            ),
        }
    am, ah = per["mixed_k"]["adjusted_cost"], per["hotswap_k"]["adjusted_cost"]
    under = am is not None and ah is not None and am < TARGET and ah < TARGET
    return {
        "conditions": per,
        "adjusted_under_5_while_measured_not": under and rw["row"] == "missed",
    }


def summarize(out_dir: str, ref: str) -> dict:
    s = session(out_dir)
    it, rw = items(s, ref)
    return {"ref": ref, "items": it, "row": rw, "clock": clock(s, rw), "session": s}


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
                "adjusted_under_5_while_measured_not": res["clock"][
                    "adjusted_under_5_while_measured_not"
                ],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
