"""Score the T4 session of the hot-swap arms (scripts/kaggle_lora_swap.py)
against its prediction (docs/lora_swap_t4.md).

Reads one session's out directory: setup.result.json, tests.result.json,
graphs.result.json (the study's rc) and the study file
(lora_study_t4_swap.json). Items 1 to 8 and the row are the doc's.

- A cost is the study's cost_vs_base fraction; the doc's bands are
  percentages of the same.
- An arm's swap gap is paired by run: the mean over runs of
  100 * (1 - arm tok/s / mixed_k tok/s in the same run), in points.
- Host time per swap: the mean over an arm's runs of its swap_host seconds,
  in ms over the swaps in a run. For apply_pending() it is the excess over
  mixed_k's mean, since mixed_k applies every step and swaps nothing.
- Band edges are inclusive. "Under" and "below" are strict.
- The row is met when item 1 holds and the mixed_k and hotswap_kat costs
  are both under 5.0%, missed when item 1 holds and either is 5.0% or
  more, and not called when item 1 fails.

Each condition's clock and power are reported unscored. A partial session
(a file missing, an rc not 0) fails item 1 and is not called; nothing here
raises on one.

    python -m bench.lora_swap_t4_summary out --ref <12-char sha> \\
        --out results/lora_swap_t4/summary.json
"""

from __future__ import annotations

import argparse
import json
import os

from bench.lora_kdef_t4_summary import _d, _in, _load, _mean, _num, samples

STUDY_JSON = "lora_study_t4_swap.json"
SETUP_RCS = ("rc_uv", "rc_clone", "rc_checkout", "rc_sync")
SWAP_ARMS = ("hotswap_k", "hotswap_kt", "hotswap_ka", "hotswap_kat")
CONDITIONS = ("base", "idle", "mixed", "hotswap", "idle_k", "mixed_k", *SWAP_ARMS)
# the session as written (the doc's step 3)
ARGS = {
    "graphs": True,
    "kernel_ab": True,
    "swap_ab": True,
    "batch": 32,
    "runs": 10,
    "adapters": 50,
    "rank": 16,
    "swap_every": 8,
    "max_tokens": 128,
    "model": "Qwen/Qwen2.5-1.5B-Instruct",
}
KERNEL_CFG = {"block_k": 256, "block_n": 256, "n_split": 0, "num_warps": 4}
SWAPS = 15  # (128 tokens: 127 decode steps) // 8

# the prediction (docs/lora_swap_t4.md)
GAP_K = (1.8, 3.8)  # item 2, points
GAP_KAT_MAX = 1.0  # item 3, points
LEVER_MIN = 0.4  # item 4, points below hotswap_k's gap
APPLY_K_MIN = 1.0  # item 5, ms per swap
APPLY_KA_UNDER = 0.3  # item 5, ms per swap
LOAD_K = (1.0, 8.0)  # item 5, ms per swap
MIXED_K = (0.045, 0.085)  # item 6
KT = (0.055, 0.095)  # item 7
KAT = (0.045, 0.090)  # item 7
TARGET = 0.05  # the row: mixed_k and hotswap_kat both under 5.0%


def _runs_of(study: dict) -> int | None:
    r = _d(study.get("args")).get("runs")
    return r if isinstance(r, int) and not isinstance(r, bool) and r > 0 else None


def per_run(study: dict | None) -> dict:
    """{condition: [tok/s of run 0, 1, ...]}, or None for a condition whose
    list is not one finite number per run."""
    s = _d(study)
    n = _runs_of(s)
    out = {}
    for c, r in _d(s.get("conditions")).items():
        xs = _d(r).get("tok_s")
        xs = [_num(x) for x in xs] if isinstance(xs, list) else []
        ok = n is not None and len(xs) == n and None not in xs and 0.0 not in xs
        out[c] = xs if ok else None
    return out


def gaps(study: dict | None) -> dict:
    """{arm: {"runs": [points], "mean": points}} for each swap arm, paired
    with mixed_k by run; None where either list is missing."""
    tps = per_run(study)
    mk = tps.get("mixed_k")
    out = {}
    for arm in SWAP_ARMS:
        xs = tps.get(arm)
        if mk is None or xs is None:
            out[arm] = None
            continue
        runs = [100.0 * (1.0 - x / m) for x, m in zip(xs, mk)]
        out[arm] = {"runs": runs, "mean": _mean(runs)}
    return out


def host(study: dict | None) -> dict:
    """{condition: {load_ms, apply_ms, loads}}: means over the condition's
    timed runs of swap_host (seconds as ms); loads is the list per run.
    {condition: None} when a run lacks the record or the runs are not
    0..runs-1."""
    s = _d(study)
    n = _runs_of(s)
    gates = _d(s.get("env")).get("row_gates")
    by: dict = {}
    for g in gates if isinstance(gates, list) else []:
        g = _d(g)
        if isinstance(g.get("cond"), str):
            by.setdefault(g["cond"], []).append(g)
    out = {}
    for c, gs in by.items():
        idx = sorted(g.get("run") if isinstance(g.get("run"), int) else -1 for g in gs)
        hs = [_d(g.get("swap_host")) for g in gs]
        load = [_num(h.get("load_s")) for h in hs]
        apply = [_num(h.get("apply_s")) for h in hs]
        loads = [h.get("loads") for h in hs]
        if n is None or idx != list(range(n)) or None in load or None in apply:
            out[c] = None
            continue
        out[c] = {
            "load_ms": 1e3 * _mean(load),
            "apply_ms": 1e3 * _mean(apply),
            "loads": loads,
        }
    return out


def per_swap(h: dict) -> dict:
    """{arm: {load_ms, apply_ms}} per swap; apply over mixed_k's."""
    mk = h.get("mixed_k")
    out = {}
    for arm in SWAP_ARMS:
        a = h.get(arm)
        if a is None or mk is None:
            out[arm] = None
            continue
        out[arm] = {
            "load_ms": a["load_ms"] / SWAPS,
            "apply_ms": (a["apply_ms"] - mk["apply_ms"]) / SWAPS,
        }
    return out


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
        conds[c] = {
            "mean": _num(r.get("mean")),
            "cost": _num(r.get("cost_vs_base")),
            "graph": _num(steps.get("graph")),
            "eager": _num(steps.get("eager")),
        }
    h = host(study)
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
        "swaps_per_run": st.get("swaps_per_run"),
        "conditions": conds,
        "gaps": gaps(study),
        "host": h,
        "per_swap": per_swap(h),
        "gpu": samples(study),
    }


def item_1(s: dict, ref: str) -> dict:
    """The session ran as written: the pinned commit, a clean tree, the CUDA
    tests passed, the study rc 0 with its file and "valid": true, run as the
    doc writes it, all ten conditions with their numbers and runs, and every
    timed run of a swap arm made 15 swaps and recorded 15 loads."""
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
        "as_written": s["args"] == ARGS and s["env"]["lora_kernel_cfg"] == KERNEL_CFG,
        "conditions": set(c) == set(CONDITIONS)
        and all(c[k]["mean"] is not None and c[k]["cost"] is not None for k in c),
        "paired": all(s["gaps"].get(a) is not None for a in SWAP_ARMS),
        "swaps": s["swaps_per_run"] == SWAPS
        and all(
            h.get(a) is not None and h[a]["loads"] == [SWAPS] * ARGS["runs"]
            for a in SWAP_ARMS
        )
        and h.get("mixed_k") is not None,
    }
    return {"hit": all(checks.values()), "checks": checks}


def _cost(s: dict, c: str):
    return _d(s["conditions"].get(c)).get("cost")


def _gap(s: dict, arm: str):
    g = s["gaps"].get(arm)
    return None if g is None else g["mean"]


def row(s: dict, one: dict) -> dict:
    mk, kat = _cost(s, "mixed_k"), _cost(s, "hotswap_kat")
    if not one["hit"] or mk is None or kat is None:
        return {"row": "not called", "mixed_k": mk, "hotswap_kat": kat}
    met = mk < TARGET and kat < TARGET
    return {"row": "met" if met else "missed", "mixed_k": mk, "hotswap_kat": kat}


def items(s: dict, ref: str) -> tuple[dict, dict]:
    one = item_1(s, ref)
    gk, gkt, gka, gkat = (_gap(s, a) for a in SWAP_ARMS)
    kat_runs = (s["gaps"].get("hotswap_kat") or {}).get("runs")
    k_runs = (s["gaps"].get("hotswap_k") or {}).get("runs")
    every = (
        kat_runs is not None
        and k_runs is not None
        and all(a < b for a, b in zip(kat_runs, k_runs))
    )
    ps = s["per_swap"]
    pk, pka = ps.get("hotswap_k"), ps.get("hotswap_ka")
    apply_k = None if pk is None else pk["apply_ms"]
    apply_ka = None if pka is None else pka["apply_ms"]
    load_k = None if pk is None else pk["load_ms"]
    rw = row(s, one)
    it = {
        "1": one,
        "2": {"hit": _in(gk, GAP_K), "gap_k": gk},
        "3": {
            "hit": gkat is not None and gkat <= GAP_KAT_MAX and every,
            "gap_kat": gkat,
            "below_k_every_run": every,
        },
        "4": {
            "hit": None not in (gk, gkt, gka)
            and gk - gkt >= LEVER_MIN
            and gk - gka >= LEVER_MIN,
            "kt_below_k": None if None in (gk, gkt) else gk - gkt,
            "ka_below_k": None if None in (gk, gka) else gk - gka,
        },
        "5": {
            "hit": apply_k is not None
            and apply_ka is not None
            and apply_k >= APPLY_K_MIN
            and apply_ka < APPLY_KA_UNDER
            and _in(load_k, LOAD_K),
            "apply_k_ms": apply_k,
            "apply_ka_ms": apply_ka,
            "load_k_ms": load_k,
        },
        "6": {"hit": _in(_cost(s, "mixed_k"), MIXED_K), "mixed_k": _cost(s, "mixed_k")},
        "7": {
            "hit": _in(_cost(s, "hotswap_kt"), KT)
            and _in(_cost(s, "hotswap_kat"), KAT),
            "hotswap_kt": _cost(s, "hotswap_kt"),
            "hotswap_kat": _cost(s, "hotswap_kat"),
        },
        "8": {"hit": rw["row"] == "missed", "row": rw["row"]},
    }
    return it, rw


def clock(s: dict) -> dict:
    """Unscored: each condition's mean SM clock and power over its runs."""
    return {
        c: {"mhz": g.get("mhz"), "power_w": g.get("power_w")}
        for c, g in s["gpu"].items()
        if c in CONDITIONS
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
