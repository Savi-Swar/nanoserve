"""Score the multi-LoRA CUDA-graph session on a T4
(scripts/kaggle_lora_graphs.py) against its prediction (docs/lora_graphs_t4.md).

Reads one session's out directory: setup.result.json, tests.result.json,
graphs.result.json and eager.result.json (each part's rc) and the two study
files (lora_study_t4_graphs.json, lora_study_t4_eager.json). Items 1 to 7 and
the row are the doc's: costs are the study's own cost_vs_base fractions (the
doc's bands are percentages of the same), band edges are inclusive, and the
row is met when item 1 holds and the mixed_k and hotswap_k costs are both
under 5.0%, missed when item 1 holds and either is 5.0% or more, and not
called when item 1 fails. A partial session (a file missing, an rc not 0)
fails item 1 and is not called; nothing here raises on one.

    python -m bench.lora_graphs_t4_summary out --ref <12-char sha> \\
        --out results/lora_graphs_t4/summary.json
"""

from __future__ import annotations

import argparse
import json
import math
import os

GRAPHS_JSON = "lora_study_t4_graphs.json"
EAGER_JSON = "lora_study_t4_eager.json"
PARTS = ("graphs", "eager")
SETUP_RCS = ("rc_uv", "rc_clone", "rc_checkout", "rc_sync")
CONDITIONS = ("base", "idle", "mixed", "hotswap", "mixed_k", "hotswap_k")
# the session as written (the doc's steps 3 and 4)
ARGS = {
    "graphs": {"graphs": True, "kernel_ab": True, "batch": 32, "runs": 5},
    "eager": {"graphs": False, "kernel_ab": True, "batch": 32, "runs": 3},
}
KERNEL_CFG = {"block_k": 256, "block_n": 256, "n_split": 0, "num_warps": 4}

# the prediction (docs/lora_graphs_t4.md), as fractions
MIN_REPLAY = 0.95  # item 1: replayed share of each condition's timed steps
BASE_TOK_S = (900.0, 2000.0)  # item 2, graphed plain model, tokens/s
MIXED_K = (0.05, 0.15)  # item 3
HOTSWAP_K = (0.05, 0.18)  # item 4
MIXED = (0.08, 0.25)  # item 5
IDLE_MIN = 0.04  # item 6
TARGET = 0.05  # the row: both kernel arms under 5.0%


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


def _rc(d: dict | None):
    return None if d is None else d.get("rc")


def conditions(study: dict | None) -> dict:
    """{condition: {mean, cost, graph, eager, replay}} from one study file.
    decode_steps counts only the timed runs' steps (bench/lora_study.py adds
    run_once's counts for the timed runs, not the warm-up), and each counted
    step is a decode step: the prefill runs in state.add() before the loop,
    and the graph capture in the state's constructor before the timer. So
    graph/(graph + eager) is the share of the timed decode steps that
    replayed a graph."""
    out = {}
    for c, r in _d(_d(study).get("conditions")).items():
        r = _d(r)
        steps = _d(r.get("decode_steps"))
        g, e = _num(steps.get("graph")), _num(steps.get("eager"))
        total = None if g is None or e is None else g + e
        out[c] = {
            "mean": _num(r.get("mean")),
            "cost": _num(r.get("cost_vs_base")),
            "graph": g,
            "eager": e,
            "replay": g / total if total and total > 0 and g >= 0 else None,
        }
    return out


def session(out_dir: str) -> dict:
    j = lambda n: _load(os.path.join(out_dir, n))  # noqa: E731
    setup = j("setup.result.json") or {}
    tests = j("tests.result.json")
    studies = {"graphs": j(GRAPHS_JSON), "eager": j(EAGER_JSON)}
    return {
        "setup": {
            k: setup.get(k)
            for k in ("sha", "dirty", *SETUP_RCS, "torch", "triton", "gpu", "nproc")
        },
        "tests": None
        if tests is None
        else {k: tests.get(k) for k in ("rc", "ok", "last", "failed")},
        "rc": {p: _rc(j(f"{p}.result.json")) for p in PARTS},
        "present": {p: studies[p] is not None for p in PARTS},
        "args": {
            p: {k: _d(_d(studies[p]).get("args")).get(k) for k in ARGS[p]}
            for p in PARTS
        },
        "env": {
            p: {
                k: _d(_d(studies[p]).get("env")).get(k)
                for k in ("git", "git_dirty", "graphs_captured", "lora_kernel_cfg")
            }
            for p in PARTS
        },
        "conditions": {p: conditions(studies[p]) for p in PARTS},
    }


def item_1(s: dict, ref: str) -> dict:
    """The session ran as written: the pinned commit, a clean tree, the CUDA
    tests passed, both studies rc 0 with their files, each run as the doc
    writes it (flags, kernel config), and in every condition of the graphed
    study at least 95% of the timed decode steps replayed a graph."""
    st = s["setup"]
    sha = st.get("sha")
    t = s["tests"] or {}
    g = s["conditions"]["graphs"]
    replay = {c: (g.get(c) or {}).get("replay") for c in CONDITIONS}
    checks = {
        "sha": bool(ref) and isinstance(sha, str) and sha.startswith(ref),
        "clean": st.get("dirty") == "",
        "setup_rc": all(st.get(k) == 0 for k in SETUP_RCS),
        "tests": t.get("ok") is True and t.get("rc") == 0,
        "rc": all(s["rc"][p] == 0 for p in PARTS),
        "files": all(s["present"].values()),
        "as_written": all(
            s["args"][p] == ARGS[p] and s["env"][p]["lora_kernel_cfg"] == KERNEL_CFG
            for p in PARTS
        ),
        "conditions": set(g) == set(CONDITIONS)
        and all(g[c]["mean"] is not None and g[c]["cost"] is not None for c in g)
        and (s["conditions"]["eager"].get("base") or {}).get("mean") is not None,
        "replay": all(r is not None and r >= MIN_REPLAY for r in replay.values()),
    }
    return {"hit": all(checks.values()), "checks": checks, "replay": replay}


def _cost(s: dict, c: str):
    return (s["conditions"]["graphs"].get(c) or {}).get("cost")


def row(s: dict, one: dict) -> dict:
    """The doc's rule for the row, on the kernel arms of the graphed study."""
    mk, hk = _cost(s, "mixed_k"), _cost(s, "hotswap_k")
    if not one["hit"]:
        return {"row": "not called", "mixed_k": mk, "hotswap_k": hk}
    met = mk < TARGET and hk < TARGET
    return {"row": "met" if met else "missed", "mixed_k": mk, "hotswap_k": hk}


def items(s: dict, ref: str) -> tuple[dict, dict]:
    one = item_1(s, ref)
    rw = row(s, one)
    base_g = (s["conditions"]["graphs"].get("base") or {}).get("mean")
    base_e = (s["conditions"]["eager"].get("base") or {}).get("mean")
    mk, hk = _cost(s, "mixed_k"), _cost(s, "hotswap_k")
    mx, idle = _cost(s, "mixed"), _cost(s, "idle")
    return {
        "1": one,
        "2": {
            "hit": _in(base_g, BASE_TOK_S) and base_e is not None and base_g > base_e,
            "graphs_base_tok_s": base_g,
            "eager_base_tok_s": base_e,
        },
        "3": {"hit": _in(mk, MIXED_K), "mixed_k": mk},
        "4": {"hit": _in(hk, HOTSWAP_K), "hotswap_k": hk},
        "5": {
            "hit": _in(mx, MIXED) and mk is not None and mx > mk,
            "mixed": mx,
            "mixed_k": mk,
        },
        "6": {"hit": idle is not None and idle >= IDLE_MIN, "idle": idle},
        "7": {"hit": rw["row"] == "missed", "row": rw["row"]},
    }, rw


def summarize(out_dir: str, ref: str) -> dict:
    s = session(out_dir)
    it, rw = items(s, ref)
    return {"ref": ref, "items": it, "row": rw, "session": s}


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
