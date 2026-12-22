"""Score the T4 constrained-decoding session (docs/constrained_t4.md) from
its bundle's out/ directory: the items the prediction states, each a hit or
a miss, and the row call, by the rule stated before the run.

    python -m bench.constrained_t4_summary <out_dir> --ref <sha prefix> \\
        --out results/constrained_t4/summary.json
"""

from __future__ import annotations

import argparse
import json
import os

SUITE_JSON = "constrained_suite_t4.json"
HOST_JSON = "constrained_host_cost_t4.json"
SETUP_RCS = ("rc_uv", "rc_clone", "rc_checkout", "rc_sync")
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
# the suite as written: bench.constrained_suite's args in the result file
ARGS = {
    "model": MODEL,
    "device": "cuda",
    "engine": "paged_fused_graph",
    "cases": 1000,
    "seed": 0,
    "max_tokens": 160,
    "baseline": 0,
    "concurrency": 8,
    "max_batch": 8,
    "ab_rounds": 8,
    "ab_cases": 64,
    "host_cost": 0,
}
HOST_ARGS = {"model": MODEL, "host_cost": 200, "seed": 0, "max_tokens": 160}

# the prediction (docs/constrained_t4.md)
LENGTH_STOPS = (0, 10)  # item 3, outputs cut by max_tokens, of 1,000
RATIO = (0.45, 0.90)  # item 4, plain over constrained wall time, mean and each order
HOST_US = (300.0, 1600.0)  # item 5, the Kaggle CPU's host cost per constrained token
PREDICTED_ROW = "met"


def _load(path: str) -> dict | None:
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _in(x, band) -> bool:
    return x is not None and band[0] <= x <= band[1]


def session(out_dir: str) -> dict:
    j = {
        n: _load(os.path.join(out_dir, f"{n}.result.json"))
        for n in ("setup", "tests", "host", "suite")
    }
    return {
        **j,
        "suite_file": _load(os.path.join(out_dir, SUITE_JSON)),
        "host_file": _load(os.path.join(out_dir, HOST_JSON)),
    }


def _as_written(s: dict, ref: str) -> dict:
    setup = s["setup"] or {}
    tests = s["tests"] or {}
    suite = s["suite_file"] or {}
    host = s["host_file"] or {}
    summ = suite.get("summary") or {}
    ab = suite.get("ab") or {}
    rounds = ab.get("rounds") or []
    return {
        "sha": bool(ref) and str(setup.get("sha", "")).startswith(ref),
        "clean": setup.get("dirty") == "",
        "setup_rc": all(setup.get(k) == 0 for k in SETUP_RCS),
        "tests": bool(tests.get("ok")),
        "rc": (s["suite"] or {}).get("rc") in (0, 1),  # 1: violations or errors
        "file": bool(suite),
        "as_written": {k: (suite.get("args") or {}).get(k) for k in ARGS} == ARGS,
        "cases": summ.get("cases") == 1000 and len(suite.get("per_case") or []) == 1000,
        "rounds": len(rounds) == ARGS["ab_rounds"]
        and [r.get("first") for r in rounds] == ["constrained", "plain"] * 4,
        "host": {k: (host.get("args") or {}).get(k) for k in HOST_ARGS} == HOST_ARGS
        and (host.get("host_cost") or {}).get("cases") == 200,
    }


def items(s: dict, ref: str) -> tuple[dict, dict]:
    checks = _as_written(s, ref)
    suite = s["suite_file"] or {}
    summ = suite.get("summary") or {}
    ab = suite.get("ab") or {}
    host = (s["host_file"] or {}).get("host_cost") or {}
    by = ab.get("ratio_by_first") or {}
    it = {
        "1": {"hit": all(checks.values()), "checks": checks},
        "2": {
            "hit": summ.get("violations") == 0 and summ.get("errors") == 0,
            "violations": summ.get("violations"),
            "errors": summ.get("errors"),
        },
        "3": {
            "hit": _in(summ.get("length_stops"), LENGTH_STOPS),
            "length_stops": summ.get("length_stops"),
        },
        "4": {
            "hit": bool(ab.get("tokens_equal"))
            and _in(ab.get("ratio_mean"), RATIO)
            and all(_in(by.get(a), RATIO) for a in ("constrained", "plain")),
            "ratio_mean": ab.get("ratio_mean"),
            "constrained_first": by.get("constrained"),
            "plain_first": by.get("plain"),
            "tokens_equal": ab.get("tokens_equal"),
        },
        "5": {
            "hit": _in(host.get("per_token_us"), HOST_US) and host.get("broken") == 0,
            "per_token_us": host.get("per_token_us"),
            "broken": host.get("broken"),
        },
    }
    if not it["1"]["hit"]:
        row = "not called"
    elif it["2"]["hit"]:
        row = "met"
    else:
        row = "missed"
    it["6"] = {"hit": row == PREDICTED_ROW, "row": row}
    return it, {
        "row": row,
        "violations": summ.get("violations"),
        "errors": summ.get("errors"),
    }


def unscored(s: dict) -> dict:
    """The suite's constrained decode rate, each round's ratio, and the
    Kaggle machine's CPU."""
    suite = s["suite_file"] or {}
    rounds = (suite.get("ab") or {}).get("rounds") or []
    return {
        "constrained_tok_s": (suite.get("summary") or {}).get("constrained_tok_s"),
        "rounds": [{"first": r.get("first"), "ratio": r.get("ratio")} for r in rounds],
        "cpu": (s["setup"] or {}).get("cpu"),
        "nproc": (s["setup"] or {}).get("nproc"),
    }


def summarize(out_dir: str, ref: str) -> dict:
    s = session(out_dir)
    it, rw = items(s, ref)
    return {
        "ref": ref,
        "items": it,
        "row": rw,
        "unscored": unscored(s),
        "session": {k: s[k] for k in ("setup", "tests", "host", "suite")},
    }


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
