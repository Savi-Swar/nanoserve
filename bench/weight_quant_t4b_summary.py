"""Score session 2 of weight-only int8 on the served T4 engine
(scripts/kaggle_weight_quant_t4b.py) against its prediction, the dated
addendum "session 2: the prediction" in docs/weight_quant_t4.md: items 1 to
4 (item 4 is the row), by the rules stated before the run.

Reads the session's out directory: setup.result.json, tests.result.json,
served.result.json (the served run's rc) and the served file, which the
harness rewrites after every round.

    python -m bench.weight_quant_t4b_summary <out_dir> --ref <sha prefix> \\
        --out results/weight_quant_t4b/summary.json
"""

from __future__ import annotations

import argparse
import json
import os

SETUP_RCS = ("rc_uv", "rc_clone", "rc_checkout", "rc_sync")
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
SERVED_JSON = "weight_quant_served_t4b.json"
# the served run as written: bench.weight_quant_served's args in its file
SERVED_ARGS = {
    "model": MODEL,
    "device": "cuda",
    "engine": "paged_fused_graph",
    "modes": ["int8"],
    "group_size": 128,
    "concurrency": [1, 8],
    "rounds": 6,
    "waves": 2,
    "max_tokens": 48,
    "max_batch": 8,
    "num_blocks": 512,
    "tiny": False,
}

# the prediction (docs/weight_quant_t4.md, session 2)
C1 = (0.25, 0.60)  # item 2, int8 over fp16 tok/s at c1: mean and each order
C8 = (0.15, 0.55)  # item 3, the same at c8
PREDICTED_ROW = "missed"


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
        for n in ("setup", "tests", "served")
    }
    return {**j, "sv": _load(os.path.join(out_dir, SERVED_JSON))}


def _ratio(sv: dict | None, c: int) -> dict | None:
    cell = (((sv or {}).get("cells") or {}).get(str(c))) or {}
    return (cell.get("ratio") or {}).get("int8")


def _as_written(s: dict, ref: str) -> dict:
    setup, tests, sv = s["setup"] or {}, s["tests"] or {}, s["sv"] or {}
    cells = sv.get("cells") or {}

    def full(c):
        cell = cells.get(str(c)) or {}
        rs = cell.get("rounds") or []
        want = SERVED_ARGS["waves"] * c * SERVED_ARGS["max_tokens"]
        return (
            len(rs) == SERVED_ARGS["rounds"]
            and cell.get("not_done") == 0
            and all({"fp16", "int8"} == set(x["arms"]) for x in rs)
            and all(v.get("tokens") == want for x in rs for v in x["arms"].values())
        )

    return {
        "sha": bool(ref) and str(setup.get("sha", "")).startswith(ref),
        "clean": setup.get("dirty") == "",
        "setup_rc": all(setup.get(k) == 0 for k in SETUP_RCS),
        "tests": bool(tests.get("ok")),
        "served_rc": (s["served"] or {}).get("rc") == 0,
        "served_as_written": {k: (sv.get("args") or {}).get(k) for k in SERVED_ARGS}
        == SERVED_ARGS,
        "int8_served": (sv.get("info") or {}).get("int8", {}).get("quant") == "int8"
        and not sv.get("errors"),
        "complete": sv.get("complete") is True,
        "rounds": full(1) and full(8),
    }


def _order_item(r: dict | None, band) -> dict:
    keys = ("mean", "min", "max", "mode_first", "mode_second", "n_mode_first")
    hit = r is not None and all(
        _in(r.get(k), band) for k in ("mean", "mode_first", "mode_second")
    )
    return {"hit": hit, **{k: (r or {}).get(k) for k in keys}}


def items(s: dict, ref: str) -> tuple[dict, dict]:
    checks = _as_written(s, ref)
    c1, c8 = _ratio(s["sv"], 1), _ratio(s["sv"], 8)
    it = {
        "1": {"hit": all(checks.values()), "checks": checks},
        "2": _order_item(c1, C1),
        "3": _order_item(c8, C8),
    }
    faster = c1 is not None and c1.get("min") is not None and c1["min"] > 1.0
    if not it["1"]["hit"]:
        row = "not called"
    elif faster:
        row = "met"
    else:
        row = "missed"
    it["4"] = {"hit": row == PREDICTED_ROW, "row": row}
    return it, {
        "row": row,
        "c1_every_round_faster": faster,
        "c1_min": (c1 or {}).get("min"),
        "c1_max": (c1 or {}).get("max"),
        "c8_min": (c8 or {}).get("min"),
        "c8_max": (c8 or {}).get("max"),
    }


def unscored(s: dict) -> dict:
    """Each arm's tok/s per concurrency, the rounds the file holds, and the
    GPU."""
    sv = s["sv"] or {}
    cells = sv.get("cells") or {}
    return {
        "tok_s": {c: cell.get("tok_s") for c, cell in cells.items()},
        "rounds_written": {
            c: len(cell.get("rounds") or []) for c, cell in cells.items()
        },
        "complete": sv.get("complete"),
        "gpu": (sv.get("environment") or {}).get("gpu"),
        "capability": (sv.get("environment") or {}).get("capability"),
    }


def summarize(out_dir: str, ref: str) -> dict:
    s = session(out_dir)
    it, rw = items(s, ref)
    return {
        "ref": ref,
        "items": it,
        "row": rw,
        "unscored": unscored(s),
        "session": {k: s[k] for k in ("setup", "tests", "served")},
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
