"""Score the T4 session of weight-only int8/int4 on the served engine
(scripts/kaggle_weight_quant_t4.py) against its prediction
(docs/weight_quant_t4.md): items 1 to 5 (item 5 is the row), by the rules stated
before the run.

Reads the session's out directory: setup.result.json, tests.result.json,
quality8.result.json and quality4.result.json (the quality runs' rc),
served.result.json (the served run's rc), the int8 quality file, the int4
quality file if it was written, and the served file.

    python -m bench.weight_quant_t4_summary <out_dir> --ref <sha prefix> \\
        --out results/weight_quant_t4/summary.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics

SETUP_RCS = ("rc_uv", "rc_clone", "rc_checkout", "rc_sync")
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
QUALITY8_JSON = "weight_quant_t4_int8.json"
QUALITY4_JSON = "weight_quant_t4_int4.json"
SERVED_JSON = "weight_quant_served_t4.json"
# the served run as written: bench.weight_quant_served's args in its file
SERVED_ARGS = {
    "model": MODEL,
    "device": "cuda",
    "engine": "paged_fused_graph",
    "modes": ["int8"],
    "group_size": 128,
    "concurrency": [1, 8],
    "rounds": 6,
    "waves": 8,
    "max_tokens": 128,
    "max_batch": 8,
    "num_blocks": 512,
    "tiny": False,
}
# the int8 quality run as written: bench.weight_quant_study's args
QUALITY8_ARGS = {"model": MODEL, "device": "cuda", "modes": ["none", "int8"], "gen": 64}

# the prediction (docs/weight_quant_t4.md)
PPL_RATIO = (0.99, 1.01)  # item 2, int8 perplexity over fp16's
AGREE = 0.97  # item 2, int8 mean top-1 agreement, at least
C1 = (0.85, 1.65)  # item 3, int8 over fp16 tok/s at c1: mean and each order
C8 = (0.45, 1.30)  # item 4, the same at c8
PREDICTED_ROW = "met"
# the bar for the row (the committed gates, tests/test_weight_quant_model.py)
BAR_PPL = 1.03  # int8 perplexity at most this times fp16's
BAR_AGREE = 0.95  # int8 mean top-1 agreement at least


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
        for n in ("setup", "tests", "quality8", "quality4", "served")
    }
    return {
        **j,
        "q8": _load(os.path.join(out_dir, QUALITY8_JSON)),
        "q4": _load(os.path.join(out_dir, QUALITY4_JSON)),
        "sv": _load(os.path.join(out_dir, SERVED_JSON)),
    }


def quality(q: dict | None, mode: str) -> dict:
    """mode's perplexity over fp16's and its mean top-1 agreement."""
    r = (q or {}).get("results") or {}
    base, m = r.get("none") or {}, r.get(mode) or {}
    if not base.get("perplexity") or m.get("perplexity") is None:
        return {"ppl_ratio": None, "agreement": None}
    return {
        "ppl_ratio": m["perplexity"] / base["perplexity"],
        "ppl": m["perplexity"],
        "ppl_fp16": base["perplexity"],
        "agreement": statistics.fmean(m["top1_agreement"]),
        "agreement_fp16": statistics.fmean(base["top1_agreement"]),
        "bytes": m.get("bytes"),
        "bytes_fp16": base.get("bytes"),
    }


def _ratio(sv: dict | None, c: int, mode: str) -> dict | None:
    return ((((sv or {}).get("cells") or {}).get(str(c)) or {}).get("ratio") or {}).get(
        mode
    )


def _as_written(s: dict, ref: str) -> dict:
    setup, tests = s["setup"] or {}, s["tests"] or {}
    sv, q8 = s["sv"] or {}, s["q8"] or {}
    cells = sv.get("cells") or {}

    def full(c):
        cell = cells.get(str(c)) or {}
        rs = cell.get("rounds") or []
        want = SERVED_ARGS["waves"] * c * SERVED_ARGS["max_tokens"]
        return (
            len(rs) == SERVED_ARGS["rounds"]
            and cell.get("not_done") == 0
            and all(v.get("tokens") == want for x in rs for v in x["arms"].values())
            and all({"fp16", "int8"} <= set(x["arms"]) for x in rs)
        )

    return {
        "sha": bool(ref) and str(setup.get("sha", "")).startswith(ref),
        "clean": setup.get("dirty") == "",
        "setup_rc": all(setup.get(k) == 0 for k in SETUP_RCS),
        "tests": bool(tests.get("ok")),
        "quality_rc": (s["quality8"] or {}).get("rc") == 0,
        "quality_as_written": {k: (q8.get("args") or {}).get(k) for k in QUALITY8_ARGS}
        == QUALITY8_ARGS,
        "served_rc": (s["served"] or {}).get("rc") == 0,
        "served_as_written": {k: (sv.get("args") or {}).get(k) for k in SERVED_ARGS}
        == SERVED_ARGS,
        "int8_served": (sv.get("info") or {}).get("int8", {}).get("quant") == "int8"
        and "int8" not in (sv.get("errors") or {}),
        "rounds": full(1) and full(8),
    }


def _order_item(r: dict | None, band) -> dict:
    hit = r is not None and all(
        _in(r.get(k), band) for k in ("mean", "mode_first", "mode_second")
    )
    return {
        "hit": hit,
        **{
            k: (r or {}).get(k)
            for k in ("mean", "min", "max", "mode_first", "mode_second")
        },
    }


def items(s: dict, ref: str) -> tuple[dict, dict]:
    checks = _as_written(s, ref)
    q = quality(s["q8"], "int8")
    sv = s["sv"] or {}
    c1, c8 = _ratio(sv, 1, "int8"), _ratio(sv, 8, "int8")
    it = {
        "1": {"hit": all(checks.values()), "checks": checks},
        "2": {
            "hit": _in(q["ppl_ratio"], PPL_RATIO)
            and q["agreement"] is not None
            and q["agreement"] >= AGREE,
            "ppl_ratio": q["ppl_ratio"],
            "agreement": q["agreement"],
        },
        "3": _order_item(c1, C1),
        "4": _order_item(c8, C8),
    }
    bar = (
        q["ppl_ratio"] is not None
        and q["ppl_ratio"] <= BAR_PPL
        and q["agreement"] is not None
        and q["agreement"] >= BAR_AGREE
    )
    faster = c1 is not None and c1.get("min") is not None and c1["min"] > 1.0
    if not it["1"]["hit"]:
        row = "not called"
    elif bar and faster:
        row = "met"
    else:
        row = "missed"
    it["5"] = {"hit": row == PREDICTED_ROW, "row": row}
    return it, {
        "row": row,
        "quality_bar": bar,
        "c1_every_round_faster": faster,
        "c1_min": (c1 or {}).get("min"),
    }


def int4_status(s: dict) -> str:
    """int4 decides nothing: "ran" with its quality, or "not run: smXY" when
    its quality run failed on a card below compute capability 8.0 (torch's
    CUDA int4 kernels need 8.0), or "failed: rc N" otherwise."""
    rc = (s["quality4"] or {}).get("rc")
    if rc is None:
        return "missing"
    if rc == 0:
        return "ran"
    cap = [
        int(x) for x in re.findall(r"\d+", str((s["setup"] or {}).get("capability")))
    ]
    if len(cap) == 2 and cap[0] < 8:
        return f"not run: sm{cap[0]}{cap[1]}"
    return f"failed: rc {rc}"


def unscored(s: dict) -> dict:
    """Each arm's tok/s per concurrency, int4's quality if it ran, and the GPU."""
    sv = s["sv"] or {}
    out = {
        "tok_s": {c: cell.get("tok_s") for c, cell in (sv.get("cells") or {}).items()},
        "int4": {
            "status": int4_status(s),
            "quality": quality(s["q4"], "int4"),
            "quality_rc": (s["quality4"] or {}).get("rc"),
        },
        "int8_bytes": quality(s["q8"], "int8").get("bytes"),
        "fp16_bytes": quality(s["q8"], "int8").get("bytes_fp16"),
        "gpu": (sv.get("environment") or {}).get("gpu"),
        "capability": (sv.get("environment") or {}).get("capability"),
    }
    return out


def summarize(out_dir: str, ref: str) -> dict:
    s = session(out_dir)
    it, rw = items(s, ref)
    return {
        "ref": ref,
        "items": it,
        "row": rw,
        "unscored": unscored(s),
        "session": {
            k: s[k] for k in ("setup", "tests", "quality8", "quality4", "served")
        },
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
