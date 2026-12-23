"""Scores the 7B two-GPU session (docs/tp7b_vllm.md, "The prediction")
from the files scripts/kaggle_tp7b_vllm.py writes:

    python -m bench.tp7b_vllm_summary results/tp7b_vllm/session \
        --out results/tp7b_vllm/summary.json

Per round k, R_k is nanoserve's mean tok/s over the round's timed runs over
vLLM's. A round is valid when both cells have RUNS runs, each with no error
and REQUESTS * MAX_TOKENS completion tokens. The correctness gate compares
the two engines' texts from each round's first timed run, prompt by prompt.
Everything frozen here was pushed with the prediction, before the session.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics

NV = "nanoserve_default_tp"
VL = "vllm_tp_nopc"
ROUNDS = {
    "round_1": "nanoserve_first",
    "round_2": "vllm_first",
    "round_3": "nanoserve_first",
    "round_4": "vllm_first",
}
RUNS = 3
REQUESTS = 64
MAX_TOKENS = 128
PROMPTS = 32
# the row: nanoserve at 90% of vLLM's throughput
TARGET = 0.90
# the correctness gate, per round: at least GATE_IDENTICAL of the 32 prompts
# give the same 128-token text from both engines, and at least GATE_PREFIX
# share their first PREFIX_CHARS characters (about 16 tokens)
GATE_IDENTICAL = 24
GATE_PREFIX = 30
PREFIX_CHARS = 64
# the prediction's bands
RATIO_BAND = (0.83, 0.89)
SPREAD_MAX_PCT = 5.0


def arm(server: str) -> str | None:
    """The arm a cell's server name belongs to."""
    if server.startswith("nanoserve/") and server.endswith("+tp2"):
        return NV
    if server.startswith("vllm/") and "+tp2" in server and server.endswith("-nopc"):
        return VL
    return None


def first_texts(cell: dict) -> dict[int, str]:
    """prompt id -> its text in the cell's first timed run (first request)."""
    got: dict[int, str] = {}
    runs = cell.get("runs") or []
    for s in (runs[0].get("samples") if runs else None) or []:
        if s.get("text") is not None and s["prompt_id"] not in got:
            got[s["prompt_id"]] = s["text"]
    return got


def gate(a: dict[int, str], b: dict[int, str]) -> dict:
    common = sorted(set(a) & set(b))
    pre = [len(os.path.commonprefix([a[k], b[k]])) for k in common]
    identical = sum(a[k] == b[k] for k in common)
    prefix = sum(p >= PREFIX_CHARS for p in pre)
    return {
        "prompts": len(common),
        "identical": identical,
        "prefix_equal": prefix,
        "min_prefix_chars": min(pre) if pre else None,
        "ok": len(common) == PROMPTS
        and identical >= GATE_IDENTICAL
        and prefix >= GATE_PREFIX,
    }


def cell_stats(cell: dict) -> dict:
    runs = cell.get("runs") or []
    tok = [r["tokens_per_s"] for r in runs]
    mean = statistics.fmean(tok) if tok else None
    return {
        "tok_s": [round(x, 2) for x in tok],
        "mean_tok_s": mean,
        "spread_pct": 100 * (max(tok) - min(tok)) / mean if tok else None,
        "tpot_p50_ms": statistics.fmean(r["tpot_p50_ms"] for r in runs)
        if runs
        else None,
        "ready_s": cell.get("ready_s"),
        "valid": len(runs) == RUNS
        and all(
            r["errors"] == 0 and r["completion_tokens"] == REQUESTS * MAX_TOKENS
            for r in runs
        ),
    }


def score_round(d: dict) -> dict:
    cells = {arm(c["server"]): c for c in d.get("cells") or []}
    if NV not in cells or VL not in cells:
        return {"valid": False, "why": f"cells {sorted(map(str, cells))}"}
    nv, vl = cell_stats(cells[NV]), cell_stats(cells[VL])
    g = gate(first_texts(cells[NV]), first_texts(cells[VL]))
    return {
        "valid": nv["valid"] and vl["valid"] and bool(d.get("complete")),
        "ratio": nv["mean_tok_s"] / vl["mean_tok_s"],
        "nanoserve": nv,
        "vllm": vl,
        "gate": g,
    }


def score(rounds: dict[str, dict], tests_ok: bool | None = None) -> dict:
    """rounds: round name -> its bench.compare JSON (missing rounds absent)."""
    per = {k: score_round(rounds[k]) if k in rounds else None for k in ROUNDS}
    valid = {k: v for k, v in per.items() if v and v["valid"]}
    called = len(valid) == len(ROUNDS)
    res: dict = {"rounds": per, "called": called, "tests_ok": tests_ok}
    if not called:
        res["verdict"] = "not called"
        res["why"] = f"valid rounds {sorted(valid)} of {list(ROUNDS)}"
        return res
    ratios = {k: v["ratio"] for k, v in valid.items()}
    by_order = {
        o: statistics.fmean(ratios[k] for k, ok in ROUNDS.items() if ok == o)
        for o in ("nanoserve_first", "vllm_first")
    }
    gate_ok = all(v["gate"]["ok"] for v in valid.values())
    lo, hi = min(ratios.values()), max(ratios.values())
    if gate_ok and lo >= TARGET:
        verdict = "hit"
    elif not gate_ok or hi < TARGET:
        verdict = "miss"
    else:
        verdict = "straddles the target"
    med = statistics.median(ratios.values())
    in_band = lambda x: RATIO_BAND[0] <= x <= RATIO_BAND[1]  # noqa: E731
    spreads = [
        v[a]["spread_pct"] for v in valid.values() for a in ("nanoserve", "vllm")
    ]
    items = {
        "1_row_missed": verdict == "miss",
        "2_median_ratio_in_band": in_band(med),
        "3_each_order_in_band": all(in_band(x) for x in by_order.values()),
        "4_gate_passes_every_round": gate_ok,
        "5_nanoserve_tpot_above_vllm_every_round": all(
            v["nanoserve"]["tpot_p50_ms"] > v["vllm"]["tpot_p50_ms"]
            for v in valid.values()
        ),
        "6_run_spread_at_most_5pct": max(spreads) <= SPREAD_MAX_PCT,
    }
    res.update(
        {
            "verdict": verdict,
            "ratios": ratios,
            "ratio_min": lo,
            "ratio_max": hi,
            "ratio_median": med,
            "by_order": by_order,
            "gate_ok": gate_ok,
            "max_run_spread_pct": max(spreads),
            "items": items,
            "items_hit": sum(items.values()),
        }
    )
    return res


def load_dir(path: str) -> tuple[dict[str, dict], bool | None]:
    rounds = {}
    for k in ROUNDS:
        p = os.path.join(path, f"{k}.json")
        if os.path.exists(p):
            with open(p) as f:
                rounds[k] = json.load(f)
    tests_ok = None
    p = os.path.join(path, "tests.result.json")
    if os.path.exists(p):
        with open(p) as f:
            tests_ok = json.load(f).get("ok")
    return rounds, tests_ok


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("dir")
    p.add_argument("--out")
    a = p.parse_args(argv)
    res = score(*load_dir(a.dir))
    text = json.dumps(res, indent=1, sort_keys=True)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text + "\n")
    print(
        f"verdict: {res['verdict']}"
        + (
            f"; ratio median {res['ratio_median']:.3f} range "
            f"{res['ratio_min']:.3f}-{res['ratio_max']:.3f}; items "
            f"{res['items_hit']}/6"
            if res["called"]
            else f" ({res['why']})"
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
