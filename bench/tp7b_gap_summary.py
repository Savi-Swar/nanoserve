"""Scores the 7B two-GPU gap session (docs/tp7b_gap.md, "The prediction")
from the files scripts/kaggle_tp7b_gap.py writes:

    python -m bench.tp7b_gap_summary results/tp7b_gap/session \
        --out results/tp7b_gap/summary.json

The rounds are PR 108's (docs/tp7b_vllm.md), scored the same way, by the
same functions: per round k, R_k is nanoserve's mean tok/s over the round's
timed runs over vLLM's, with the same validity rules and correctness gate.
New here: the TPOT gap (nanoserve's mean TPOT p50 minus vLLM's, per round)
and two bench.tp_stepprof runs on the same host, the LM head replicated
(step_off) and split by vocabulary (step_on). Everything frozen here was
pushed with the prediction, before the session.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics

from bench.tp7b_vllm_summary import NV, VL, score_round

ROUNDS = {
    "round_1": "nanoserve_first",
    "round_2": "vllm_first",
    "round_3": "nanoserve_first",
    "round_4": "vllm_first",
}
STEPS = ("step_off", "step_on")
HEADS = {"step_off": "Linear", "step_on": "VocabParallelHead"}
# the row: nanoserve at 90% of vLLM's throughput
TARGET = 0.90
# PR 108's session (results/tp7b_vllm/summary.json): the mean TPOT gap over
# its four rounds, 60.24 - 53.67 ms
GAP_BEFORE_MS = 6.57
# the prediction's bands
RATIO_BAND = (0.89, 0.94)
ORDER_BAND = (0.88, 0.95)
GAP_BAND_MS = (2.5, 5.5)
STEP_SAVED_BAND_MS = (1.0, 3.0)
GEMM_SAVED_BAND_MS = (2.0, 3.5)
GATHER_BAND_MS = (0.2, 1.2)


def step_stats(d: dict | None) -> dict:
    """One bench.tp_stepprof result: rank 0's clean step median, its
    window's GEMM and all-gather ms per step, the head both ranks held, and
    whether the run counts (both ranks back, no mismatch, the window inside
    decode on both ranks)."""
    if not d:
        return {"valid": False}
    s0 = (d.get("summary") or {}).get("0") or {}
    s1 = (d.get("summary") or {}).get("1") or {}
    ranks = d.get("ranks") or {}
    heads = [(ranks.get(r) or {}).get("lm_head", [None])[0] for r in ("0", "1")]
    kinds = s0.get("window_kind_ms") or {}
    clean = s0.get("clean_step_ms") or {}
    return {
        "valid": d.get("exitcodes") == [0, 0]
        and (ranks.get("1") or {}).get("mismatches") == 0
        and bool(s0.get("window_inside_decode"))
        and bool(s1.get("window_inside_decode"))
        and clean.get("median") is not None,
        "heads": heads,
        "clean_step_median_ms": clean.get("median"),
        "gemm_ms": kinds.get("gemm"),
        "allgather_ms": kinds.get("allgather", 0.0),
        "allreduce_ms": kinds.get("allreduce"),
    }


def score(
    rounds: dict[str, dict],
    steps: dict[str, dict] | None = None,
    tests_ok: bool | None = None,
) -> dict:
    """rounds: round name -> its bench.compare JSON; steps: step_off /
    step_on -> its bench.tp_stepprof JSON (missing parts absent)."""
    steps = steps or {}
    per = {k: score_round(rounds[k]) if k in rounds else None for k in ROUNDS}
    st = {k: step_stats(steps.get(k)) for k in STEPS}
    for k, v in st.items():
        v["valid"] = v["valid"] and v["heads"] == [HEADS[k], HEADS[k]]
    valid = {k: v for k, v in per.items() if v and v["valid"]}
    called = len(valid) == len(ROUNDS)
    res: dict = {
        "rounds": per,
        "steps": st,
        "called": called,
        "tests_ok": tests_ok,
        "arms": [NV, VL],
    }
    if not called:
        res["verdict"] = "not called"
        res["why"] = f"valid rounds {sorted(valid)} of {list(ROUNDS)}"
        return res
    ratios = {k: v["ratio"] for k, v in valid.items()}
    by_order = {
        o: statistics.fmean(ratios[k] for k, ok in ROUNDS.items() if ok == o)
        for o in ("nanoserve_first", "vllm_first")
    }
    gaps = {
        k: v["nanoserve"]["tpot_p50_ms"] - v["vllm"]["tpot_p50_ms"]
        for k, v in valid.items()
    }
    gap = statistics.fmean(gaps.values())
    gate_ok = all(v["gate"]["ok"] for v in valid.values())
    lo, hi = min(ratios.values()), max(ratios.values())
    if gate_ok and lo >= TARGET:
        verdict = "hit"
    elif not gate_ok or hi < TARGET:
        verdict = "miss"
    else:
        verdict = "straddles the target"
    med = statistics.median(ratios.values())

    def within(x, band):
        return x is not None and band[0] <= x <= band[1]

    off, on = st["step_off"], st["step_on"]
    steps_ok = off["valid"] and on["valid"]
    step_saved = gemm_saved = None
    if steps_ok:
        step_saved = off["clean_step_median_ms"] - on["clean_step_median_ms"]
        gemm_saved = off["gemm_ms"] - on["gemm_ms"]
    items = {
        "1_straddles_the_target": verdict == "straddles the target",
        "2_median_ratio_in_band": within(med, RATIO_BAND),
        "3_each_order_in_band": all(within(x, ORDER_BAND) for x in by_order.values()),
        "4_gate_passes_every_round": gate_ok,
        "5_tpot_gap_in_band": within(gap, GAP_BAND_MS),
        "6_nanoserve_tpot_above_vllm_every_round": all(g > 0 for g in gaps.values()),
        "7_step_saved_in_band": steps_ok and within(step_saved, STEP_SAVED_BAND_MS),
        "8_gemm_saved_and_gather_in_band": steps_ok
        and within(gemm_saved, GEMM_SAVED_BAND_MS)
        and within(on["allgather_ms"], GATHER_BAND_MS),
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
            "tpot_gaps_ms": gaps,
            "tpot_gap_ms": gap,
            "gap_closed_ms": GAP_BEFORE_MS - gap,
            "steps_ok": steps_ok,
            "step_saved_ms": step_saved,
            "gemm_saved_ms": gemm_saved,
            "items": items,
            "items_hit": sum(items.values()),
        }
    )
    return res


def load_dir(path: str):
    def read(name):
        p = os.path.join(path, name)
        if not os.path.exists(p):
            return None
        with open(p) as f:
            return json.load(f)

    rounds = {k: d for k in ROUNDS if (d := read(f"{k}.json")) is not None}
    steps = {k: d for k in STEPS if (d := read(f"{k}.json")) is not None}
    t = read("tests.result.json")
    return rounds, steps, (t or {}).get("ok")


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
            f"{res['ratio_min']:.3f}-{res['ratio_max']:.3f}; TPOT gap "
            f"{res['tpot_gap_ms']:.2f} ms; items {res['items_hit']}/8"
            if res["called"]
            else f" ({res['why']})"
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
