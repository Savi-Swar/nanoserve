"""Scores the 7B two-GPU gap session (docs/tp7b_gap.md, "The prediction")
from the files scripts/kaggle_tp7b_gap.py writes:

    python -m bench.tp7b_gap_summary results/tp7b_gap/session \
        --out results/tp7b_gap/summary.json

The rounds are PR 108's (docs/tp7b_vllm.md), scored the same way, by the
same functions: per round k, R_k is nanoserve's mean tok/s over the round's
timed runs over vLLM's, with the same validity rules and correctness gate.
New here: the TPOT gap (nanoserve's mean TPOT p50 minus vLLM's, per round)
and three bench.tp_stepprof runs on the same host, the LM head replicated
(step_off_1), split by vocabulary (step_on), replicated again (step_off_2).

The session is called only when it shows the split head served: setup
reports the switch on, and every round's nanoserve server log holds the
head line (server/tensor_parallel.py, HEAD_LOG) for ranks 0 and 1, each
VocabParallelHead. Otherwise it is not called, which is not a miss.
Everything frozen here was pushed with the prediction, before the session
(the addendum of 2026-12-23 changed the step runs and the head check).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics

from bench.tp7b_vllm_summary import NV, VL, score_round

ROUNDS = {
    "round_1": "nanoserve_first",
    "round_2": "vllm_first",
    "round_3": "nanoserve_first",
    "round_4": "vllm_first",
}
STEPS = ("step_off_1", "step_on", "step_off_2")
OFF = ("step_off_1", "step_off_2")
SPLIT = "VocabParallelHead"
HEADS = {"step_off_1": "Linear", "step_on": SPLIT, "step_off_2": "Linear"}
# the nanoserve arm's server log in each round's logs (bench.compare)
NV_LOG = "nanoserve_default_tp_c32.log"
HEAD_LINE = re.compile(r"^nanoserve tp rank (\d+)/(\d+): lm_head (\w+)", re.M)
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


def served_heads(log: str | None) -> dict:
    """The head lines in one served log: rank -> kinds seen, and whether
    both ranks of two ran only the split head."""
    seen: dict[int, set] = {}
    for rank, world, kind in HEAD_LINE.findall(log or ""):
        seen.setdefault(int(rank), set()).add(
            kind if world == "2" else f"{kind}@{world}"
        )
    return {
        "ranks": {str(k): sorted(v) for k, v in sorted(seen.items())},
        "split": set(seen) == {0, 1} and all(v == {SPLIT} for v in seen.values()),
    }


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
        # a split-head run must show its all-gather; without it the kinds
        # are not what the items read (a classifier miss is no result)
        "valid": d.get("exitcodes") == [0, 0]
        and (heads[0] != SPLIT or "allgather" in kinds)
        and (ranks.get("1") or {}).get("mismatches") == 0
        and bool(s0.get("window_inside_decode"))
        and bool(s1.get("window_inside_decode"))
        and clean.get("median") is not None,
        "heads": heads,
        "clean_step_median_ms": clean.get("median"),
        "gemm_ms": kinds.get("gemm"),
        "allgather_ms": kinds.get("allgather"),
        "allreduce_ms": kinds.get("allreduce"),
    }


def score(
    rounds: dict[str, dict],
    steps: dict[str, dict] | None = None,
    tests_ok: bool | None = None,
    logs: dict[str, str] | None = None,
    setup: dict | None = None,
) -> dict:
    """rounds: round name -> its bench.compare JSON; steps: step name -> its
    bench.tp_stepprof JSON; logs: round name -> its nanoserve server log;
    setup: the setup part's result (missing parts absent)."""
    steps, logs = steps or {}, logs or {}
    per = {k: score_round(rounds[k]) if k in rounds else None for k in ROUNDS}
    heads = {k: served_heads(logs.get(k)) for k in ROUNDS}
    head_on = (setup or {}).get("vocab_head_on") == "True"
    st = {k: step_stats(steps.get(k)) for k in STEPS}
    for k, v in st.items():
        v["valid"] = v["valid"] and v["heads"] == [HEADS[k], HEADS[k]]
    valid = {k: v for k, v in per.items() if v and v["valid"]}
    split = all(h["split"] for h in heads.values())
    called = len(valid) == len(ROUNDS) and split and head_on
    res: dict = {
        "rounds": per,
        "served_heads": heads,
        "setup_vocab_head_on": head_on,
        "steps": st,
        "called": called,
        "tests_ok": tests_ok,
        "arms": [NV, VL],
    }
    if not called:
        res["verdict"] = "not called"
        res["why"] = (
            f"valid rounds {sorted(valid)} of {list(ROUNDS)}; split head served in "
            f"{sorted(k for k, h in heads.items() if h['split'])}; setup head on {head_on}"
        )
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

    on = st["step_on"]
    offs = [st[k] for k in OFF]
    steps_ok = on["valid"] and all(o["valid"] for o in offs)
    step_saved = gemm_saved = None
    step_each = gemm_each = []
    if steps_ok:
        # against the mean of the replicated runs either side of the split
        # one; the saving must also hold against each (both run orders)
        step_each = [
            o["clean_step_median_ms"] - on["clean_step_median_ms"] for o in offs
        ]
        gemm_each = [o["gemm_ms"] - on["gemm_ms"] for o in offs]
        step_saved = statistics.fmean(step_each)
        gemm_saved = statistics.fmean(gemm_each)
    items = {
        "1_straddles_the_target": verdict == "straddles the target",
        "2_median_ratio_in_band": within(med, RATIO_BAND),
        "3_each_order_in_band": all(within(x, ORDER_BAND) for x in by_order.values()),
        "4_gate_passes_every_round": gate_ok,
        "5_tpot_gap_in_band": within(gap, GAP_BAND_MS),
        "6_nanoserve_tpot_above_vllm_every_round": all(g > 0 for g in gaps.values()),
        "7_step_saved_in_band": steps_ok
        and within(step_saved, STEP_SAVED_BAND_MS)
        and all(x > 0 for x in step_each),
        "8_gemm_saved_and_gather_in_band": steps_ok
        and within(gemm_saved, GEMM_SAVED_BAND_MS)
        and all(x > 0 for x in gemm_each)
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
            "step_saved_each_ms": step_each,
            "gemm_saved_ms": gemm_saved,
            "gemm_saved_each_ms": gemm_each,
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
    logs = {}
    for k in ROUNDS:
        p = os.path.join(path, "logs", k, NV_LOG)
        if os.path.exists(p):
            with open(p, errors="replace") as f:
                logs[k] = f.read()
    return rounds, steps, (t or {}).get("ok"), logs, read("setup.result.json")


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
