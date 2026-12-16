"""Score the first-token repeat (docs/ttft_repeat.md): the captured-prefill
session run again, so the roadmap's time-to-first-token row can be called
met or missed on a card at its usual clock.

Reads one scripts/t4_gprefill_default.py output directory, as the scored
session did (the gate, then vLLM, the default and the eager prefill in
two orders).

    python -m bench.ttft_repeat_summary results/ttft_repeat/session \\
        --ref 8852c74a0920 --out results/ttft_repeat/summary.json
"""

from __future__ import annotations

import argparse
import json

from bench.gprefill_default2_summary import gate_ok, session, valid
from bench.gprefill_default_summary import (
    CONCURRENCY,
    ORDERS,
    PRED_TTFT_C1_OVER_VLLM,
    PRED_TTFT_DELTA_C1_MS,
    PRED_VLLM_VS_1214,
    TARGET_TTFT,
    VLLM_1214,
    _each,
    _in,
    _vllm_1214,
    scoreboard,
)

# The card check. The 2026-12-14 reference session's arms ran at 1,115 to
# 1,173 MHz (mean loaded SM clock, concurrency 1); the hot session at 530
# to 598.
CARD_CLOCK_MIN_MHZ = 1000.0
# tokens/s, default over vLLM, at concurrency 8
PRED_C8_OVER_VLLM = (0.95, 1.00)


def card(s: dict, base: dict | None) -> dict:
    """The card check: vLLM within 4% of its reference tokens/s in every
    cell and order, and every arm at concurrency 1 at a mean loaded SM
    clock of at least CARD_CLOCK_MIN_MHZ."""
    vs = None
    if base:
        vs = {
            str(c): [
                x["vllm"]["mean"] / base[str(c)][o]
                if x and base.get(str(c), {}).get(o)
                else None
                for x, o in zip(_each(s, c), ORDERS)
            ]
            for c in CONCURRENCY
        }
    clocks = [
        ((x or {}).get(n) or {}).get("gpu") or {} for x in _each(s, 1)
        for n in ("vllm", "default", "eager")
    ]  # fmt: skip
    mhz = [g.get("sm_mhz_mean_loaded") for g in clocks]
    return {
        "vllm_vs_reference": vs,
        "c1_mhz": mhz,
        "ok": vs is not None
        and all(_in(v, PRED_VLLM_VS_1214) for g in vs.values() for v in g)
        and len(mhz) == 3 * len(ORDERS)
        and all(m is not None and m >= CARD_CLOCK_MIN_MHZ for m in mhz),
    }


def predict(s: dict, ref: str, base: dict | None) -> dict:
    board = scoreboard(s)
    c1 = _each(s, 1)
    c8 = _each(s, 8)
    ttft = [x["ttft_default_over_vllm"] if x else None for x in c1]
    delta = [x["ttft_delta_ms"] if x else None for x in c1]
    c8r = board["c8"]["got"]
    return {
        "1": {"hit": valid(s, ref)},
        "2": {"hit": gate_ok(s)},
        "3": {"got": card(s, base), "hit": card(s, base)["ok"]},
        "4": {"got": ttft, "hit": all(_in(v, PRED_TTFT_C1_OVER_VLLM) for v in ttft)},
        "5": {"got": delta, "hit": all(_in(v, PRED_TTFT_DELTA_C1_MS) for v in delta)},
        "6": {
            "got": c8r,
            "hit": len(c8) == 2 and all(_in(v, PRED_C8_OVER_VLLM) for v in c8r),
        },
        "7": {"got": board["c1"]["got"], "hit": not board["c1"]["met"]},
    }


def row(s: dict, ref: str, base: dict | None) -> dict:
    """The rule written before the run: the row is decided only by a valid
    run whose gate passed on a card that passed its check; then it is met
    when the default's first token at concurrency 1 is at most 1.10 times
    vLLM's in each order, and missed otherwise."""
    if not (valid(s, ref) and gate_ok(s)):
        return {"row": "void", "why": "the run or the gate"}
    if not card(s, base)["ok"]:
        return {"row": "void", "why": "the card check"}
    got = [x["ttft_default_over_vllm"] if x else None for x in _each(s, 1)]
    met = all(v is not None and v <= TARGET_TTFT for v in got)
    return {"row": "met" if met else "missed", "why": None}


def summarize(directory: str, ref: str, base_path: str | None = VLLM_1214) -> dict:
    s = session(directory)
    base = _vllm_1214(base_path)
    return {
        "session": s,
        "items": predict(s, ref, base),
        "scoreboard": scoreboard(s),
        "row": row(s, ref, base),
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("session")
    p.add_argument("--ref", required=True, help="the commit the wrapper pins")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    out = summarize(a.session, a.ref)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    print(json.dumps({"items": out["items"], "row": out["row"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
