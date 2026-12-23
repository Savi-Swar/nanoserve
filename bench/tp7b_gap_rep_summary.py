"""Scores the replication of the 7B two-GPU gap session (docs/tp7b_gap.md,
"The replication"), a secondary result, from the files
scripts/kaggle_tp7b_gap_rep.py writes:

    python -m bench.tp7b_gap_rep_summary results/tp7b_gap/replication \
        --out results/tp7b_gap/replication_summary.json

Two rounds, nanoserve first then vLLM first, each scored by PR 108's
score_round (the same validity rules and correctness gate), with the same
served-head check as the primary session. Per round it also reads GPU 0's
clocks from bench.compare's per-run samples, and both GPUs' clocks, power
and throttle reasons from the session's own nvidia-smi log (gpu.csv),
between the round's start and end stamps. Everything here is frozen with the
pre-registration, before the session.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics

from bench.compare import throttle_mask, throttle_names
from bench.tp7b_gap_summary import NV_LOG, served_heads
from bench.tp7b_vllm_summary import NV, VL, arm, score_round

ROUNDS = {"round_1": "nanoserve_first", "round_2": "vllm_first"}
TARGET = 0.90
# the pre-registration's bands
RATIO_BAND = (0.88, 0.97)
# item 4: the band for R by the round's clock ratio (vLLM's mean GPU-0 SM
# clock over nanoserve's): like PR 108's host, like the primary session's,
# or between
CLOSE_CLOCKS, FAR_CLOCKS = 0.90, 0.75
BAND_CLOSE = (0.89, 0.93)
BAND_FAR = (0.93, 0.97)
BAND_MID = (0.89, 0.97)


def clock_band(clock_ratio: float) -> tuple[float, float]:
    if clock_ratio >= CLOSE_CLOCKS:
        return BAND_CLOSE
    if clock_ratio <= FAR_CLOCKS:
        return BAND_FAR
    return BAND_MID


def cell_clock(d: dict, which: str) -> float | None:
    """Mean over a round's runs of GPU 0's mean SM clock (bench.compare's
    gpu_during), for one arm."""
    xs = [
        r["gpu_during"]["sm_mhz_mean"]
        for c in d.get("cells") or []
        if arm(c["server"]) == which
        for r in c.get("runs") or []
        if (r.get("gpu_during") or {}).get("sm_mhz_mean") is not None
    ]
    return statistics.fmean(xs) if xs else None


def read_gpu_csv(text: str) -> list[dict]:
    """Rows of nvidia-smi --query-gpu=timestamp,index,clocks.sm,clocks.mem,
    power.draw,temperature.gpu,clocks_throttle_reasons.active,pstate in CSV
    without header or units; unparsable rows are skipped."""
    rows = []
    for rec in csv.reader(text.splitlines()):
        if len(rec) != 8:
            continue
        ts, idx, sm, mem, pw, temp, reasons, pstate = (x.strip() for x in rec)
        try:
            rows.append(
                {
                    "t": ts,
                    "gpu": int(idx),
                    "sm_mhz": float(sm),
                    "mem_mhz": float(mem),
                    "power_w": float(pw),
                    "temp_c": float(temp),
                    "mask": throttle_mask(reasons),
                    "pstate": pstate,
                }
            )
        except ValueError:
            continue
    return rows


def gpu_window(rows: list[dict], t0: str | None, t1: str | None) -> dict:
    """Per GPU, over samples stamped within [t0, t1] (nvidia-smi's
    "YYYY/MM/DD HH:MM:SS.mmm", which sorts as text): mean SM clock, mean
    memory clock, mean and max power, max temperature, and the throttle
    reasons seen with the share of samples that had any besides gpu_idle."""
    out: dict = {}
    if not t0 or not t1:
        return out
    for g in sorted({r["gpu"] for r in rows}):
        w = [r for r in rows if r["gpu"] == g and t0 <= r["t"] <= t1]
        if not w:
            continue
        masks = [r["mask"] or 0 for r in w]
        seen = 0
        for m in masks:
            seen |= m
        out[str(g)] = {
            "n": len(w),
            "sm_mhz_mean": statistics.fmean(r["sm_mhz"] for r in w),
            "mem_mhz_mean": statistics.fmean(r["mem_mhz"] for r in w),
            "power_w_mean": statistics.fmean(r["power_w"] for r in w),
            "power_w_max": max(r["power_w"] for r in w),
            "temp_c_max": max(r["temp_c"] for r in w),
            "throttle_seen": [n for n in throttle_names(seen) if n != "gpu_idle"],
            "throttle_share": sum(1 for m in masks if m & ~0x1) / len(w),
        }
    return out


def score(
    rounds: dict[str, dict],
    logs: dict[str, str] | None = None,
    setup: dict | None = None,
    stamps: dict[str, dict] | None = None,
    gpu_rows: list[dict] | None = None,
    tests_ok: bool | None = None,
) -> dict:
    logs, stamps, gpu_rows = logs or {}, stamps or {}, gpu_rows or []
    per = {k: score_round(rounds[k]) if k in rounds else None for k in ROUNDS}
    heads = {k: served_heads(logs.get(k)) for k in ROUNDS}
    head_on = (setup or {}).get("vocab_head_on") == "True"
    clocks = {}
    for k in ROUNDS:
        d = rounds.get(k) or {}
        nv, vl = cell_clock(d, NV), cell_clock(d, VL)
        st = stamps.get(k) or {}
        clocks[k] = {
            "nanoserve_gpu0_mhz": nv,
            "vllm_gpu0_mhz": vl,
            "ratio": vl / nv if nv and vl else None,
            "both_gpus": gpu_window(gpu_rows, st.get("start"), st.get("end")),
        }
    valid = {k: v for k, v in per.items() if v and v["valid"]}
    split = all(h["split"] for h in heads.values())
    called = len(valid) == len(ROUNDS) and split and head_on
    res: dict = {
        "rounds": per,
        "served_heads": heads,
        "setup_vocab_head_on": head_on,
        "clocks": clocks,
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
    gate_ok = all(v["gate"]["ok"] for v in valid.values())
    replicates = gate_ok and min(ratios.values()) >= TARGET
    verdict = "replicates" if replicates else "does not replicate"

    def within(x, band):
        return x is not None and band[0] <= x <= band[1]

    bands = {
        k: clock_band(c["ratio"]) if c["ratio"] is not None else None
        for k, c in clocks.items()
    }
    items = {
        "1_replicates": replicates,
        "2_each_ratio_in_band": all(within(r, RATIO_BAND) for r in ratios.values()),
        "3_gate_passes_both_rounds": gate_ok,
        "4_ratio_in_its_clock_band": all(
            bands[k] is not None and within(ratios[k], bands[k]) for k in ROUNDS
        ),
        "5_nanoserve_tpot_above_vllm_both_rounds": all(
            v["nanoserve"]["tpot_p50_ms"] > v["vllm"]["tpot_p50_ms"]
            for v in valid.values()
        ),
    }
    res.update(
        {
            "verdict": verdict,
            "ratios": ratios,
            "gate_ok": gate_ok,
            "clock_bands": bands,
            "tpot_gaps_ms": {
                k: v["nanoserve"]["tpot_p50_ms"] - v["vllm"]["tpot_p50_ms"]
                for k, v in valid.items()
            },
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
    logs, stamps = {}, {}
    for k in ROUNDS:
        p = os.path.join(path, "logs", k, NV_LOG)
        if os.path.exists(p):
            with open(p, errors="replace") as f:
                logs[k] = f.read()
        r = read(f"{k}.result.json") or {}
        stamps[k] = {"start": r.get("smi_start"), "end": r.get("smi_end")}
    rows = []
    p = os.path.join(path, "gpu.csv")
    if os.path.exists(p):
        with open(p, errors="replace") as f:
            rows = read_gpu_csv(f.read())
    t = read("tests.result.json")
    return rounds, logs, read("setup.result.json"), stamps, rows, (t or {}).get("ok")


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
            "; ratios "
            + ", ".join(f"{r:.3f}" for r in res["ratios"].values())
            + "; clock ratios "
            + ", ".join(
                f"{c['ratio']:.2f}" if c["ratio"] else "n/a"
                for c in res["clocks"].values()
            )
            + f"; items {res['items_hit']}/5"
            if res["called"]
            else f" ({res['why']})"
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
