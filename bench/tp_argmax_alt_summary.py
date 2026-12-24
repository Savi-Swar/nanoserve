"""Scores the in-process local-argmax session (docs/tp_argmax_alt_t4.md, "The
prediction") from its files: setup.result.json, tests.result.json, alt.json
(bench.tp_argmax_alt's output), alt.result.json and gpu.csv.

Per measured pass and rank, a pass's GPU busy time is the mean over its
profiled steps, its kernel time by kind the same, and its wall time the mean
over its clean steps. The measured passes go A B A B ... A; each B pass is
paired with the mean of the A passes on either side of it, so a drift that
is linear over three passes cancels, and the saving is that mean minus B.

    python -m bench.tp_argmax_alt_summary results/tp_argmax_alt_t4/session \\
        --out results/tp_argmax_alt_t4/summary.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics

from bench.tp7b_gap_rep_summary import gpu_window, read_gpu_csv

BLOCKS = 12  # B passes measured; 13 A passes around them
ORDER = ["A", "B"] * BLOCKS + ["A"]
MAX_TOKENS = 128
DECODE_STEPS = MAX_TOKENS - 1
WINDOW_STEPS = 20
# steps [5, 35) and [65, 126) of a pass's 127 decode steps (bench.tp_argmax_alt)
CLEAN_STEPS = 30 + 61
HEAD_SHAPE = [76032, 3584]
# the kernel kinds the switch changes: the logits all-gather (A) or the
# pairs' gather (B, named all_gather too), the argmax, and the small "other"
# kernels around them (the split head's cat and copies)
TOUCHED = ("allgather", "other", "sampling")

GATHER_A_BAND_MS = (0.6, 1.8)
GATHER_B_MAX_MS = 0.10
BUSY_SAVED_BAND_MS = (0.6, 1.8)
PAIRS_POS_MIN = 10
DRIFT_MAX_MS = 0.25
WALL_SAVED_BAND_MS = (0.3, 2.0)
CLOCK_REL_MAX = 0.03
# the verdict's floor: a saving below this is not called a saving
SAVES_MIN_MS = 0.5


def pass_stats(p: dict) -> dict | None:
    """A rank's pass: mean busy and wall over the profiled steps, kinds,
    mean clean wall; None when the pass has no window."""
    w = p.get("window")
    if not w or not w.get("busy_ms") or not p.get("clean_wall_ms"):
        return None
    kinds = w.get("kind_ms") or {}
    return {
        "busy": statistics.fmean(w["busy_ms"]),
        "wall": statistics.fmean(p["clean_wall_ms"]),
        "gather": kinds.get("allgather", 0.0),
        "touched": sum(kinds.get(k, 0.0) for k in TOUCHED),
        "untouched": sum(v for k, v in kinds.items() if k not in TOUCHED),
        "kinds": kinds,
    }


def check(alt: dict | None, result: dict | None) -> dict:
    """The run's gate: what ran is what the design says, on both ranks."""
    why: list[str] = []
    if not alt or "ranks" not in alt:
        return {"ok": False, "why": ["no alt.json"], "measured": []}
    r0, r1 = alt["ranks"].get("0") or {}, alt["ranks"].get("1") or {}
    if (result or {}).get("rc") != 0:
        why.append(f"rc {(result or {}).get('rc')}")
    if alt.get("exitcodes") != [0, 0]:
        why.append(f"exitcodes {alt.get('exitcodes')}")
    if r1.get("mismatches") != 0:
        why.append(f"mismatches {r1.get('mismatches')}")
    for r in (r0, r1):
        if r.get("lm_head") != ["LocalArgmaxHead", HEAD_SHAPE]:
            why.append(f"rank {r.get('rank')} head {r.get('lm_head')}")
    if r0.get("local_argmax") is not True:
        why.append("the state did not take the local argmax")
    plan = r0.get("plan") or []
    if not plan or not all(p.get("tokens_equal_first") for p in plan):
        why.append("a pass's tokens differ from the first pass's")
    if len({p.get("tokens_sha") for p in plan}) != 1 or not plan[0].get("tokens_sha"):
        why.append("the passes' token hashes differ")
    measured = [p for p in plan if p.get("phase") == "measure"]
    if [p.get("arm") for p in measured] != ORDER:
        why.append(f"measured arms {[p.get('arm') for p in measured]}")
    p0, p1 = r0.get("passes") or [], r1.get("passes") or []
    if not (len(p0) == len(p1) == len(plan)):
        why.append(f"passes {len(p0)}/{len(p1)} vs plan {len(plan)}")
        return {"ok": False, "why": why, "measured": []}
    out = []
    for p in measured:
        i, b = p["pass"], p["arm"] == "B"
        want = DECODE_STEPS if b else 0
        if p.get("graph_steps") != DECODE_STEPS:
            why.append(f"pass {i}: graph_steps {p.get('graph_steps')}")
        if p.get("ids_steps") != want or p.get("alt_steps") != want:
            why.append(
                f"pass {i}: ids {p.get('ids_steps')} alt {p.get('alt_steps')} ({p['arm']})"
            )
        per = {}
        for rk, ps in (("0", p0[i]), ("1", p1[i])):
            if ps.get("steps") != DECODE_STEPS or ps.get("arms") != [b]:
                why.append(
                    f"pass {i} rank {rk}: steps/arms {ps.get('steps')} {ps.get('arms')}"
                )
            if ps.get("ids_steps") != want:
                why.append(f"pass {i} rank {rk}: ids {ps.get('ids_steps')}")
            w = ps.get("window") or {}
            if (
                w.get("steps") != WINDOW_STEPS
                or len(ps.get("clean_wall_ms") or []) != CLEAN_STEPS
            ):
                why.append(
                    f"pass {i} rank {rk}: window {w.get('steps')} clean {len(ps.get('clean_wall_ms') or [])}"
                )
            per[rk] = pass_stats(ps)
            if per[rk] is None:
                why.append(f"pass {i} rank {rk}: no stats")
        out.append({"pass": i, "arm": p["arm"], "smi": (p.get("smi_start"), p.get("smi_end")), "ranks": per})  # fmt: skip
    return {"ok": not why, "why": why[:20], "measured": out}


def pairs(measured: list[dict], f: str) -> dict:
    """Per B pass i (measured index 2i + 1): the mean of its neighbours'
    value minus its own, per rank and the mean of the ranks."""
    res = {"0": [], "1": [], "mean": []}
    for j in range(1, len(measured) - 1, 2):
        a0, b, a1 = measured[j - 1], measured[j], measured[j + 1]
        ds = []
        for rk in ("0", "1"):
            d = (a0["ranks"][rk][f] + a1["ranks"][rk][f]) / 2 - b["ranks"][rk][f]
            res[rk].append(d)
            ds.append(d)
        res["mean"].append(statistics.fmean(ds))
    return res


def arm_mean(measured: list[dict], arm: str, f: str) -> float:
    return statistics.fmean(
        statistics.fmean(m["ranks"][rk][f] for rk in ("0", "1"))
        for m in measured
        if m["arm"] == arm
    )


def clocks(measured: list[dict], rows: list[dict]) -> dict:
    """Per GPU, the mean SM clock, power and peak temperature over each arm's
    measured passes (samples stamped inside each pass), and B's clock
    relative to A's."""
    per: dict = {}
    for m in measured:
        w = gpu_window(rows, *m["smi"])
        m["gpu"] = w
        for g, v in w.items():
            d = per.setdefault(g, {"A": [], "B": []})
            d[m["arm"]].append(v)
    out = {}
    for g, d in sorted(per.items()):
        e = {}
        for arm in ("A", "B"):
            vs = d[arm]
            e[arm] = {
                "passes": len(vs),
                "sm_mhz_mean": statistics.fmean(v["sm_mhz_mean"] for v in vs) if vs else None,
                "power_w_mean": statistics.fmean(v["power_w_mean"] for v in vs) if vs else None,
                "temp_c_max": max(v["temp_c_max"] for v in vs) if vs else None,
                "throttle_seen": sorted({t for v in vs for t in v["throttle_seen"]}),
            }  # fmt: skip
        a, b = e["A"]["sm_mhz_mean"], e["B"]["sm_mhz_mean"]
        e["b_over_a_minus_1"] = b / a - 1 if a and b else None
        out[g] = e
    return out


def score(
    setup: dict | None,
    tests_ok: bool | None,
    alt: dict | None,
    result: dict | None,
    gpu_rows: list[dict] | None = None,
) -> dict:
    setup = setup or {}
    setup_ok = (
        bool(setup.get("sha"))
        and setup.get("sha") == setup.get("sha_pinned")
        and setup.get("dirty") == ""
        and not any(v for k, v in setup.items() if k.startswith("rc_"))
        and setup.get("vocab_head_on") == "True"
        # the default is still off; the part turns it on for both arms
        and setup.get("local_argmax_on") == "False"
    )
    g = check(alt, result)
    warm = ((alt or {}).get("ranks", {}).get("0") or {}).get("warm") or {}
    steady = warm.get("steady") is True
    called = bool(setup_ok and tests_ok and g["ok"] and steady)
    res: dict = {
        "setup_ok": setup_ok,
        "tests_ok": bool(tests_ok),
        "run_ok": g["ok"],
        "run_why": g["why"],
        "steady": steady,
        "warm": {k: v for k, v in warm.items() if k != "checks"},
        "warm_last_check": (warm.get("checks") or [None])[-1],
        "called": called,
    }
    if not g["ok"]:
        res.update(verdict="not called", switch="stays off", items=None)
        return res
    ms = g["measured"]
    busy, wall = pairs(ms, "busy"), pairs(ms, "wall")
    unt, tch = pairs(ms, "untouched"), pairs(ms, "touched")
    busy_saved = statistics.fmean(busy["mean"])
    wall_saved = statistics.fmean(wall["mean"])
    drift = statistics.fmean(unt["mean"])
    pos = {rk: sum(d > 0 for d in busy[rk]) for rk in ("0", "1")}
    gather = {arm: arm_mean(ms, arm, "gather") for arm in ("A", "B")}
    ck = clocks(ms, gpu_rows or [])
    clocks_ok = len(ck) == 2 and all(
        e["b_over_a_minus_1"] is not None and abs(e["b_over_a_minus_1"]) <= CLOCK_REL_MAX
        for e in ck.values()
    )  # fmt: skip
    items = {
        "1_called": called,
        "2_gather_kernel_time": GATHER_A_BAND_MS[0] <= gather["A"] <= GATHER_A_BAND_MS[1]
        and gather["B"] <= GATHER_B_MAX_MS,
        "3_busy_saved_in_band": BUSY_SAVED_BAND_MS[0] <= busy_saved <= BUSY_SAVED_BAND_MS[1],
        "4_pairs_positive_each_rank": all(v >= PAIRS_POS_MIN for v in pos.values()),
        "5_untouched_drift_small": abs(drift) <= DRIFT_MAX_MS,
        "6_wall_saved_in_band": WALL_SAVED_BAND_MS[0] <= wall_saved <= WALL_SAVED_BAND_MS[1],
        "7_clocks_within_3pct": clocks_ok,
    }  # fmt: skip
    if not called:
        verdict = "not called"
    elif busy_saved >= SAVES_MIN_MS and items["4_pairs_positive_each_rank"]:
        verdict = "saves GPU time"
    else:
        verdict = "no measurable saving"
    switch = (
        "a default-on change may be proposed"
        if verdict == "saves GPU time" and items["3_busy_saved_in_band"]
        else "stays off"
    )
    res.update(
        verdict=verdict,
        switch=switch,
        items=items,
        items_hit=sum(bool(v) for v in items.values()),
        busy_saved_ms=busy_saved,
        wall_saved_ms=wall_saved,
        untouched_drift_ms=drift,
        touched_saved_ms=statistics.fmean(tch["mean"]),
        pairs_positive=pos,
        pairs_ms={"busy": busy, "wall": wall, "untouched": unt, "touched": tch},
        gather_ms=gather,
        arm_means_ms={
            f: {arm: arm_mean(ms, arm, f) for arm in ("A", "B")}
            for f in ("busy", "wall", "touched", "untouched")
        },
        clocks=ck,
        series=[
            {
                "pass": m["pass"],
                "arm": m["arm"],
                **{
                    f: statistics.fmean(m["ranks"][rk][f] for rk in ("0", "1"))
                    for f in ("busy", "wall", "untouched")
                },
                "gpu": {
                    gg: {
                        "sm_mhz": v["sm_mhz_mean"],
                        "power_w": v["power_w_mean"],
                        "temp_c_max": v["temp_c_max"],
                    }
                    for gg, v in (m.get("gpu") or {}).items()
                },
            }
            for m in ms
        ],
    )
    return res


def _json(path: str) -> dict | None:
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def load_dir(path: str):
    """(setup, tests_ok, alt, result, gpu_rows) from a session directory."""
    tests = _json(os.path.join(path, "tests.result.json")) or {}
    try:
        with open(os.path.join(path, "gpu.csv")) as f:
            rows = read_gpu_csv(f.read())
    except OSError:
        rows = []
    return (
        _json(os.path.join(path, "setup.result.json")),
        tests.get("ok"),
        _json(os.path.join(path, "alt.json")),
        _json(os.path.join(path, "alt.result.json")),
        rows,
    )


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("session")
    p.add_argument("--out")
    a = p.parse_args(argv)
    res = score(*load_dir(a.session))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1, sort_keys=True)
            f.write("\n")
    print(
        f"verdict: {res['verdict']}; switch {res['switch']}; "
        + (
            f"busy saved {res['busy_saved_ms']:.2f} ms; wall saved "
            f"{res['wall_saved_ms']:.2f} ms; drift {res['untouched_drift_ms']:.2f} ms; "
            f"items {res['items_hit']}/7"
            if res.get("items")
            else f"run {res['run_why']}"
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
