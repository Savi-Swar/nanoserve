"""What the SM clock explains of the LoRA kernel arms' cost on a T4, from the
two committed graphed sessions and the eager study (docs/lora_clock.md).

No session is run here. The inputs are the study files of
docs/lora_graphs_t4.md and docs/lora_kdef_t4.md; a run is one timed decode
of one condition, with its tokens/s (conditions[c].tok_s[run]) and the
GpuWatch summary of the samples taken around it (env.row_gates[i].gpu_during).

The formulas, each a function below:

- elasticity: the slope of log tokens/s on log clock, by least squares.
  "within" fits one condition's runs in one session; "pooled" one condition
  in both sessions with an intercept per session; "all" every condition with
  an intercept per (session, condition), and "all_round" also one per
  (session, round) (a round is a run index: one pass of the rotation).
  "between" is log(mean tokens/s ratio) over log(mean clock ratio) between
  the two sessions, one condition. "relative" is the same between-session
  ratio for an arm's tokens/s over a reference arm's and its clock over the
  reference's: what an arm's own clock gap moved. Each is given for all runs
  and with run 0 dropped, with the lowest and highest value over leaving one
  unit out (a run, or a round where several conditions are fitted at once).
- the paired clock: for each kernel arm and each round, its window clock,
  power and mW per MHz minus the plain model's and minus its two-matmul
  arm's, in the same round.
- what a window covers: GpuWatch samples at least 0.5 s apart from before
  the state's graph capture to after the timed part (the prefill and the
  decode loop, what tokens/s is taken over), and the timed part lasts
  batch * max_tokens / tokens/s, so at least n - floor(timed / 0.5) - 1 of a
  run's n samples fall outside it. With that many samples outside, anywhere
  between the window's lowest and highest clock, the timed part's own mean
  clock is only bounded (loop_bounds).
- the adjusted cost: 1 - (tps_c / tps_base) * (mhz_base / mhz_c) ** beta, at
  beta 0 (the measured cost), at the fitted elasticities and at 1 (the
  proportional adjustment of docs/lora_kdef_t4.md); and the beta at which it
  equals 5% and at which it equals 0.

    python -m bench.lora_clock_summary --out results/lora_clock/summary.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCES = {
    "graphs": "results/lora_graphs_t4/session/lora_study_t4_graphs.json",
    "kdef": "results/lora_kdef_t4/session/lora_study_t4_kdef.json",
    "eager": "results/lora_graphs_t4/session/lora_study_t4_eager.json",
}
GRAPHED = ("graphs", "kdef")
CONDITIONS = ("base", "idle", "mixed", "hotswap", "idle_k", "mixed_k", "hotswap_k")
# each kernel arm and the two-matmul arm that serves the same rows
MATMUL_OF = {"idle_k": "idle", "mixed_k": "mixed", "hotswap_k": "hotswap"}
ROW_ARMS = ("mixed_k", "hotswap_k")  # the arms that decide the roadmap row
INTERVAL_S = 0.5  # bench.compare.GpuWatch: the wait between two samples
TARGET = 0.05  # the row: under 5%
TEMP_MATCH_C = 1.0  # a pair is temperature-matched within this many C
CAP = "sw_power_cap"


# --- the runs -----------------------------------------------------------------


def load_runs(study: dict, session: str) -> list[dict]:
    """One dict per timed run, in the order the session ran them. Raises
    ValueError unless every run of every condition has exactly one entry in
    env.row_gates."""
    args = study["args"]
    tokens = args["batch"] * args["max_tokens"]
    conds = study["conditions"]
    rows, seen = [], set()
    for pos, g in enumerate(study["env"]["row_gates"]):
        c, r, gd = g["cond"], g["run"], g["gpu_during"]
        if (c, r) in seen:
            raise ValueError(f"{session}: run {r} of {c} sampled twice")
        seen.add((c, r))
        tps = conds[c]["tok_s"][r]
        rows.append(
            {
                "session": session,
                "cond": c,
                "run": r,
                "pos": pos,
                "tok_s": tps,
                "timed_s": tokens / tps,
                "mhz": gd["sm_mhz_mean"],
                "mhz_min": gd["sm_mhz_min"],
                "mhz_max": gd["sm_mhz_max"],
                "n": gd["n"],
                "power_w": gd["power_w_mean"],
                "temp_c": gd["temp_c_max"],
                "throttle_seen": list(gd["throttle_seen"]),
                "throttle_share": gd["throttle_share"],
            }
        )
    want = {(c, r) for c, v in conds.items() for r in range(len(v["tok_s"]))}
    if seen != want:
        raise ValueError(f"{session}: runs without a sample: {sorted(want - seen)}")
    return rows


def of(runs: list[dict], cond: str) -> list[dict]:
    return sorted((r for r in runs if r["cond"] == cond), key=lambda r: r["run"])


def mean(xs) -> float:
    return statistics.fmean(xs)


def span(xs) -> list:
    xs = list(xs)
    return [min(xs), max(xs)]


def conditions_of(runs: list[dict]) -> list[str]:
    """The conditions the runs hold, in the study's order."""
    have = {r["cond"] for r in runs}
    return [c for c in CONDITIONS if c in have] + sorted(have - set(CONDITIONS))


# --- elasticity -----------------------------------------------------------------


def fe_slope(groups) -> float:
    """Least-squares slope of y on x with one intercept per group; groups is
    [(xs, ys), ...]. One group is the plain slope."""
    num = den = 0.0
    for xs, ys in groups:
        mx, my = mean(xs), mean(ys)
        num += sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        den += sum((x - mx) ** 2 for x in xs)
    if den == 0.0:
        raise ValueError("no variation in x within any group")
    return num / den


def slope(xs, ys) -> float:
    return fe_slope([(xs, ys)])


def loglog_slope(runs: list[dict], by=None) -> float:
    """Slope of log tokens/s on log clock over runs, one intercept per value
    of by(run) (one intercept in all when by is None)."""
    groups: dict = {}
    for r in runs:
        g = groups.setdefault(by(r) if by else None, ([], []))
        g[0].append(math.log(r["mhz"]))
        g[1].append(math.log(r["tok_s"]))
    return fe_slope(list(groups.values()))


def twoway_slope(runs: list[dict]) -> float:
    """Slope of log tokens/s on log clock with one intercept per (session,
    condition) and one per (session, round). Within a session every condition
    must have the same rounds (the table is balanced), so taking out the row
    mean and the column mean and adding back the grand mean is exact."""
    num = den = 0.0
    for s in sorted({r["session"] for r in runs}):
        rs = [r for r in runs if r["session"] == s]
        conds = sorted({r["cond"] for r in rs})
        rounds = sorted({r["run"] for r in rs})
        cell = {(r["cond"], r["run"]): r for r in rs}
        if len(cell) != len(rs) or len(cell) != len(conds) * len(rounds):
            raise ValueError(f"{s}: not one run per condition and round")

        def resid(key):
            z = {k: math.log(v[key]) for k, v in cell.items()}
            grand = mean(z.values())
            cm = {c: mean(z[c, r] for r in rounds) for c in conds}
            rm = {r: mean(z[c, r] for c in conds) for r in rounds}
            return {k: z[k] - cm[k[0]] - rm[k[1]] + grand for k in z}

        dx, dy = resid("mhz"), resid("tok_s")
        num += sum(dx[k] * dy[k] for k in dx)
        den += sum(v * v for v in dx.values())
    if den == 0.0:
        raise ValueError("no clock variation left")
    return num / den


def log_ratio(runs: list[dict], key: str, a: str, b: str) -> float:
    """log(mean of key in session b / mean in session a)."""
    ma = mean(r[key] for r in runs if r["session"] == a)
    mb = mean(r[key] for r in runs if r["session"] == b)
    return math.log(mb / ma)


def between_slope(runs: list[dict], sessions=GRAPHED) -> float:
    """One condition in two sessions: the change in log mean tokens/s over
    the change in log mean clock."""
    a, b = sessions
    den = log_ratio(runs, "mhz", a, b)
    if den == 0.0:
        raise ValueError("the same mean clock in both sessions")
    return log_ratio(runs, "tok_s", a, b) / den


def relative_slope(runs: list[dict], arm: str, ref: str, sessions=GRAPHED) -> float:
    """An arm against a reference arm in two sessions: the change in
    log(arm tokens/s / reference tokens/s) over the change in
    log(arm clock / reference clock). What is common to both arms in a
    session (the card, the day) cancels."""
    a, b = sessions
    x = [r for r in runs if r["cond"] == arm]
    y = [r for r in runs if r["cond"] == ref]
    num = log_ratio(x, "tok_s", a, b) - log_ratio(y, "tok_s", a, b)
    den = log_ratio(x, "mhz", a, b) - log_ratio(y, "mhz", a, b)
    if den == 0.0:
        raise ValueError(f"{arm}'s clock gap to {ref} is the same in both sessions")
    return num / den


def round_of(r: dict) -> tuple:
    return (r["session"], r["run"])


def leave_one_out(fn, runs: list[dict], unit=None) -> list[float]:
    """[lowest, highest] of fn(runs) with one unit left out: one run, or
    every run sharing unit(run)."""
    if unit is None:
        subsets = [runs[:i] + runs[i + 1 :] for i in range(len(runs))]
    else:
        keys = sorted({unit(r) for r in runs})
        subsets = [[r for r in runs if unit(r) != k] for k in keys]
    return span(fn(s) for s in subsets)


def fit(fn, runs: list[dict], unit=None) -> dict:
    return {"slope": fn(runs), "loo": leave_one_out(fn, runs, unit), "n": len(runs)}


def envelope(fits: list[dict]) -> dict:
    """The range of several fits' slopes and of their leave-one-out ranges."""
    return {
        "min": min(f["slope"] for f in fits),
        "max": max(f["slope"] for f in fits),
        "loo_min": min(f["loo"][0] for f in fits),
        "loo_max": max(f["loo"][1] for f in fits),
    }


def overlap(intervals) -> bool:
    """Whether the closed intervals share a point."""
    intervals = list(intervals)
    return max(i[0] for i in intervals) <= min(i[1] for i in intervals)


def elasticity(runs: list[dict]) -> dict:
    """Every fit, for the runs given (the graphed sessions' runs)."""
    by_s = {s: [r for r in runs if r["session"] == s] for s in GRAPHED}
    conds = conditions_of(runs)
    shared = [c for c in conds if all(of(by_s[s], c) for s in GRAPHED)]
    within = {
        s: {c: fit(loglog_slope, of(by_s[s], c)) for c in conds if of(by_s[s], c)}
        for s in GRAPHED
    }
    between = {c: fit(between_slope, of(runs, c)) for c in shared}

    def session_of(r):
        return r["session"]

    pooled = {
        c: fit(lambda rs: loglog_slope(rs, by=session_of), of(runs, c)) for c in conds
    }

    def cell_of(r):
        return (r["session"], r["cond"])

    every = fit(lambda rs: loglog_slope(rs, by=cell_of), runs, unit=round_of)
    every_round = fit(twoway_slope, runs, unit=round_of)
    relative = {}
    for arm in (a for a in MATMUL_OF if a in shared):
        pair = {}
        for name, ref in (("base", "base"), ("matmul", MATMUL_OF[arm])):
            sub = [r for r in runs if r["cond"] in (arm, ref)]
            pair[name] = fit(
                lambda rs, arm=arm, ref=ref: relative_slope(rs, arm, ref),
                sub,
                unit=round_of,
            )
        relative[arm] = pair
    rel = [relative[a][k] for a in relative for k in ("base", "matmul")]
    return {
        "within": within,
        "between": between,
        "pooled": pooled,
        "all": every,
        "all_round": every_round,
        "relative": relative,
        "ranges": {
            "within": envelope([f for s in within.values() for f in s.values()]),
            "between": envelope(list(between.values())),
            "pooled": envelope(list(pooled.values())),
            "relative": envelope(rel),
        },
    }


# --- what a window covers, and the clock by arm ------------------------------------


def untimed_min(n: int, timed_s: float, interval: float = INTERVAL_S) -> int:
    """The fewest of a run's n samples that fall outside its timed part: the
    samples are at least `interval` apart, so timed_s seconds hold at most
    floor(timed_s / interval) + 1 of them."""
    return max(0, n - (math.floor(timed_s / interval) + 1))


def interior_mhz(n: int, mhz: float, lo: float, hi: float) -> float:
    """The mean clock of a run's samples without its lowest and its highest
    one (a window's lowest sample is near the card's idle clock)."""
    return (n * mhz - lo - hi) / (n - 2)


def loop_bounds(n: int, mhz: float, lo: float, hi: float, untimed: int) -> list:
    """[lowest, highest] mean clock the samples inside the timed loop can
    have, when `untimed` of the n samples fall outside it and every sample is
    between lo and hi: the untimed ones all at hi, or all at lo."""
    if untimed == 0:
        return [mhz, mhz]
    k = n - untimed
    low = (n * mhz - untimed * hi) / k
    high = (n * mhz - untimed * lo) / k
    return [max(lo, low), min(hi, high)]


def loop_mhz(r: dict, extra: int = 0) -> list:
    """loop_bounds at the fewest untimed samples the run can have, plus
    `extra` more. More untimed samples only widen it."""
    u = min(untimed_min(r["n"], r["timed_s"]) + extra, r["n"] - 1)
    return loop_bounds(r["n"], r["mhz"], r["mhz_min"], r["mhz_max"], u)


def survives(a: list[dict], b: list[dict], extra_a: int, extra_b: int) -> int:
    """Rounds in which the arm's highest loop clock is below the reference's
    lowest, with extra_a and extra_b more untimed samples than the fewest."""
    return sum(loop_mhz(x, extra_a)[1] < loop_mhz(y, extra_b)[0] for x, y in zip(a, b))


def mw_per_mhz(r: dict) -> float:
    return 1000.0 * r["power_w"] / r["mhz"]


def interior(r: dict) -> float:
    return interior_mhz(r["n"], r["mhz"], r["mhz_min"], r["mhz_max"])


def condition_stats(runs: list[dict]) -> dict:
    """Per condition of one session: the means the frozen docs use (tokens/s,
    clock, power) and the per-run ranges."""
    base = mean(r["tok_s"] for r in of(runs, "base"))
    out = {}
    for c in conditions_of(runs):
        rs = of(runs, c)
        out[c] = {
            "runs": len(rs),
            "tok_s": mean(r["tok_s"] for r in rs),
            "cost": 1.0 - mean(r["tok_s"] for r in rs) / base,
            "mhz": mean(r["mhz"] for r in rs),
            "mhz_runs": span(r["mhz"] for r in rs),
            "mhz_min_runs": span(r["mhz_min"] for r in rs),
            "power_w": mean(r["power_w"] for r in rs),
            "power_w_runs": span(r["power_w"] for r in rs),
            "mw_per_mhz": mean(mw_per_mhz(r) for r in rs),
            "mw_per_mhz_runs": span(mw_per_mhz(r) for r in rs),
            "temp_c_runs": span(r["temp_c"] for r in rs),
            "throttle_share_runs": span(r["throttle_share"] for r in rs),
            "n_runs": span(r["n"] for r in rs),
            "timed_s_runs": span(r["timed_s"] for r in rs),
            "untimed_min_runs": span(untimed_min(r["n"], r["timed_s"]) for r in rs),
            # the smallest share of a run's samples outside its timed part
            "untimed_share_min": min(
                untimed_min(r["n"], r["timed_s"]) / r["n"] for r in rs
            ),
        }
    return out


def paired(runs: list[dict], arm: str, ref: str) -> dict:
    """arm minus ref, round by round, in one session."""
    a, b = of(runs, arm), of(runs, ref)
    if [r["run"] for r in a] != [r["run"] for r in b]:
        raise ValueError(f"{arm} and {ref} do not share their rounds")
    d_mhz = [x["mhz"] - y["mhz"] for x, y in zip(a, b)]
    d_int = [interior(x) - interior(y) for x, y in zip(a, b)]
    d_w = [x["power_w"] - y["power_w"] for x, y in zip(a, b)]
    d_q = [mw_per_mhz(x) - mw_per_mhz(y) for x, y in zip(a, b)]
    d_t = [x["temp_c"] - y["temp_c"] for x, y in zip(a, b)]
    matched = [d for d, t in zip(d_mhz, d_t) if abs(t) <= TEMP_MATCH_C]
    la, lb = [loop_mhz(r) for r in a], [loop_mhz(r) for r in b]
    return {
        "arm": arm,
        "ref": ref,
        "rounds": len(a),
        "lower": sum(d < 0 for d in d_mhz),
        "interior_lower": sum(d < 0 for d in d_int),
        # the arm's loop clock is below the reference's whatever the untimed
        # samples read, at the fewest untimed samples each run can have
        "loop_lower": sum(x[1] < y[0] for x, y in zip(la, lb)),
        # the same with more untimed samples: one more in the arm's runs,
        # one more in both, two more in both
        "loop_lower_arm1": survives(a, b, 1, 0),
        "loop_lower_both1": survives(a, b, 1, 1),
        "loop_lower_both2": survives(a, b, 2, 2),
        "mw_per_mhz_higher": sum(d > 0 for d in d_q),
        "power_higher": sum(d > 0 for d in d_w),
        "temp_matched": {"rounds": len(matched), "lower": sum(d < 0 for d in matched)},
        "d_mhz": d_mhz,
        "d_mhz_mean": mean(d_mhz),
        "d_interior_mhz": d_int,
        "arm_loop_mhz": la,
        "ref_loop_mhz": lb,
        "d_power_w": d_w,
        "d_power_w_mean": mean(d_w),
        "d_mw_per_mhz": d_q,
        "d_temp_c": d_t,
        "clock_gap": 1.0 - mean(r["mhz"] for r in a) / mean(r["mhz"] for r in b),
    }


COUNTS = (
    "rounds",
    "lower",
    "interior_lower",
    "loop_lower",
    "loop_lower_arm1",
    "loop_lower_both1",
    "loop_lower_both2",
    "mw_per_mhz_higher",
    "power_higher",
)


def tally(pairs: list[dict]) -> dict:
    out = {k: sum(p[k] for p in pairs) for k in COUNTS}
    out["temp_matched"] = {
        k: sum(p["temp_matched"][k] for p in pairs) for k in ("rounds", "lower")
    }
    return out


def kernel_lowest(runs: list[dict]) -> dict:
    """The rounds of one session in which every kernel arm's window clock is
    below every other arm's, and the chance of that many or more if the arms
    of a round were exchangeable: a round has it by chance once in
    C(arms, kernel arms), independently of the other rounds."""
    rounds = sorted({r["run"] for r in runs})
    hit = 0
    for i in rounds:
        rs = [r for r in runs if r["run"] == i]
        k = [r["mhz"] for r in rs if r["cond"] in MATMUL_OF]
        o = [r["mhz"] for r in rs if r["cond"] not in MATMUL_OF]
        hit += max(k) < min(o)
    conds = {r["cond"] for r in runs}
    nk = sum(c in MATMUL_OF for c in conds)
    p = 1.0 / math.comb(len(conds), nk)
    n = len(rounds)
    chance = sum(
        math.comb(n, j) * p**j * (1.0 - p) ** (n - j) for j in range(hit, n + 1)
    )
    return {"rounds": n, "all_kernel_lowest": hit, "chance": chance}


def clock(by_s: dict) -> dict:
    """The kernel arms' window clock against the plain model's and the
    two-matmul arms', per graphed session, and the eager study's."""
    sessions = {}
    for s in GRAPHED:
        runs = by_s[s]
        arms = [a for a in MATMUL_OF if of(runs, a)]
        sessions[s] = {
            "conditions": condition_stats(runs),
            "pairs": {
                a: {
                    "base": paired(runs, a, "base"),
                    "matmul": paired(runs, a, MATMUL_OF[a]),
                }
                for a in arms
            },
            "rounds": kernel_lowest(runs),
            "throttle_seen": sorted({t for r in runs for t in r["throttle_seen"]}),
            "throttle_share_runs": span(r["throttle_share"] for r in runs),
            "power_w_runs": span(r["power_w"] for r in runs),
        }
    pairs = [
        p for s in sessions.values() for a in s["pairs"].values() for p in a.values()
    ]
    eager = by_s["eager"]
    e_arms = [a for a in MATMUL_OF if of(eager, a)]
    return {
        "sessions": sessions,
        "totals": {
            "base": tally([p for p in pairs if p["ref"] == "base"]),
            "matmul": tally([p for p in pairs if p["ref"] != "base"]),
            "all": tally(pairs),
        },
        "rounds": {
            "rounds": sum(s["rounds"]["rounds"] for s in sessions.values()),
            "all_kernel_lowest": sum(
                s["rounds"]["all_kernel_lowest"] for s in sessions.values()
            ),
        },
        "eager": {
            "conditions": condition_stats(eager),
            "runs": len(eager),
            "capped_runs": sum(CAP in r["throttle_seen"] for r in eager),
            "throttle_seen": sorted({t for r in eager for t in r["throttle_seen"]}),
            "throttle_share_runs": span(r["throttle_share"] for r in eager),
            "mhz_runs": span(r["mhz"] for r in eager),
            "power_w_runs": span(r["power_w"] for r in eager),
            "pairs": {
                a: {
                    "base": paired(eager, a, "base"),
                    "matmul": paired(eager, a, MATMUL_OF[a]),
                }
                for a in e_arms
            },
        },
    }


# --- the adjusted cost -----------------------------------------------------------


def adjusted_cost(
    tps: float, tps_base: float, mhz: float, mhz_base: float, beta: float
) -> float:
    """1 - (tps / tps_base) * (mhz_base / mhz) ** beta: the cost left if
    tokens/s moved with the clock at elasticity beta and the arm had run at
    the plain model's clock. beta 0 is the measured cost, beta 1 the
    proportional adjustment (tokens/s per MHz)."""
    return 1.0 - (tps / tps_base) * (mhz_base / mhz) ** beta


def beta_at(cost: float, clock_ratio: float, target: float) -> float | None:
    """The beta at which the adjusted cost equals target, for a measured
    cost and clock_ratio = mhz_base / mhz. None when the arm's clock is not
    below the plain model's (no beta lowers its cost)."""
    if clock_ratio <= 1.0:
        return None
    return math.log((1.0 - target) / (1.0 - cost)) / math.log(clock_ratio)


def cost_by_round(runs: list[dict], arm: str) -> list[float]:
    return [
        1.0 - a["tok_s"] / b["tok_s"] for a, b in zip(of(runs, arm), of(runs, "base"))
    ]


def adjusted(by_s: dict, betas: dict) -> dict:
    out = {}
    for s in GRAPHED:
        runs = by_s[s]
        b_tps = mean(r["tok_s"] for r in of(runs, "base"))
        b_mhz = mean(r["mhz"] for r in of(runs, "base"))
        arms = {}
        for arm in (a for a in MATMUL_OF if of(runs, a)):
            tps = mean(r["tok_s"] for r in of(runs, arm))
            mhz = mean(r["mhz"] for r in of(runs, arm))
            cost = 1.0 - tps / b_tps
            arms[arm] = {
                "cost": cost,
                "cost_by_round": cost_by_round(runs, arm),
                "clock_ratio": b_mhz / mhz,
                "at": {
                    k: adjusted_cost(tps, b_tps, mhz, b_mhz, b)
                    for k, b in betas.items()
                },
                "beta_at_target": beta_at(cost, b_mhz / mhz, TARGET),
                "beta_at_zero": beta_at(cost, b_mhz / mhz, 0.0),
            }
        out[s] = arms
    row = [out[s][a] for s in GRAPHED for a in ROW_ARMS]
    every = [a for s in GRAPHED for a in out[s].values()]
    need = [a["beta_at_target"] for a in row]
    most = [a["beta_at_zero"] for a in every]
    return {
        "betas": betas,
        "sessions": out,
        # the smallest beta that puts both row arms under 5% in both
        # sessions, and the largest that leaves no arm a cost below zero
        "beta_row_under_target": None if None in need else max(need),
        "beta_no_cost_below_zero": None if None in most else min(most),
        "row_under_target_at": {
            k: all(a["at"][k] < TARGET for a in row) for k in betas
        },
    }


# --- the whole -------------------------------------------------------------------


def read(root: str = ROOT) -> dict:
    out = {}
    for s, rel in SOURCES.items():
        with open(os.path.join(root, rel)) as f:
            out[s] = load_runs(json.load(f), s)
    return out


def summarize(by_s: dict) -> dict:
    runs = [r for s in GRAPHED for r in by_s[s]]
    late = [r for r in runs if r["run"] != 0]
    el = {"all_runs": elasticity(runs), "no_run0": elasticity(late)}
    a = el["all_runs"]
    rel_base = [a["relative"][arm]["base"]["slope"] for arm in a["relative"]]
    betas = {
        "measured": 0.0,
        "relative": max(rel_base),
        "within": a["all_round"]["slope"],
        "pooled": a["all"]["slope"],
        "between": a["ranges"]["between"]["max"],
        "proportional": 1.0,
    }
    points = [a["all_round"]["slope"], a["all"]["slope"]]
    points += [f["slope"] for f in a["between"].values()]
    points += [f["slope"] for p in a["relative"].values() for f in p.values()]
    el["supported"] = {
        "low": min(points),
        "high": max(points),
        # one elasticity would need the fit within rounds and the fits
        # between sessions to agree within their leave-one-out ranges
        "within_meets_between": overlap(
            [
                a["all_round"]["loo"],
                [a["ranges"]["between"]["loo_min"], a["ranges"]["between"]["loo_max"]],
            ]
        ),
        "relative_meets_between": overlap(
            [
                [
                    a["ranges"]["relative"]["loo_min"],
                    a["ranges"]["relative"]["loo_max"],
                ],
                [a["ranges"]["between"]["loo_min"], a["ranges"]["between"]["loo_max"]],
            ]
        ),
    }
    return {
        "sources": SOURCES,
        "interval_s": INTERVAL_S,
        "target": TARGET,
        "elasticity": el,
        "clock": clock(by_s),
        "adjusted": adjusted(by_s, betas),
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", default=ROOT, help="the repo holding the study files")
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    res = summarize(read(a.root))
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            f.write(json.dumps(res, indent=1) + "\n")
    el, adj = res["elasticity"], res["adjusted"]
    print(
        json.dumps(
            {
                "elasticity": el["supported"],
                "kernel_clock_lower": res["clock"]["totals"]["all"],
                "beta_row_under_target": adj["beta_row_under_target"],
                "beta_no_cost_below_zero": adj["beta_no_cost_below_zero"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
