"""bench.lora_clock_summary: the elasticity fits, the paired clocks, what a
sample window covers and the adjusted cost, each on a hand-made example;
the committed summary against the script on the committed study files; and
docs/lora_clock.md against the summary."""

import inspect
import json
import math
import pathlib
import re

import pytest

from bench import lora_clock_summary as lc

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "lora_clock.md"
SUMMARY = ROOT / "results" / "lora_clock" / "summary.json"


def _run(cond, run, tok_s, mhz, session="s", **kw):
    r = {
        "session": session,
        "cond": cond,
        "run": run,
        "pos": 0,
        "tok_s": tok_s,
        "timed_s": 4.0,
        "mhz": mhz,
        "mhz_min": mhz,
        "mhz_max": mhz,
        "n": 10,
        "power_w": 60.0,
        "temp_c": 70.0,
        "throttle_seen": ["sw_power_cap"],
        "throttle_share": 1.0,
    }
    return {**r, **kw}


# --- the fits -------------------------------------------------------------------


def test_the_slope_by_hand():
    assert lc.slope([0, 1, 2], [1, 3, 5]) == pytest.approx(2.0)
    # sxy = 8/3 + 1/3 + 5 = 8, sxx = 16/9 + 1/9 + 25/9 = 14/3
    assert lc.slope([1, 2, 4], [2, 3, 7]) == pytest.approx(12 / 7)
    with pytest.raises(ValueError):
        lc.slope([3, 3], [1, 2])


def test_an_intercept_per_group_by_hand():
    # the groups' own slopes are 1 and 3, weighted by their sxx (2 and 8)
    g1, g2 = ([0, 2], [0, 2]), ([0, 4], [5, 17])
    assert lc.fe_slope([g1, g2]) == pytest.approx((2 + 24) / (2 + 8))
    # one line apart by a constant: the constant is the group's intercept
    assert lc.fe_slope([([0, 1], [1, 3]), ([5, 7], [50, 54])]) == pytest.approx(2.0)
    # without the intercepts the same points give another slope
    assert lc.slope([0, 1, 5, 7], [1, 3, 50, 54]) != pytest.approx(2.0)


def test_log_tokens_on_log_clock():
    runs = [_run("base", i, 3.0 * m**0.5, m) for i, m in enumerate((900, 1000, 1300))]
    assert lc.loglog_slope(runs) == pytest.approx(0.5)
    # a second session at another level: its own intercept keeps the slope
    more = [
        _run("base", i, 7.0 * m**0.5, m, session="t")
        for i, m in enumerate((500, 700, 800))
    ]
    by = lc.loglog_slope(runs + more, by=lambda r: r["session"])
    assert by == pytest.approx(0.5)
    assert lc.loglog_slope(runs + more) != pytest.approx(0.5)


def test_the_two_way_slope_by_hand():
    # log clock [[0, 0], [0, 4]] and log tokens/s [[0, 0], [0, 2]] by
    # (condition, round): the residuals are +-1 and +-0.5, the slope 0.5
    e = math.exp
    runs = [
        _run("base", 0, e(0), e(0)),
        _run("base", 1, e(0), e(0)),
        _run("mixed", 0, e(0), e(0)),
        _run("mixed", 1, e(2), e(4)),
    ]
    assert lc.twoway_slope(runs) == pytest.approx(0.5)


def test_the_two_way_slope_takes_out_what_a_round_shares():
    # tokens/s = condition level * round level * clock ** 0.4; the round
    # level rises with the round's clocks, so a fit without round intercepts
    # reads it as the clock
    level = {"base": 2.0, "mixed": 1.5, "mixed_k": 1.9}
    warm = {0: 1.3, 1: 1.0, 2: 0.9}
    mhz = {
        ("base", 0): 1400, ("base", 1): 1200, ("base", 2): 1100,
        ("mixed", 0): 1350, ("mixed", 1): 1290, ("mixed", 2): 1000,
        ("mixed_k", 0): 1300, ("mixed_k", 1): 1010, ("mixed_k", 2): 1050,
    }  # fmt: skip
    runs = [_run(c, r, level[c] * warm[r] * m**0.4, m) for (c, r), m in mhz.items()]
    assert lc.twoway_slope(runs) == pytest.approx(0.4)
    assert lc.loglog_slope(runs, by=lambda r: r["cond"]) > 0.6
    # a hole in the table is refused, not fitted
    with pytest.raises(ValueError):
        lc.twoway_slope(runs[:-1])


def test_the_between_session_slope_by_hand():
    a = [_run("base", 0, 90, 900, "graphs"), _run("base", 1, 110, 1100, "graphs")]
    b = [_run("base", 0, 80, 800, "kdef"), _run("base", 1, 100, 820, "kdef")]
    # mean tokens/s 100 -> 90, mean clock 1000 -> 810 = 0.9 ** 2
    assert lc.between_slope(a + b) == pytest.approx(0.5)
    b[1]["mhz"] = 1200.0  # the same mean clock: nothing to fit
    with pytest.raises(ValueError):
        lc.between_slope(a + b)


def test_the_relative_slope_by_hand():
    runs = [
        _run("mixed_k", 0, 100, 1000, "graphs"),
        _run("base", 0, 100, 1000, "graphs"),
        _run("mixed_k", 0, 81, 729, "kdef"),
        _run("base", 0, 90, 900, "kdef"),
    ]
    # the arm's tokens/s over base's: 1 -> 0.9; its clock over base's: 1 -> 0.81
    assert lc.relative_slope(runs, "mixed_k", "base") == pytest.approx(0.5)
    # what both arms share in a session cancels
    for r in runs:
        if r["session"] == "kdef":
            r["tok_s"] *= 0.7
            r["mhz"] *= 0.8
    assert lc.relative_slope(runs, "mixed_k", "base") == pytest.approx(0.5)
    # the same gap in both sessions: nothing to fit
    runs[2]["mhz"] = runs[3]["mhz"]
    with pytest.raises(ValueError):
        lc.relative_slope(runs, "mixed_k", "base")


def test_leave_one_out_by_run_and_by_round():
    runs = [_run("base", i, t, 1000.0) for i, t in enumerate((1.0, 2.0, 6.0))]

    def top(rs):
        return sum(r["tok_s"] for r in rs)

    assert lc.leave_one_out(top, runs) == [3.0, 8.0]
    both = runs + [_run("mixed", i, 10.0, 1000.0) for i in range(3)]
    # a round takes both conditions' runs with it
    assert lc.leave_one_out(top, both, unit=lc.round_of) == [23.0, 28.0]
    f = lc.fit(top, runs)
    assert f == {"slope": 9.0, "loo": [3.0, 8.0], "n": 3}


def test_the_envelope_and_the_overlap():
    fits = [{"slope": 0.3, "loo": [0.1, 0.5]}, {"slope": 0.6, "loo": [0.2, 0.9]}]
    assert lc.envelope(fits) == {"min": 0.3, "max": 0.6, "loo_min": 0.1, "loo_max": 0.9}
    assert lc.overlap([[0.1, 0.5], [0.5, 0.9]])
    assert not lc.overlap([[0.1, 0.5], [0.51, 0.9]])
    assert not lc.overlap([[0.1, 0.9], [0.2, 0.3], [0.4, 0.5]])


# --- what a window covers ---------------------------------------------------------


@pytest.mark.parametrize(
    "n, timed, out",
    [
        (13, 3.996, 5),  # 0.0, 0.5 ... 3.5: eight samples fit in 3.996 s
        (13, 4.0, 4),  # and a ninth at exactly 4.0
        (9, 4.13, 0),
        (9, 3.72, 1),
        (3, 0.4, 2),
        (2, 60.0, 0),
    ],
)
def test_the_fewest_samples_outside_the_timed_part(n, timed, out):
    assert lc.untimed_min(n, timed) == out


def test_the_interval_is_gpu_watchs():
    from bench.compare import GpuWatch

    assert inspect.signature(GpuWatch).parameters["interval"].default == lc.INTERVAL_S
    assert lc.untimed_min(13, 3.996, interval=1.0) == 9


def test_the_interior_clock_by_hand():
    assert lc.interior_mhz(4, 1000.0, 400.0, 1200.0) == pytest.approx(1200.0)
    assert lc.interior_mhz(5, 1000.0, 500.0, 1500.0) == pytest.approx(1000.0)


def test_the_loop_bounds_by_hand():
    # ten samples at a mean of 1000; two outside, both at 1500 or both at 500
    assert lc.loop_bounds(10, 1000.0, 500.0, 1500.0, 2) == pytest.approx([875, 1125])
    assert lc.loop_bounds(10, 1000.0, 500.0, 1500.0, 0) == [1000.0, 1000.0]
    # never outside the window's own lowest and highest sample
    assert lc.loop_bounds(4, 1000.0, 950.0, 1100.0, 3) == pytest.approx([950, 1100])
    # more samples outside only widen it
    lo2, hi2 = lc.loop_bounds(10, 1000.0, 500.0, 1500.0, 2)
    lo3, hi3 = lc.loop_bounds(10, 1000.0, 500.0, 1500.0, 3)
    assert lo3 < lo2 and hi3 > hi2
    r = _run("base", 0, 1024.0, 1000.0, n=10, mhz_min=500.0, mhz_max=1500.0)
    # 4 s of timed part hold at most nine samples: one outside
    assert lc.loop_mhz(r) == pytest.approx([(10000 - 1500) / 9, (10000 - 500) / 9])


# --- the paired clock -------------------------------------------------------------


def _pair_session():
    k = dict(n=10, timed_s=4.6)  # ten samples fit: none outside
    wide = dict(n=10, timed_s=3.9, mhz_min=500.0, mhz_max=1500.0)  # two outside
    return [
        # round 0: the arm 100 MHz lower, the same watts, 3 C apart
        _run("mixed_k", 0, 95, 900.0, power_w=63.0, temp_c=73.0, **k),
        _run("base", 0, 100, 1000.0, power_w=63.0, temp_c=70.0, **wide),
        _run("mixed", 0, 80, 1000.0, power_w=64.0, temp_c=76.0, **k),
        # round 1: a tie in clock, the arm 2 W above base, 1 C apart
        _run("mixed_k", 1, 95, 1000.0, power_w=62.0, temp_c=71.0, **k),
        _run("base", 1, 100, 1000.0, power_w=60.0, temp_c=70.0, **wide),
        _run("mixed", 1, 80, 1010.0, power_w=62.0, temp_c=72.0, **k),
        # round 2: the arm above base, below its two-matmul arm
        _run("mixed_k", 2, 95, 1050.0, power_w=63.0, temp_c=70.0, **k),
        _run("base", 2, 100, 1000.0, power_w=63.0, temp_c=70.0, **wide),
        _run("mixed", 2, 80, 1100.0, power_w=66.0, temp_c=70.0, **k),
    ]


def test_the_paired_counts_by_hand():
    runs = _pair_session()
    p = lc.paired(runs, "mixed_k", "base")
    assert p["rounds"] == 3
    assert p["d_mhz"] == [-100.0, 0.0, 50.0]
    assert p["lower"] == 1  # a tie is not lower
    assert p["d_mhz_mean"] == pytest.approx(-50 / 3)
    assert p["d_power_w"] == [0.0, 2.0, 0.0] and p["power_higher"] == 1
    assert p["d_power_w_mean"] == pytest.approx(2 / 3)
    # 63/900 against 63/1000; 62/1000 against 60/1000; 63/1050 against 63/1000
    assert p["d_mw_per_mhz"] == pytest.approx([7.0, 2.0, -3.0])
    assert p["mw_per_mhz_higher"] == 2
    assert p["d_temp_c"] == [3.0, 1.0, 0.0]
    # within 1 C, the edge included: rounds 1 and 2, neither lower
    assert p["temp_matched"] == {"rounds": 2, "lower": 0}
    # base without its lowest and highest sample: (10000 - 2000) / 8 = 1000
    assert p["d_interior_mhz"] == pytest.approx([-100.0, 0.0, 50.0])
    assert p["interior_lower"] == 1
    # base's timed part, two samples outside: 875 to 1125; the arm's is exact
    assert p["ref_loop_mhz"] == [pytest.approx([875, 1125])] * 3
    assert p["arm_loop_mhz"] == [[900.0, 900.0], [1000.0, 1000.0], [1050.0, 1050.0]]
    assert p["loop_lower"] == 0  # 900 is inside base's bounds
    assert p["clock_gap"] == pytest.approx(1 - 2950 / 3000)
    m = lc.paired(runs, "mixed_k", "mixed")
    assert m["d_mhz"] == [-100.0, -10.0, -50.0] and m["lower"] == 3
    # 3 C cooler than its two-matmul arm in round 0: apart, either way round
    assert m["d_temp_c"] == [-3.0, -1.0, 0.0]
    assert m["temp_matched"] == {"rounds": 2, "lower": 2}
    assert m["loop_lower"] == 3 and m["power_higher"] == 0
    assert m["mw_per_mhz_higher"] == 2  # 63/1050 = 60/1000 = 66/1100: a tie


def test_the_loop_count_needs_the_arm_wholly_below():
    runs = _pair_session()
    for r in runs:
        if r["cond"] == "mixed_k":
            r.update(n=10, timed_s=3.9, mhz=800.0, mhz_min=500.0, mhz_max=1500.0)
    # arm 625 to 875 against base 875 to 1125: they touch in every round
    assert lc.paired(runs, "mixed_k", "base")["loop_lower"] == 0
    for r in runs:
        if r["cond"] == "mixed_k":
            r["mhz"] = 799.0
    assert lc.paired(runs, "mixed_k", "base")["loop_lower"] == 3


def test_pairs_need_the_same_rounds():
    runs = _pair_session()
    with pytest.raises(ValueError):
        lc.paired(
            [r for r in runs if (r["cond"], r["run"]) != ("base", 1)],
            *("mixed_k", "base"),
        )


def test_the_tally_adds_the_pairs():
    runs = _pair_session()
    t = lc.tally(
        [lc.paired(runs, "mixed_k", "base"), lc.paired(runs, "mixed_k", "mixed")]
    )
    assert t == {
        "rounds": 6,
        "lower": 4,
        "interior_lower": 4,
        "loop_lower": 3,
        # the kernel runs' samples all read one clock: no wider with more
        "loop_lower_arm1": 3,
        "loop_lower_both1": 3,
        "loop_lower_both2": 3,
        "mw_per_mhz_higher": 4,
        "power_higher": 1,
        "temp_matched": {"rounds": 4, "lower": 2},
    }


def test_more_untimed_samples_widen_the_bounds_by_hand():
    k = dict(n=10, timed_s=4.6)  # none outside at the fewest
    arm = _run("mixed_k", 0, 95, 900.0, mhz_min=500.0, mhz_max=1300.0, **k)
    ref = _run("mixed", 0, 80, 1000.0, mhz_min=700.0, mhz_max=1300.0, **k)
    assert lc.loop_mhz(arm) == [900.0, 900.0]
    # one more in the arm: its highest is (9000 - 500) / 9
    assert lc.loop_mhz(arm, 1)[1] == pytest.approx(8500 / 9)
    # one more in the reference: its lowest is (10000 - 1300) / 9
    assert lc.loop_mhz(ref, 1)[0] == pytest.approx(8700 / 9)
    # two more each: 8000 / 8 = 1000 against 7400 / 8 = 925, no longer below
    assert lc.loop_mhz(arm, 2)[1] == pytest.approx(1000.0)
    assert lc.loop_mhz(ref, 2)[0] == pytest.approx(925.0)
    assert [
        lc.survives([arm], [ref], a, b) for a, b in [(0, 0), (1, 0), (1, 1), (2, 2)]
    ] == [1, 1, 1, 0]
    p = lc.paired([arm, ref], "mixed_k", "mixed")
    assert (p["loop_lower"], p["loop_lower_arm1"]) == (1, 1)
    assert (p["loop_lower_both1"], p["loop_lower_both2"]) == (1, 0)
    # never all of a run's samples outside it
    assert lc.loop_mhz(arm, 50) == lc.loop_bounds(10, 900.0, 500.0, 1300.0, 9)


def test_the_rounds_with_every_kernel_arm_lowest():
    runs = _pair_session()
    k = lc.kernel_lowest(runs)
    # round 0 only: a tie with base in round 1, above base in round 2
    assert k["rounds"] == 3 and k["all_kernel_lowest"] == 1
    # one arm of three is lowest by chance once in three; once or more in 3
    assert k["chance"] == pytest.approx(1 - (2 / 3) ** 3)
    for r in runs:
        if r["cond"] == "mixed_k":
            r["mhz"] = 100.0
    k = lc.kernel_lowest(runs)
    assert k["all_kernel_lowest"] == 3 and k["chance"] == pytest.approx(1 / 27)
    # two kernel arms: both must be below every other arm
    more = runs + [_run("hotswap_k", i, 90, 1000.0) for i in range(3)]
    more += [_run("hotswap", i, 80, 1000.0) for i in range(3)]
    assert lc.kernel_lowest(more)["all_kernel_lowest"] == 0
    for r in more:
        if r["cond"] == "hotswap_k":
            r["mhz"] = 999.0
    k = lc.kernel_lowest(more)
    # five arms, two of them kernel arms: once in C(5, 2) = 10
    assert k["all_kernel_lowest"] == 3 and k["chance"] == pytest.approx(1e-3)


def test_the_condition_stats_by_hand():
    runs = _pair_session()
    # one of base's runs with twelve samples: four of them outside
    next(r for r in runs if (r["cond"], r["run"]) == ("base", 2))["n"] = 12
    st = lc.condition_stats(runs)
    assert list(st) == ["base", "mixed", "mixed_k"]
    k = st["mixed_k"]
    assert k["tok_s"] == 95 and k["cost"] == pytest.approx(0.05)
    assert k["mhz"] == pytest.approx(2950 / 3) and k["mhz_runs"] == [900.0, 1050.0]
    assert k["power_w"] == pytest.approx(188 / 3)
    assert k["mw_per_mhz"] == pytest.approx((70 + 62 + 60) / 3)
    assert k["mw_per_mhz_runs"] == pytest.approx([60.0, 70.0])
    assert k["untimed_min_runs"] == [0, 0] and k["untimed_share_min"] == 0.0
    assert st["base"]["n_runs"] == [10, 12]
    assert st["base"]["untimed_min_runs"] == [2, 4]
    # 2 of 10, 2 of 10 and 4 of 12
    assert st["base"]["untimed_share_min"] == pytest.approx(0.2)
    assert st["base"]["cost"] == 0.0 and st["mixed"]["cost"] == pytest.approx(0.2)


# --- the adjusted cost ------------------------------------------------------------


def test_the_adjusted_cost_by_hand():
    assert lc.adjusted_cost(90, 100, 900, 1000, 0) == pytest.approx(0.10)
    assert lc.adjusted_cost(90, 100, 900, 1000, 1) == pytest.approx(0.0)
    assert lc.adjusted_cost(90, 100, 900, 1000, 0.5) == pytest.approx(1 - 0.9**0.5)
    assert lc.adjusted_cost(90, 100, 900, 1000, 2) == pytest.approx(1 - 1 / 0.9)
    # an arm at a higher clock than the plain model: the adjustment adds
    assert lc.adjusted_cost(90, 100, 1250, 1000, 1) == pytest.approx(0.28)


def test_the_beta_at_a_cost_by_hand():
    assert lc.beta_at(0.10, 1 / 0.9, 0.0) == pytest.approx(1.0)
    b = lc.beta_at(0.10, 1 / 0.9, 0.05)
    assert b == pytest.approx(math.log(0.95 / 0.9) / math.log(1 / 0.9))
    assert 0.5 < b < 0.52
    assert lc.adjusted_cost(90, 100, 900, 1000, b) == pytest.approx(0.05)
    # a cost already under the target: a beta below zero
    assert lc.beta_at(0.04, 1.1, 0.05) < 0
    assert lc.beta_at(0.10, 1.0, 0.05) is None and lc.beta_at(0.10, 0.9, 0.05) is None


def _two_sessions(rounds=2, idle_k=None):
    """base, both row arms and their two-matmul arms in two sessions; with
    idle_k, the second session also has that arm at that tokens/s."""
    out = []
    for s, base, mk, hk, kmhz in (
        ("graphs", 100.0, 96.0, 92.0, 900.0),
        ("kdef", 90.0, 84.6, 81.0, 810.0),
    ):
        for i in range(rounds):
            out.append(_run("base", i, base, 1000.0, s))
            out.append(_run("mixed", i, 70.0, 1000.0, s))
            out.append(_run("hotswap", i, 70.0, 1000.0, s))
            out.append(_run("mixed_k", i, mk, kmhz, s))
            out.append(_run("hotswap_k", i, hk, kmhz, s))
            if idle_k and s == "kdef":
                out.append(_run("idle_k", i, idle_k, kmhz, s))
    return out


def test_the_adjusted_table_on_a_hand_made_pair_of_sessions():
    runs = _two_sessions()
    by = {s: [r for r in runs if r["session"] == s] for s in lc.GRAPHED}
    a = lc.adjusted(by, {"measured": 0.0, "tenth": 0.1, "half": 0.5})
    g, k = a["sessions"]["graphs"], a["sessions"]["kdef"]
    assert list(g) == ["mixed_k", "hotswap_k"]
    assert g["mixed_k"]["cost"] == pytest.approx(0.04)
    assert g["mixed_k"]["cost_by_round"] == pytest.approx([0.04, 0.04])
    assert g["mixed_k"]["clock_ratio"] == pytest.approx(1 / 0.9)
    assert g["mixed_k"]["at"]["measured"] == pytest.approx(0.04)
    assert g["mixed_k"]["at"]["half"] == pytest.approx(1 - 0.96 / 0.9**0.5)
    assert g["hotswap_k"]["at"]["tenth"] == pytest.approx(1 - 0.92 / 0.9**0.1)
    assert k["hotswap_k"]["cost"] == pytest.approx(0.10)
    assert k["hotswap_k"]["clock_ratio"] == pytest.approx(1 / 0.81)
    assert k["hotswap_k"]["beta_at_zero"] == pytest.approx(0.5)
    # the row needs the largest beta of the four row arms; no cost below zero
    # needs the smallest zero crossing of any arm
    need = {s: {x: v[x]["beta_at_target"] for x in v} for s, v in a["sessions"].items()}
    assert need["graphs"]["mixed_k"] < 0 < need["kdef"]["mixed_k"]
    assert a["beta_row_under_target"] == pytest.approx(need["graphs"]["hotswap_k"])
    assert need["graphs"]["hotswap_k"] == pytest.approx(
        math.log(0.95 / 0.92) / math.log(1 / 0.9)
    )
    assert a["beta_no_cost_below_zero"] == pytest.approx(
        math.log(1 / 0.94) / math.log(1 / 0.81)
    )
    # at 0.1 hotswap_k is still at 7.0% in the first session; at 0.5 every
    # row arm is under 5%
    assert a["row_under_target_at"] == {"measured": False, "tenth": False, "half": True}


def test_the_row_is_its_two_arms_and_no_cost_below_zero_is_every_arms():
    # idle_k at 88.2 of 90 tokens/s: a 2% cost that the adjustment takes
    # below zero from a beta of log(1 / 0.98) / log(1 / 0.81) = 0.096
    runs = _two_sessions(idle_k=88.2)
    by = {s: [r for r in runs if r["session"] == s] for s in lc.GRAPHED}
    a = lc.adjusted(by, {"measured": 0.0, "half": 0.5})
    assert list(a["sessions"]["kdef"]) == ["idle_k", "mixed_k", "hotswap_k"]
    assert a["beta_no_cost_below_zero"] == pytest.approx(
        math.log(1 / 0.98) / math.log(1 / 0.81)
    )
    # idle_k is not a row arm: it does not move the beta the row needs
    assert a["beta_row_under_target"] == pytest.approx(
        math.log(0.95 / 0.92) / math.log(1 / 0.9)
    )
    # idle_k at 60 of 90: over 5% at any of these betas, and the row's two
    # arms are still under it at 0.5
    runs = _two_sessions(idle_k=60.0)
    by = {s: [r for r in runs if r["session"] == s] for s in lc.GRAPHED}
    a = lc.adjusted(by, {"measured": 0.0, "half": 0.5})
    assert a["sessions"]["kdef"]["idle_k"]["at"]["half"] > 0.05
    assert a["row_under_target_at"] == {"measured": False, "half": True}
    # and it needs a larger beta than any row arm, which the row ignores
    need = a["sessions"]["kdef"]["idle_k"]["beta_at_target"]
    assert need > 1 > a["beta_row_under_target"]
    assert a["beta_row_under_target"] == pytest.approx(
        math.log(0.95 / 0.92) / math.log(1 / 0.9)
    )


def test_the_elasticity_report_on_a_hand_made_pair_of_sessions():
    runs = _two_sessions(rounds=3)
    # give every run its own clock, tokens/s following it at 0.3 within a
    # session and condition
    for r in runs:
        f = 1.0 + 0.05 * r["run"] + 0.01 * lc.CONDITIONS.index(r["cond"]) * r["run"]
        r["mhz"] *= f * (0.9 if r["session"] == "kdef" else 1.0)
        r["tok_s"] *= f**0.3
    e = lc.elasticity(runs)
    assert set(e["within"]) == {"graphs", "kdef"}
    assert all(
        f["slope"] == pytest.approx(0.3)
        for s in e["within"].values()
        for f in s.values()
    )
    assert list(e["between"]) == ["base", "mixed", "hotswap", "mixed_k", "hotswap_k"]
    assert e["all"]["slope"] == pytest.approx(0.3) and e["all"]["n"] == 30
    assert e["all_round"]["slope"] == pytest.approx(0.3)
    assert e["all"]["loo"] == pytest.approx([0.3, 0.3])
    assert e["pooled"]["mixed_k"]["slope"] == pytest.approx(0.3)
    assert set(e["relative"]) == {"mixed_k", "hotswap_k"}
    assert set(e["relative"]["mixed_k"]) == {"base", "matmul"}
    b = e["between"]["mixed_k"]
    assert b["slope"] == pytest.approx(lc.between_slope(lc.of(runs, "mixed_k")))
    assert b["loo"][0] < b["slope"] < b["loo"][1] and b["n"] == 6
    r = e["relative"]["hotswap_k"]["base"]
    assert r["slope"] == pytest.approx(lc.relative_slope(runs, "hotswap_k", "base"))
    assert r["n"] == 12
    rng = e["ranges"]["between"]
    assert rng["min"] == min(f["slope"] for f in e["between"].values())
    assert rng["loo_max"] == max(f["loo"][1] for f in e["between"].values())


def test_the_whole_summary_on_hand_made_sessions():
    runs = _two_sessions(rounds=4)
    for r in runs:
        f = 1.0 + 0.05 * r["run"] + 0.01 * lc.CONDITIONS.index(r["cond"]) * r["run"]
        r["mhz"] *= f * (0.9 if r["session"] == "kdef" else 1.0)
        # tokens/s follows the clock at 0.3, and run 0 is 10% faster: a
        # warm-up that a fit without round intercepts reads as the clock
        r["tok_s"] *= f**0.3 * (1.1 if r["run"] == 0 else 1.0)
    by = {s: [r for r in runs if r["session"] == s] for s in lc.GRAPHED}
    by["eager"] = [{**r, "session": "eager"} for r in by["graphs"]]
    s = lc.summarize(by)
    el = s["elasticity"]
    a, late = el["all_runs"], el["no_run0"]
    # run 0 dropped is run 0 dropped: the fits of the other three rounds
    want = lc.elasticity([r for r in runs if r["run"] != 0])
    assert late == want and late["all"]["n"] == 30 and a["all"]["n"] == 40
    assert late["all"]["slope"] == pytest.approx(0.3)
    assert a["all_round"]["slope"] == pytest.approx(0.3)
    assert a["all"]["slope"] < 0.25  # the fastest run has the lowest clock
    # the betas of the adjusted table, each from its fit
    b = s["adjusted"]["betas"]
    rel = [a["relative"][x]["base"]["slope"] for x in lc.ROW_ARMS]
    slopes = [f["slope"] for f in a["between"].values()]
    assert rel[0] != pytest.approx(rel[1]) and min(slopes) < max(slopes) - 0.1
    assert b == {
        "measured": 0.0,
        "relative": max(rel),
        "within": a["all_round"]["slope"],
        "pooled": a["all"]["slope"],
        "between": max(slopes),
        "proportional": 1.0,
    }
    kd = by["kdef"]
    tps, base = (lc.mean(r["tok_s"] for r in lc.of(kd, c)) for c in ("mixed_k", "base"))
    mhz, bmhz = (lc.mean(r["mhz"] for r in lc.of(kd, c)) for c in ("mixed_k", "base"))
    got = s["adjusted"]["sessions"]["kdef"]["mixed_k"]["at"]["within"]
    assert got == pytest.approx(lc.adjusted_cost(tps, base, mhz, bmhz, b["within"]))
    sup = el["supported"]
    points = [a["all"]["slope"], a["all_round"]["slope"], *slopes]
    points += [f["slope"] for p in a["relative"].values() for f in p.values()]
    assert sup["low"] == min(points) and sup["high"] == max(points)
    assert (
        s["clock"]["eager"]["runs"] == 20 and s["clock"]["eager"]["capped_runs"] == 20
    )
    assert set(s["clock"]["sessions"]) == set(lc.GRAPHED)
    assert s["clock"]["totals"]["all"]["rounds"] == 2 * 2 * 2 * 4


# --- reading a study -------------------------------------------------------------


def _study(gates=None):
    def gd(mhz):
        return {
            "n": 9,
            "sm_mhz_min": 700.0,
            "sm_mhz_mean": mhz,
            "sm_mhz_max": 1590.0,
            "temp_c_max": 75.0,
            "power_w_mean": 64.0,
            "power_w_max": 70.0,
            "throttle_seen": ["sw_power_cap"],
            "throttle_share": 0.9,
        }

    rows = [
        {"run": 0, "cond": "base", "gpu_during": gd(1300.0)},
        {"run": 0, "cond": "mixed_k", "gpu_during": gd(1200.0)},
        {"run": 1, "cond": "mixed_k", "gpu_during": gd(1210.0)},
        {"run": 1, "cond": "base", "gpu_during": gd(1310.0)},
    ]
    return {
        "args": {"batch": 32, "max_tokens": 128},
        "conditions": {
            "base": {"tok_s": [1024.0, 2048.0]},
            "mixed_k": {"tok_s": [512.0, 4096.0]},
        },
        "env": {"row_gates": rows if gates is None else gates},
    }


def test_a_study_reads_as_its_runs():
    runs = lc.load_runs(_study(), "x")
    assert [(r["cond"], r["run"], r["pos"]) for r in runs] == [
        ("base", 0, 0),
        ("mixed_k", 0, 1),
        ("mixed_k", 1, 2),
        ("base", 1, 3),
    ]
    assert [r["tok_s"] for r in runs] == [1024.0, 512.0, 4096.0, 2048.0]
    # 32 rows of 128 tokens over tokens/s
    assert [r["timed_s"] for r in runs] == [4.0, 8.0, 1.0, 2.0]
    assert runs[1]["mhz"] == 1200.0 and runs[1]["mhz_min"] == 700.0
    assert runs[1]["session"] == "x" and runs[1]["n"] == 9
    assert [r["run"] for r in lc.of(runs, "base")] == [0, 1]


def test_a_study_with_a_run_sampled_twice_or_not_at_all_is_refused():
    g = _study()["env"]["row_gates"]
    with pytest.raises(ValueError, match="twice"):
        lc.load_runs(_study(g + [g[0]]), "x")
    with pytest.raises(ValueError, match="without a sample"):
        lc.load_runs(_study(g[:3]), "x")


# --- the committed files -----------------------------------------------------------


def _same(a, b, path="$"):
    """a and b agree: the same keys, types and values, floats to 1e-9 (a
    logarithm may differ in its last bit between two C libraries)."""
    if isinstance(a, dict):
        assert isinstance(b, dict) and list(a) == list(b), path
        for k in a:
            _same(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list):
        assert isinstance(b, list) and len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f"{path}[{i}]")
    elif isinstance(a, float):
        assert isinstance(b, float), path
        assert a == pytest.approx(b, rel=1e-9, abs=1e-12), path
    else:
        assert type(a) is type(b) and a == b, path


def _summary() -> dict:
    return json.loads(SUMMARY.read_text())


def test_the_summary_is_the_script_on_the_committed_files(tmp_path, capsys):
    out = tmp_path / "sub" / "summary.json"
    assert lc.main(["--out", str(out)]) == 0
    _same(json.loads(out.read_text()), _summary())
    _same(json.loads(json.dumps(lc.summarize(lc.read()))), _summary())
    line = json.loads(capsys.readouterr().out)
    assert line["kernel_clock_lower"]["rounds"] == 50
    # and _same itself tells two summaries apart
    other = _summary()
    other["adjusted"]["beta_row_under_target"] += 1e-6
    with pytest.raises(AssertionError):
        _same(other, _summary())


def test_the_runs_are_the_studies():
    by = lc.read()
    assert {s: len(r) for s, r in by.items()} == {"graphs": 30, "kdef": 35, "eager": 18}
    for s, rel in lc.SOURCES.items():
        study = json.loads((ROOT / rel).read_text())
        a = study["args"]
        st = lc.condition_stats(by[s])
        assert list(st) == [c for c in lc.CONDITIONS if c in study["conditions"]]
        for c, v in study["conditions"].items():
            # the timed part is batch * max_tokens tokens: one from the
            # prefill and one per decode step, for every row
            steps = v["decode_steps"]["graph"] + v["decode_steps"]["eager"]
            assert steps == a["runs"] * (a["max_tokens"] - 1)
            assert st[c]["tok_s"] == pytest.approx(v["mean"])
            assert st[c]["cost"] == pytest.approx(v["cost_vs_base"], abs=1e-12)
            assert st[c]["runs"] == a["runs"]


def test_the_clocks_and_the_proportional_cost_are_the_second_outcomes():
    """results/lora_kdef_t4/summary.json scored the same session: its clock,
    power and clock-adjusted cost per condition are this file's, at beta 1."""
    old = json.loads((ROOT / "results/lora_kdef_t4/summary.json").read_text())
    old = old["clock"]["conditions"]
    s = _summary()
    new = s["clock"]["sessions"]["kdef"]["conditions"]
    assert set(old) == set(new)
    for c, v in old.items():
        assert new[c]["mhz"] == pytest.approx(v["mhz"])
        assert new[c]["power_w"] == pytest.approx(v["power_w"])
        assert new[c]["cost"] == pytest.approx(v["cost"], abs=1e-12)
    adj = s["adjusted"]["sessions"]["kdef"]
    assert set(adj) == set(lc.MATMUL_OF)
    for arm, v in adj.items():
        assert v["at"]["proportional"] == pytest.approx(old[arm]["adjusted_cost"])
        assert v["at"]["measured"] == pytest.approx(v["cost"])


def test_the_betas_are_the_fits():
    s = _summary()
    e, b = s["elasticity"]["all_runs"], s["adjusted"]["betas"]
    assert list(b) == [
        "measured",
        "relative",
        "within",
        "pooled",
        "between",
        "proportional",
    ]
    assert b["measured"] == 0.0 and b["proportional"] == 1.0
    assert b["relative"] == max(e["relative"][a]["base"]["slope"] for a in lc.ROW_ARMS)
    assert b["within"] == e["all_round"]["slope"]
    assert b["pooled"] == e["all"]["slope"]
    assert b["between"] == max(f["slope"] for f in e["between"].values())
    sup = s["elasticity"]["supported"]
    points = [e["all"]["slope"], e["all_round"]["slope"]]
    points += [f["slope"] for f in e["between"].values()]
    points += [f["slope"] for p in e["relative"].values() for f in p.values()]
    assert sup["low"] == min(points) and sup["high"] == max(points)
    # every fit's slope lies inside its own leave-one-out range or beside it,
    # and the fits count the runs they used
    assert e["all"]["n"] == e["all_round"]["n"] == 65
    assert s["elasticity"]["no_run0"]["all"]["n"] == 52
    assert {f["n"] for f in e["between"].values()} == {10}
    assert {c: f["n"] for c, f in e["pooled"].items()}["idle_k"] == 5


# --- the doc ---------------------------------------------------------------------


def _doc() -> str:
    return " ".join(DOC.read_text().split())


def f2(x) -> str:
    return f"{x:.2f}"


def pct(x) -> str:
    return f"{100 * x:.1f}%"


def _to(a, b, f=f2) -> str:
    return f"{f(a)} to {f(b)}"


def test_the_doc_states_the_question_as_the_sessions_scored_it():
    d = _doc()
    a = _summary()["adjusted"]["sessions"]
    g, k = a["graphs"], a["kdef"]
    assert (
        f"{pct(g['mixed_k']['cost'])} with every row on a different adapter (mixed_k) "
        f"and {pct(g['hotswap_k']['cost'])} while hot-swapping (hotswap_k)"
    ) in d
    assert f"then {pct(k['mixed_k']['cost'])} and {pct(k['hotswap_k']['cost'])} in" in d
    assert "the roadmap row stays missed" in d
    by = lc.read()
    assert (
        f"the two graphed studies, {len(by['graphs'])} and {len(by['kdef'])} timed "
        f"runs, and the first session's eager study, {len(by['eager'])})"
    ) in d
    for name in ("lora_graphs_t4.md", "lora_kdef_t4.md"):
        assert f"]({name})" in DOC.read_text() and (ROOT / "docs" / name).exists()
    assert "](../results/lora_clock/summary.json)" in DOC.read_text()
    assert re.search(r"\bmet\b", d) is None


def test_the_doc_states_what_the_samples_cover():
    d = _doc()
    s = _summary()
    ses = s["clock"]["sessions"]
    assert f"at least {s['interval_s']} s apart" in d

    def over(conds, key):
        vals = [
            v
            for x in ses.values()
            for c in conds
            if c in x["conditions"]
            for v in x["conditions"][c][key]
        ]
        return min(vals), max(vals)

    def i(x):
        return f"{x:.0f}"

    def sec(x):
        return f"{x:.1f}"

    for name, conds in (
        ("plain model", ("base",)),
        ("two-matmul arms", tuple(lc.MATMUL_OF.values())),
        ("kernel arms", tuple(lc.MATMUL_OF)),
    ):
        row = (
            f"| {name} | {_to(*over(conds, 'n_runs'), i)} | "
            f"{_to(*over(conds, 'timed_s_runs'), sec)} s | "
            f"{_to(*over(conds, 'untimed_min_runs'), i)} |"
        )
        assert row in d, row
    for x in ses.values():
        assert x["conditions"]["base"]["untimed_share_min"] >= 1 / 3
        others = [
            v["untimed_share_min"] for c, v in x["conditions"].items() if c != "base"
        ]
        assert max(others) < 1 / 3
    assert "a third or more of each of its runs' samples fall outside it" in d
    t = s["clock"]["totals"]
    assert t["base"]["loop_lower"] == 0
    assert (
        f"in any of the {t['base']['rounds']} paired rounds "
        f"({t['base']['loop_lower']} of {t['base']['rounds']})"
    ) in d
    assert f"they do in {t['matmul']['loop_lower']} of {t['matmul']['rounds']}" in d
    assert (
        f"the gap survives the bounds above in {t['matmul']['loop_lower']} of "
        f"{t['matmul']['rounds']} rounds"
    ) in d
    assert "it survives in none" in d
    m = t["matmul"]
    assert (m["loop_lower_arm1"], m["loop_lower_both1"], m["loop_lower_both2"]) == (
        7,
        2,
        0,
    )
    assert (
        f"with one more outside sample in each kernel run it is "
        f"{m['loop_lower_arm1']} of {m['rounds']}, with one more in both runs "
        f"{m['loop_lower_both1']} of {m['rounds']}, and with two more in both "
        f"{m['loop_lower_both2']} of {m['rounds']}"
    ) in d
    assert (
        f"in 18 of 25 rounds at best, and in {m['loop_lower_arm1']}, "
        f"{m['loop_lower_both1']} or {m['loop_lower_both2']} of 25"
    ) in d
    assert "the weakest stand-in for its timed part's clock" in d
    assert "least a clock" not in d and "clock is real" not in d
    assert "most likely raised the kernel arms' costs" in d
    # quoted as the first outcome writes it
    first = " ".join((ROOT / "docs" / "lora_graphs_t4.md").read_text().split())
    assert "the gap most likely raised the kernel arms' costs" in first
    lo, hi = over(lc.CONDITIONS, "n_runs")
    assert f"a mean of {lo} to {hi} samples" in d


def test_the_docs_elasticity_table_is_the_fits():
    d = _doc()
    el = _summary()["elasticity"]
    a, b = el["all_runs"], el["no_run0"]

    def rng(e, k):
        r = e["ranges"][k]
        return f"{_to(r['min'], r['max'])} ({_to(r['loo_min'], r['loo_max'])})"

    def one(e, k):
        return f"{f2(e[k]['slope'])} ({_to(*e[k]['loo'])})"

    n_within = sum(len(v) for v in a["within"].values())
    assert n_within == sum(len(v) for v in b["within"].values())
    n_rel = sum(len(v) for v in a["relative"].values())
    rows = [
        f"| one condition in one session | {n_within} | {rng(a, 'within')} | {rng(b, 'within')} |",
        f"| one condition, both sessions, an intercept per session | {len(a['pooled'])} | {rng(a, 'pooled')} | {rng(b, 'pooled')} |",
        f"| every condition, an intercept per session and condition | 1 | {one(a, 'all')} | {one(b, 'all')} |",
        f"| the same, and an intercept per round | 1 | {one(a, 'all_round')} | {one(b, 'all_round')} |",
        f"| between the sessions, one condition | {len(a['between'])} | {rng(a, 'between')} | {rng(b, 'between')} |",
        f"| an arm against a reference arm, between the sessions | {n_rel} | {rng(a, 'relative')} | {rng(b, 'relative')} |",
    ]
    for row in rows:
        assert row in d, row
    assert "six ways" in d and len(rows) == 6
    # the second outcome's own range, for its session
    k = [f["slope"] for f in a["within"]["kdef"].values()]
    assert f"reproduces the second outcome's {_to(min(k), max(k))} for its session" in d
    old = " ".join((ROOT / "docs" / "lora_kdef_t4.md").read_text().split())
    assert (
        f"is {_to(min(k), max(k))} ({f2(a['within']['kdef']['base']['slope'])} for the plain model"
        in old
    )
    sup = el["supported"]
    assert not sup["within_meets_between"] and not sup["relative_meets_between"]
    assert "No single elasticity is supported." in d
    assert f"The estimates run from {_to(sup['low'], sup['high'])}" in d
    assert "of the within-round fit and of the between-session fits do not meet" in d
    assert f"an intercept per round, the slope is {f2(a['all_round']['slope'])}." in d
    assert f"Dropping run 0 instead gives {f2(b['all']['slope'])}." in d
    w = b["ranges"]["within"]
    assert f"their leave-one-out range is {_to(w['loo_min'], w['loo_max'])}" in d
    r = a["ranges"]["between"]
    assert f"fell with a slope of {_to(r['min'], r['max'])}" in d
    ses = _summary()["clock"]["sessions"]
    for c, v in ses["graphs"]["conditions"].items():
        later = ses["kdef"]["conditions"][c]
        assert later["mhz"] < v["mhz"] and later["tok_s"] < v["tok_s"]
    assert "the card ran slower in every arm" in d
    rel = a["ranges"]["relative"]
    assert f"range, {_to(rel['loo_min'], rel['loo_max'])}, includes zero" in d
    assert rel["loo_min"] < 0 < rel["loo_max"]
    # every estimate but one is below 1
    every = []
    for e in (a, b):
        every += [f["slope"] for s in e["within"].values() for f in s.values()]
        every += [f["slope"] for f in e["pooled"].values()]
        every += [f["slope"] for f in e["between"].values()]
        every += [f["slope"] for p in e["relative"].values() for f in p.values()]
        every += [e["all"]["slope"], e["all_round"]["slope"]]
    high = [x for x in every if x >= 1]
    assert len(high) == 1 and high[0] == a["within"]["kdef"]["hotswap"]["slope"]
    assert (
        f"The exception, {f2(high[0])}, is one condition in one session, and falls "
        f"to {f2(b['within']['kdef']['hotswap']['slope'])} without run 0."
    ) in d
    # nothing fitted without run 0, and nothing fitted across conditions,
    # reaches 1
    late = [f["slope"] for s in b["within"].values() for f in s.values()]
    assert max(late + [a["all"]["slope"], a["all_round"]["slope"]]) < 1
    assert "in every fit that is not confounded with the warm-up" in d


def test_the_docs_relative_slopes_are_the_sessions_gaps():
    d = _doc()
    s = _summary()
    ses = s["clock"]["sessions"]
    rel = s["elasticity"]["all_runs"]["relative"]
    adj = s["adjusted"]["sessions"]

    def gap(sn, arm, ref):
        return pct(ses[sn]["pairs"][arm][ref]["clock_gap"])

    def cost(sn, arm):
        return pct(adj[sn][arm]["cost"])

    assert (
        f"mixed_k's gap to the plain model grew from {gap('graphs', 'mixed_k', 'base')} "
        f"to {gap('kdef', 'mixed_k', 'base')} and hotswap_k's from "
        f"{gap('graphs', 'hotswap_k', 'base')} to {gap('kdef', 'hotswap_k', 'base')}, "
        f"while their costs moved from {cost('graphs', 'mixed_k')} to "
        f"{cost('kdef', 'mixed_k')} and from {cost('graphs', 'hotswap_k')} to "
        f"{cost('kdef', 'hotswap_k')}: slopes of {f2(rel['mixed_k']['base']['slope'])} "
        f"and {f2(rel['hotswap_k']['base']['slope'])}."
    ) in d

    def times(sn, arm):
        c = ses[sn]["conditions"]
        return f"{c[arm]['tok_s'] / c[lc.MATMUL_OF[arm]]['tok_s']:.3f}"

    assert (
        f"the gaps grew from {gap('graphs', 'mixed_k', 'matmul')} to "
        f"{gap('kdef', 'mixed_k', 'matmul')} and from "
        f"{gap('graphs', 'hotswap_k', 'matmul')} to {gap('kdef', 'hotswap_k', 'matmul')} "
        f"while the kernel stayed {times('graphs', 'mixed_k')} then "
        f"{times('kdef', 'mixed_k')} times as fast, and {times('graphs', 'hotswap_k')} "
        f"then {times('kdef', 'hotswap_k')}: slopes of "
        f"{f2(rel['mixed_k']['matmul']['slope'])} and "
        f"{f2(rel['hotswap_k']['matmul']['slope'])}."
    ) in d


def test_the_docs_clock_table_and_counts_are_the_runs():
    d = _doc()
    c = _summary()["clock"]
    for name, sn in (("first", "graphs"), ("second", "kdef")):
        for cond, v in c["sessions"][sn]["conditions"].items():
            row = (
                f"| {name} | {cond} | {v['tok_s']:,.1f} | {v['mhz']:,.0f} | "
                f"{v['power_w']:.1f} | {v['mw_per_mhz']:.1f} |"
            )
            assert row in d, row
    t = c["totals"]
    assert t["base"]["lower"] == t["base"]["rounds"]
    assert t["matmul"]["lower"] == t["matmul"]["rounds"]
    assert (
        f"below the plain model's in {t['base']['lower']} of {t['base']['rounds']} "
        f"paired rounds and below its two-matmul arm's in {t['matmul']['lower']} of "
        f"{t['matmul']['rounds']}"
    ) in d
    r = c["rounds"]
    assert f"in {r['all_kernel_lowest']} of {r['rounds']} rounds every kernel arm" in d
    ch = [1 / c["sessions"][sn]["rounds"]["chance"] for sn in lc.GRAPHED]
    assert (
        f"a chance of 1 in {ch[0]:,.0f} in the first session and 1 in {ch[1]:,.0f} "
        "in the second"
    ) in d
    m = t["all"]["temp_matched"]
    assert (
        f"in the {m['rounds']} pairs whose temperatures are within "
        f"{lc.TEMP_MATCH_C:.0f} C the kernel arm is lower in {m['lower']}"
    ) in d
    assert f"it is lower in {t['all']['interior_lower']} of {t['all']['rounds']}" in d
    w = [c["sessions"][sn]["power_w_runs"] for sn in lc.GRAPHED]
    assert (
        f"({w[0][0]:.0f} to {w[0][1]:.0f} W per run in the first session, "
        f"{w[1][0]:.0f} to {w[1][1]:.0f} W in the second; the kernel arm drew more "
        f"in {t['all']['power_higher']} of {t['all']['rounds']} pairs), so its mW per "
        f"MHz is higher in {t['all']['mw_per_mhz_higher']} of {t['all']['rounds']}"
    ) in d
    for sn in lc.GRAPHED:
        assert c["sessions"][sn]["throttle_seen"] == ["sw_power_cap"]
    assert "evidence for reading (b), not proof" in d
    # the rotation keeps the order: what ran before each run
    by = lc.read()
    for sn in lc.GRAPHED:
        runs = by[sn]
        before = {}
        for prev, r in zip(runs, runs[1:]):
            before.setdefault(r["cond"], []).append(prev["cond"])
        first = next(a for a in lc.MATMUL_OF if lc.of(runs, a))
        rounds = len(lc.of(runs, "base"))
        assert len(before["base"]) == rounds - 1  # it opens the session
        assert set(before["base"]) <= set(lc.MATMUL_OF)
        assert len(before[first]) == rounds
        assert set(before[first]) <= set(lc.MATMUL_OF.values())
    assert (
        "the plain model follows a kernel arm in every round but the first and "
        "still reads high, and the first kernel arm follows a two-matmul arm in "
        "every round and still reads low"
    ) in d


def test_the_docs_eager_paragraph_is_the_eager_study():
    d = _doc()
    e = _summary()["clock"]["eager"]
    assert e["throttle_seen"] == ["sw_power_cap"]
    sh, mhz = e["throttle_share_runs"], e["mhz_runs"]
    assert (
        f"(`sw_power_cap` in {e['capped_runs']} of {e['runs']}, in {100 * sh[0]:.0f}% "
        f"to {100 * sh[1]:.0f}% of a run's samples), though all ran near the top "
        f"clock, {mhz[0]:,.0f} to {mhz[1]:,.0f} MHz"
    ) in d
    assert e["capped_runs"] == e["runs"] and "No eager run was below the cap" in d
    pairs = [p for a in e["pairs"].values() for p in a.values()]
    n = sum(p["rounds"] for p in pairs)
    assert sum(p["mw_per_mhz_higher"] for p in pairs) == 0
    assert f"in {n} of {n} pairs" in d
    k = [e["conditions"][a]["mw_per_mhz"] for a in e["pairs"]]
    refs = {"base"} | {lc.MATMUL_OF[a] for a in e["pairs"]}
    o = [e["conditions"][c]["mw_per_mhz"] for c in refs]
    assert (
        f"(condition means: {min(k):.1f} to {max(k):.1f} mW per MHz against "
        f"{min(o):.1f} to "
        f"{max(o):.1f})"
    ) in d
    # the graphs outcome's own range for the eager clocks
    old = " ".join((ROOT / "docs" / "lora_graphs_t4.md").read_text().split())
    assert f"The eager study ran at {mhz[0]:,.0f} to {mhz[1]:,.0f} MHz." in old


def test_the_docs_adjusted_table_is_the_summarys():
    d = _doc()
    a = _summary()["adjusted"]
    b = a["betas"]
    head = (
        f"| session | arm | measured | {f2(b['relative'])} | {f2(b['within'])} | "
        f"{f2(b['pooled'])} | {f2(b['between'])} | 1 | beta for 5% | beta for 0% |"
    )
    assert head in d, head
    keys = ("measured", "relative", "within", "pooled", "between", "proportional")
    rows = 0
    for name, sn in (("first", "graphs"), ("second", "kdef")):
        for arm, v in a["sessions"][sn].items():
            row = f"| {name} | {arm} | " + " | ".join(pct(v["at"][k]) for k in keys)
            row += f" | {f2(v['beta_at_target'])} | {f2(v['beta_at_zero'])} |"
            assert row in d, row
            rows += 1
    assert rows == 5
    assert (
        f"{f2(b['relative'])} the larger slope of an arm's own gap against the plain "
        f"model, {f2(b['within'])} the within-round fit, {f2(b['pooled'])} the fit "
        f"without round intercepts, {f2(b['between'])} the largest between-session "
        "slope, 1 the proportional adjustment"
    ) in d
    g = a["sessions"]["graphs"]
    need, most = a["beta_row_under_target"], a["beta_no_cost_below_zero"]
    assert need == g["hotswap_k"]["beta_at_target"]
    assert most == a["sessions"]["kdef"]["idle_k"]["beta_at_zero"]
    assert need > most  # no beta does both
    both = _summary()["elasticity"]
    el, late = both["all_runs"], both["no_run0"]
    r, r0 = el["ranges"]["between"], late["ranges"]["between"]
    # above the between-session slopes and their leave-one-out range with
    # all runs; with run 0 dropped that range reaches just past it
    assert need > r["loo_max"] and need > max(r["max"], r0["max"])
    assert r0["loo_max"] > need
    for e in (el, late):
        assert need > max(e["all"]["loo"][1], e["all_round"]["loo"][1])
    assert (
        f"only from a beta of {f2(need)}. That is above every fit across conditions "
        f"and above the largest between-session slope ({f2(r['max'])}, whose "
        f"leave-one-out range reaches {f2(r['loo_max'])}, or {f2(r0['loo_max'])} "
        f"with run 0 dropped): at {f2(b['between'])} hotswap_k is still at "
        f"{pct(g['hotswap_k']['at']['between'])} in the first session."
    ) in d
    assert f"any beta above {f2(most)} gives an arm of the second session" in d
    assert "No beta does both." in d
    assert a["row_under_target_at"] == {
        "measured": False,
        "relative": False,
        "within": False,
        "pooled": False,
        "between": False,
        "proportional": True,
    }
    assert "Adjusted at any fitted elasticity, hotswap_k stays over 5%" in d
    mk = [a["sessions"][sn]["mixed_k"]["beta_at_target"] for sn in lc.GRAPHED]
    assert f"mixed_k is under 5% from a beta of {f2(mk[0])} and {f2(mk[1])}." in d


def test_the_docs_costs_by_round_are_the_runs():
    d = _doc()
    a = _summary()["adjusted"]["sessions"]

    def rng(sn, arm):
        v = a[sn][arm]["cost_by_round"]
        return _to(min(v), max(v), pct)

    assert (
        f"hotswap_k costs {rng('graphs', 'hotswap_k')} in the first session and "
        f"{rng('kdef', 'hotswap_k')} in the second, and mixed_k "
        f"{rng('graphs', 'mixed_k')} and {rng('kdef', 'mixed_k')}."
    ) in d
    for sn in lc.GRAPHED:
        for v in a[sn].values():
            assert v["cost_by_round"][0] == max(v["cost_by_round"])
        assert min(a[sn]["hotswap_k"]["cost_by_round"]) > lc.TARGET
        # the plain model opens the first round, at the session's lowest
        # temperature
        runs = lc.read()[sn]
        assert (runs[0]["cond"], runs[0]["run"]) == ("base", 0)
        assert runs[0]["temp_c"] == min(r["temp_c"] for r in runs)
    assert "The first round is the highest for every kernel arm in both sessions" in d
    assert "hotswap_k is over 5% in every round of both sessions" in d


def test_the_doc_marks_its_inferences_and_does_not_call_the_row_met():
    raw = DOC.read_text()
    d = _doc()
    assert d.count("(inference") >= 4
    assert "The measured costs stand." in d
    assert "## What would settle it" in raw
    tail = raw[raw.index("## What would settle it") :].split("\n\n", 1)[1]
    # one sentence
    assert tail.strip().count(". ") == 0 and tail.strip().endswith(".")
    assert "—" not in raw
