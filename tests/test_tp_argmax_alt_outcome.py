"""The second local-argmax session's outcome (Kaggle 2xT4, 2026-12-24): the
data and scorer it was scored with, and every figure the doc's outcome
section and the README state, recomputed from the committed files."""

from __future__ import annotations

import hashlib
import json
import pathlib
import statistics

from bench import tp_argmax_alt_summary as s
from server.tp_argmax import local_argmax_on
from tests.test_readme_numbers import directed

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "results/tp_argmax_alt_t4"
SESSION = OUT / "session"
DOC = ROOT / "docs/tp_argmax_alt_t4.md"
CLEARED = "11e4d3b38bd41afb59b580beb3379aff2b3dca16"
FIRST = ROOT / "results/tp_local_argmax_t4/summary.json"


def _summary() -> dict:
    return json.loads((OUT / "summary.json").read_text())


def _alt() -> dict:
    return json.loads((SESSION / "alt.json").read_text())


def _outcome() -> str:
    raw = DOC.read_text()
    return " ".join(raw[raw.index("## The outcome (2026-12-24)") :].split())


def _readme() -> str:
    full = " ".join((ROOT / "README.md").read_text().split())
    i = full.index("- **Per step, second session, both arms in one process**")
    return full[i : full.index("- **On a 7B model on one L4", i)]


def _sha(p: pathlib.Path, n: int | None = None) -> str:
    b = p.read_bytes()
    return hashlib.sha256(b if n is None else b[:n]).hexdigest()


def test_the_cleared_code_and_doc():
    """The module, scorer and script are the bytes Verifier 2 cleared at
    11e4d3b; the doc as cleared stays a byte prefix."""
    assert _sha(ROOT / "bench/tp_argmax_alt.py") == (
        "8b98d335addcfb2900b6d4ef9f70a9000264591a1d0134815957f3d48ea4bd42"
    )
    assert _sha(ROOT / "bench/tp_argmax_alt_summary.py") == (
        "f281cc285c54aaec27a7c0a7ea1eb07b0b63a9787a34fc0c876f1fe8089d5a87"
    )
    assert _sha(ROOT / "scripts/kaggle_tp_argmax_alt.py") == (
        "09ac77ccf59118232e153aa573531387b7418b56b057b7cd3999be550535e9ca"
    )
    assert _sha(DOC, 14707) == (
        "aba8ccef04b7b7e32cdc479ca8fa22d6eba456716bdc02060a2e3e23234c90b0"
    )


def test_the_session_ran_the_cleared_head_to_the_end():
    setup = json.loads((SESSION / "setup.result.json").read_text())
    assert setup["sha"] == setup["sha_pinned"] == CLEARED and setup["dirty"] == ""
    assert setup["local_argmax_on"] == "False"  # the session's default
    tests = json.loads((SESSION / "tests.result.json").read_text())
    assert tests["ok"] and tests["rc"] == 0 and tests["failed"] == []
    res = json.loads((SESSION / "alt.result.json").read_text())
    assert res["rc"] == 0 and res["mismatches"] == 0 and res["tokens_equal"]
    assert res["measured_arms"] == "".join(s.ORDER)
    ev = json.loads((SESSION / "kernel.log").read_text())
    text = "".join(e["data"] for e in ev)
    assert "ALL DONE in" in text and "HARD STOP" not in text.upper().replace("_", " ")
    out = _outcome()
    assert f"pinned to {CLEARED}" in out
    assert (
        f"ran {ev[-1]['time']:,.1f} s, or {ev[-1]['time'] / 3600:.2f} session hours"
        in out
    )


def test_the_summary_reproduces():
    assert s.score(*s.load_dir(str(SESSION))) == _summary()


def test_the_partial_files_rebuild_the_result():
    from bench.tp_argmax_alt import read_partial

    a, part = _alt(), read_partial(str(SESSION))
    for rk in ("0", "1"):
        assert part[rk]["passes"] == a["ranks"][rk]["passes"]
    assert part["0"]["plan"] == a["ranks"]["0"]["plan"]
    assert part["0"]["checks"] == a["ranks"]["0"]["warm"]["checks"]
    n = [
        len((SESSION / f"alt.rank{k}.partial.jsonl").read_text().splitlines())
        for k in (0, 1)
    ]
    plan = a["ranks"]["0"]["plan"]
    assert n == [len(plan) + len(a["ranks"]["0"]["warm"]["checks"]), len(plan)]
    out = _outcome()
    assert (
        f"rank 0's partial file has {n[0]} lines ({len(plan)} passes and the one" in out
    )
    assert f"and rank 1's {n[1]}." in out


def test_the_outcome_table():
    sm, out = _summary(), _outcome()
    assert (
        sm["verdict"] == "saves GPU time" and sm["items_hit"] == len(sm["items"]) == 7
    )
    assert all(sm["items"].values())
    assert (
        f'**The verdict is "{sm["verdict"]}". The prediction held 7 of 7 items.**'
        in out
    )
    g = sm["gather_ms"]
    assert f"| A {g['A']:.2f} ms; B {g['B']:.3f} ms |" in out
    assert f"| {sm['busy_saved_ms']:.2f} ms |" in out
    pos = sm["pairs_positive"]
    assert pos == {"0": 12, "1": 12} and "| 12 of 12 on each rank |" in out
    assert f"| {sm['untouched_drift_ms']:.2f} ms |" in out
    assert f"| {sm['wall_saved_ms']:.2f} ms |" in out
    c0, c1 = (sm["clocks"][k]["b_over_a_minus_1"] for k in ("0", "1"))
    assert f"| GPU 0 {100 * c0:+.1f}%; GPU 1 {100 * c1:+.1f}% |" in out
    # every row says it held
    rows = [ln for ln in DOC.read_text().split("## The outcome (2026-12-24)")[1].splitlines()
            if ln.startswith("| ") and ln[2].isdigit()]  # fmt: skip
    assert len(rows) == 7 and all(r.rstrip().endswith("| yes  |") for r in rows)


def test_how_the_session_ran():
    a, out = _alt(), _outcome()
    setup = json.loads((SESSION / "setup.result.json").read_text())
    tests = json.loads((SESSION / "tests.result.json").read_text())
    assert (
        f"setup took {setup['minutes']:.1f} min (the model download {setup['model_dl_s']} s)"
        in out
    )
    n = tests["last"].split()[0]
    assert f"and the tests {tests['part_minutes']:.1f} min ({n} passed)" in out
    w = a["ranks"]["0"]["warm"]
    (chk,) = w["checks"]
    assert w["steady"] and chk["ok"]
    assert f"{w['passes']} passes over {w['seconds']} s" in out
    assert f"The first steadiness check, at {chk['elapsed_s']} s, read steady" in out
    for g in ("0", "1"):
        v = chk["gpus"][g]
        assert (
            f"GPU {g} ran {v['min']:.0f} to {v['max']:.0f} °C at {'a mean of ' if g == '0' else ''}{v['power_mean']:.1f} W"
            in out
        )  # noqa: E501
    plan = a["ranks"]["0"]["plan"]
    m = [p for p in plan if p["phase"] == "measure"]
    assert [p["arm"] for p in m] == s.ORDER and len(m) == 25
    t0, t1 = m[0]["smi_start"][11:19], m[-1]["smi_end"][11:19]
    secs = [p["t1"] - p["t0"] for p in m]
    assert (
        f"from {t0} to {t1} (sampler time), at {min(secs):.1f} to {max(secs):.1f} s a pass"
        in out
    )
    for p in plan:
        ids = p["arm"] == "B"
        assert p["graph_steps"] == s.DECODE_STEPS
        assert p["ids_steps"] == p["alt_steps"] == (s.DECODE_STEPS if ids else 0)
    assert f"every A pass replayed {s.DECODE_STEPS} graphed steps" in out
    assert len({p["tokens_sha"] for p in plan}) == 1
    assert f"all {len(plan)} passes, warm-up included, produced one token hash" in out
    rss = [q["rss_mb"] for rk in ("0", "1") for q in a["ranks"][rk]["passes"]]
    assert f"between {min(rss) / 1e3:.2f} and {max(rss) / 1e3:.2f} GB" in out


def _arm_range(sm, arm, f):
    v = [x[f] for x in sm["series"] if x["arm"] == arm]
    return min(v), max(v)


def test_the_per_pass_ranges_and_pairs():
    sm, out = _summary(), _outcome()
    ab, bb = _arm_range(sm, "A", "busy"), _arm_range(sm, "B", "busy")
    aw, bw = _arm_range(sm, "A", "wall"), _arm_range(sm, "B", "wall")
    assert bb[1] < ab[0] and bw[1] < aw[0]  # neither pair overlaps
    assert (
        f"the on passes ranged {bb[0]:.2f} to {bb[1]:.2f} ms and the off passes {ab[0]:.2f} to {ab[1]:.2f}"
        in out
    )  # noqa: E501
    assert f"{bw[0]:.2f} to {bw[1]:.2f} ms on, {aw[0]:.2f} to {aw[1]:.2f} off" in out
    p = sm["pairs_ms"]
    b, w = p["busy"], p["wall"]
    assert (
        f"**Busy time saved:** {min(b['mean']):.2f} to {max(b['mean']):.2f} ms" in out
    )
    assert (
        f"By rank, {min(b['0']):.2f} to {max(b['0']):.2f} and {min(b['1']):.2f} to {max(b['1']):.2f}"
        in out
    )  # noqa: E501
    assert (
        f"**Wall time saved:** {min(w['mean']):.2f} to {max(w['mean']):.2f} ms" in out
    )
    t, u = p["touched"]["mean"], p["untouched"]["mean"]
    assert f"cost {min(t):.2f} to {max(t):.2f} ms less in every pair" in out
    assert min(t) > 0
    assert (
        f"scattered {min(u):.2f} to {max(u):.2f} ms around a mean of {statistics.fmean(u):.2f} ms"
        in out
    )  # noqa: E501


def test_the_clock_reading():
    sm, out = _summary(), _outcome()
    ck = sm["clocks"]
    for g, pct in (("0", "0.9"), ("1", "1.5")):
        a, b = ck[g]["A"]["sm_mhz_mean"], ck[g]["B"]["sm_mhz_mean"]
        assert b > a and f"{100 * (b / a - 1):.1f}" == pct
    a0, b0 = ck["0"]["A"]["sm_mhz_mean"], ck["0"]["B"]["sm_mhz_mean"]
    a1, b1 = ck["1"]["A"]["sm_mhz_mean"], ck["1"]["B"]["sm_mhz_mean"]
    assert (
        f"B's mean SM clock was {100 * (b0 / a0 - 1):.1f}% higher than A's on GPU 0 "
        f"({b0:,.0f} MHz against {a0:,.0f}) and {100 * (b1 / a1 - 1):.1f}% higher on "
        f"GPU 1 ({b1:,.0f} against {a1:,.0f})"
    ) in out
    for g in ("0", "1"):
        for arm in ("A", "B"):
            assert ck[g][arm]["temp_c_max"] == 78.0
            assert "sw_power_cap" in ck[g][arm]["throttle_seen"]
    # the untouched kernels did not move with B's higher clock
    assert abs(sm["untouched_drift_ms"]) < 0.05
    assert "**The clocks do not explain the saving:**" in out
    assert "The GEMMs, the largest part of the untouched time, took longer in B" in out


def test_against_the_first_session():
    first, out = json.loads(FIRST.read_text()), _outcome()
    assert first["verdict"] == "no measurable saving"
    assert (
        f'"{first["verdict"]}" ({first["busy_saved_ms"]:.2f} ms), stays the result for its own claims'
        in out
    )  # noqa: E501
    # the first session's drift, as its own doc states it (pinned there by
    # tests/test_tp_local_argmax_t4.py against its session files)
    import re

    fdoc = " ".join((ROOT / "docs/tp_local_argmax_t4.md").read_text().split())
    d = re.search(
        r"left B's untouched kernels ([\d.]+) ms a step slower than A's", fdoc
    )
    assert d
    assert f"left B's untouched kernels {d.group(1)} ms a step slower than A's" in out


def test_the_switch_and_the_default_that_followed(monkeypatch):
    """The outcome allowed a default-on proposal and changed nothing itself;
    the change that followed turned it on at two ranks, with 0 to turn it
    off (tests/test_tp_argmax.py pins the switch)."""
    sm, out = _summary(), _outcome()
    assert sm["switch"] == "a default-on change may be proposed"
    assert sm["items"]["3_busy_saved_in_band"]
    assert "**That proposal goes to Control** as its own change." in out
    raw = DOC.read_text()
    after = " ".join(
        raw[raw.index("## The default (2026-12-24, after the outcome)") :].split()
    )
    assert "`NANOSERVE_TP_LOCAL_ARGMAX=0` turns it off." in after
    assert "and off at any other size" in after
    monkeypatch.delenv("NANOSERVE_TP_LOCAL_ARGMAX", raising=False)
    assert local_argmax_on(2) is True and local_argmax_on(4) is False
    monkeypatch.setenv("NANOSERVE_TP_LOCAL_ARGMAX", "0")
    assert local_argmax_on(2) is False
    readme = " ".join((ROOT / "README.md").read_text().split())
    for t in (
        "The local argmax for greedy steps under tensor parallel is on by default at two ranks",
        "`NANOSERVE_TP_LOCAL_ARGMAX=0` turns it off",
        "A step with a sampled or constrained row, and every prefill, gathers the full logits as before.",
        "With one GPU there is no split head, so nothing changes.",
        "`=1` turns it on at other sizes, which stay off by default because none was measured.",
        "It applies only when every row in the step is greedy and unconstrained.",
        "With CUDA graphs, each batch bucket also records a second graph for the local argmax,"
        " which costs graph memory and startup time.",
        "The default also covers GPUs and models at two ranks that were not measured;"
        " only Kaggle's two T4s on Qwen2.5-7B were.",
    ):
        assert t in readme, t


def test_the_readme_bullet():
    sm, r = _summary(), _readme()
    a = _alt()
    m = [p for p in a["ranks"]["0"]["plan"] if p["phase"] == "measure"]
    assert f"{len(m)} passes alternated off and on, A B A B ... A" in r
    n = len(sm["pairs_ms"]["busy"]["mean"])
    assert sm["pairs_positive"] == {"0": n, "1": n}

    # against nanoserve (tests/readme_numbers.json): the savings round down,
    # the on arm's (B) step times up and the off arm's (A) down
    def down(v):
        return directed(v, "{:.2f}", "down")

    def up(v):
        return directed(v, "{:.2f}", "up")

    assert (
        f"GPU busy time per step fell {down(sm['busy_saved_ms'])} ms (every one of the {n} pairs positive on both ranks)"
        in r
    )  # noqa: E501
    ab, bb = _arm_range(sm, "A", "busy"), _arm_range(sm, "B", "busy")
    aw, bw = _arm_range(sm, "A", "wall"), _arm_range(sm, "B", "wall")
    assert (
        f"the on passes ranged {up(bb[0])} to {up(bb[1])} ms a step and the off passes {down(ab[0])} to {down(ab[1])}"
        in r
    )  # noqa: E501
    assert (
        f"Wall time per clean step fell {down(sm['wall_saved_ms'])} ms: {up(bw[0])} to {up(bw[1])} ms on, {down(aw[0])} to {down(aw[1])} off"
        in r
    )  # noqa: E501
    assert "Neither pair of ranges overlaps." in r
    assert (
        f'The frozen verdict is "{sm["verdict"]}", and the prediction held {sm["items_hit"]} of {len(sm["items"])} items'
        in r
    )  # noqa: E501
    assert "(docs/tp_argmax_alt_t4.md#the-outcome-2026-12-24)" in r
    # the first session's sub-bullet keeps its verdict standing
    full = " ".join((ROOT / "README.md").read_text().split())
    i = full.index("- **Per step, first session:**")
    first = full[i : full.index("- **Per step, second session", i)]
    assert '"no measurable saving"' in first
    assert "That verdict stays the result for its own claims." in first


def _kind_pairs(k: str) -> list[float]:
    """The paired difference (A neighbours minus B, the ranks' mean) of one
    kernel kind, as the scorer pairs busy time."""
    _, _, alt, res, _ = s.load_dir(str(SESSION))
    ms = s.check(alt, res)["measured"]
    for m in ms:
        for rk in ("0", "1"):
            m["ranks"][rk]["k"] = m["ranks"][rk]["kinds"].get(k, 0.0)
    return s.pairs(ms, "k")["mean"]


def _se(v: list[float]) -> float:
    return statistics.stdev(v) / len(v) ** 0.5


def test_the_run_facts_the_doc_states():
    """The no-overlap sentences, the hard stop, every part's rc and the B
    passes' counters, in the doc's words."""
    sm, out, a = _summary(), _outcome(), _alt()
    ev = json.loads((SESSION / "kernel.log").read_text())
    text = "".join(e["data"] for e in ev)
    rcs = [
        json.loads((SESSION / f"{p}.result.json").read_text()).get("rc", 0)
        for p in ("tests", "alt")
    ]
    setup = json.loads((SESSION / "setup.result.json").read_text())
    assert rcs == [0, 0] and all(
        v == 0 for k, v in setup.items() if k.startswith("rc_")
    )
    assert "HARD" not in text.upper()
    assert "Every part returned rc 0, and the hard stop did not fire." in out
    ab, bb = _arm_range(sm, "A", "busy"), _arm_range(sm, "B", "busy")
    aw, bw = _arm_range(sm, "A", "wall"), _arm_range(sm, "B", "wall")
    assert bb[1] < ab[0] and bw[1] < aw[0]
    assert f"{ab[1]:.2f}. The ranges do not overlap." in out
    assert f"{aw[1]:.2f} off. These ranges do not overlap either." in out
    b = [p for p in a["ranks"]["0"]["plan"] if p["arm"] == "B"]
    assert all(
        p["ids_steps"] == p["alt_steps"] == p["graph_steps"] == s.DECODE_STEPS
        for p in b
    )
    assert (
        f"and every B pass {s.DECODE_STEPS} steps, all of them ids steps on the alternate recording"
        in out
    )


def test_the_clock_paragraph():
    sm, out = _summary(), _outcome()
    ck = sm["clocks"]
    touched_a = sm["arm_means_ms"]["touched"]["A"]
    rel = max(ck[g]["b_over_a_minus_1"] for g in ("0", "1"))
    assert f"which cost only {touched_a:.2f} ms a step in A" in out
    assert (
        f"A {100 * rel:.1f}% clock change could move them by about {touched_a * rel:.2f} ms"
        in out
    )
    assert f"against the {sm['touched_saved_ms']:.2f} ms they fell" in out
    assert all(abs(ck[g]["b_over_a_minus_1"]) <= s.CLOCK_REL_MAX for g in ("0", "1"))
    assert "inside item 7's band" in out
    # the paired clock gap and its standard error, per GPU
    _, _, alt, res, rows = s.load_dir(str(SESSION))
    ms = s.check(alt, res)["measured"]
    s.clocks(ms, rows)
    for g, label in (("0", "GPU 0"), ("1", "GPU 1")):
        d = []
        for j in range(1, len(ms) - 1, 2):
            a0, b, a1 = (ms[i]["gpu"][g]["sm_mhz_mean"] for i in (j - 1, j, j + 1))
            d.append(100 * (b / ((a0 + a1) / 2) - 1))
        assert abs(statistics.fmean(d)) < 2 * _se(d)  # not resolved
        assert (
            f"{statistics.fmean(d):+.1f}% (standard error {_se(d):.1f}) on {label}"
            in out
        )
    assert (
        "That is within the clock's pass-to-pass noise, not a resolved difference."
        in out
    )
    for arm in ("A", "B"):
        for g in ("0", "1"):
            assert ck[g][arm]["temp_c_max"] == 78.0
            assert "sw_power_cap" in ck[g][arm]["throttle_seen"]
    assert (
        "Both arms reached 78 °C at most, and the software power cap showed in both."
        in out
    )


def test_the_untouched_kernels_net_and_their_parts():
    sm, out = _summary(), _outcome()
    u = sm["pairs_ms"]["untouched"]["mean"]
    assert (
        f"around a mean of {statistics.fmean(u):.2f} ms (standard error {_se(u):.2f} ms)"
        in out
    )
    ar, gm, at = (_kind_pairs(k) for k in ("allreduce", "gemm", "attention"))
    assert all(x > 0 for x in ar) and all(x < 0 for x in gm) and all(x < 0 for x in at)
    assert (
        f"in B the all-reduce took {statistics.fmean(ar):.2f} ms less, while the GEMMs took "
        f"{-statistics.fmean(gm):.2f} ms more and attention {-statistics.fmean(at):.2f} ms more"
    ) in out
    assert "each in 12 of 12 pairs" in out
    assert (
        f"the difference was {statistics.fmean(u):.2f} ms (standard error {_se(u):.2f})"
        in out
    )
    r = _readme()
    # the drift's size rounds up in README.md (tests/readme_numbers.json:
    # -untouched_drift_ms, "up"), so the negative mean rounds down; the pair
    # spread is a noise floor and rounds to the nearest
    assert statistics.fmean(u) < 0
    drift = directed(statistics.fmean(u), "{:.2f}", "down")
    assert (
        f"unchanged on net: a mean of {drift} ms, with the {len(u)} pairs "
        f"from {min(u):.2f} to {max(u):.2f}"
    ) in r


def test_the_gather_against_the_first_session():
    first, sm, out = json.loads(FIRST.read_text()), _summary(), _outcome()
    g1 = first["allgather_ms"]
    off = (g1["step_off_1"] + g1["step_off_2"]) / 2
    on = (g1["step_on_1"] + g1["step_on_2"]) / 2
    g = sm["gather_ms"]
    assert (
        f"the first session measured the full gather at {off:.2f} ms and the local one at "
        f"{on:.2f} ms; here {g['A']:.2f} and {g['B']:.3f}"
    ) in out


def test_the_readme_says_how_the_session_ran():
    r, a = _readme(), _alt()
    w = a["ranks"]["0"]["warm"]
    assert w["steady"]
    assert "after a warm-up until both GPUs were steady" in r
    full = " ".join((ROOT / "README.md").read_text().split())
    assert (
        f"nanoserve against itself in two sessions, at batch {a['args']['batch']}"
        in full
    )


def test_the_gemms_are_the_largest_untouched_part():
    _, _, alt, res, _ = s.load_dir(str(SESSION))
    ms = s.check(alt, res)["measured"]
    kinds = {k for m in ms for rk in ("0", "1") for k in m["ranks"][rk]["kinds"]}
    untouched = kinds - set(s.TOUCHED)
    mean = {
        k: statistics.fmean(
            m["ranks"][rk]["kinds"].get(k, 0.0)
            for m in ms
            if m["arm"] == "A"
            for rk in ("0", "1")
        )
        for k in untouched
    }
    assert max(mean, key=mean.get) == "gemm"


def test_the_readme_labels_each_session():
    """The served rounds and the step runs of the first session, and the
    second session's passes, each under its own label."""
    full = " ".join((ROOT / "README.md").read_text().split())
    i = full.index("- **The local argmax for greedy steps under tensor parallel")
    bullet = full[i : full.index("- **On a 7B model on one L4", i)]
    labels = [m for m in bullet.split("- **")[1:]]
    heads = [x.split("**")[0].rstrip(":") for x in labels]
    assert heads[1:] == [
        "Served at concurrency 32, first session",
        "Per step, first session",
        "Per step, second session, both arms in one process",
    ]
    # the served figures are the first session's
    first = json.loads(FIRST.read_text())
    assert f"TPOT p50 fell {first['tpot_saved_ms']:.2f} ms" in labels[1]
