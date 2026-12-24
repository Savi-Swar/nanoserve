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
        assert f"by {pct}% on GPU {g}" in out or f"{pct}% on GPU {g}" in out
        assert (
            f"({b:,.0f} MHz against {a:,.0f})" in out
            or f"({b:,.0f} against {a:,.0f})" in out
        )
        for arm in ("A", "B"):
            assert ck[g][arm]["temp_c_max"] == 78.0
            assert "sw_power_cap" in ck[g][arm]["throttle_seen"]
    # the untouched kernels did not move with B's higher clock
    assert abs(sm["untouched_drift_ms"]) < 0.05
    assert "so the clock does not explain the saving" in out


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
    sm = _summary()
    assert sm["untouched_drift_ms"] < 0  # A minus B: B's were slower
    assert f"B's were {-sm['untouched_drift_ms']:.2f} ms slower" in out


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
    ):
        assert t in readme, t


def test_the_readme_bullet():
    sm, r = _summary(), _readme()
    a = _alt()
    m = [p for p in a["ranks"]["0"]["plan"] if p["phase"] == "measure"]
    assert f"{len(m)} passes alternated off and on, A B A B ... A" in r
    n = len(sm["pairs_ms"]["busy"]["mean"])
    assert sm["pairs_positive"] == {"0": n, "1": n}
    assert (
        f"GPU busy time per step fell {sm['busy_saved_ms']:.2f} ms (every one of the {n} pairs positive on both ranks)"
        in r
    )  # noqa: E501
    ab, bb = _arm_range(sm, "A", "busy"), _arm_range(sm, "B", "busy")
    aw, bw = _arm_range(sm, "A", "wall"), _arm_range(sm, "B", "wall")
    assert (
        f"the on passes ranged {bb[0]:.2f} to {bb[1]:.2f} ms a step and the off passes {ab[0]:.2f} to {ab[1]:.2f}"
        in r
    )  # noqa: E501
    assert (
        f"Wall time per clean step fell {sm['wall_saved_ms']:.2f} ms: {bw[0]:.2f} to {bw[1]:.2f} ms on, {aw[0]:.2f} to {aw[1]:.2f} off"
        in r
    )  # noqa: E501
    assert "Neither pair of ranges overlaps." in r
    assert sm["untouched_drift_ms"] < 0  # A minus B
    assert (
        f"were {-sm['untouched_drift_ms']:.2f} ms a step slower in the on passes" in r
    )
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
