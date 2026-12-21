"""docs/compile_recompiles_t4.md, its scorer and its committed T4 session:
the prediction is the pushed bytes, the summary is the scorer's on the
session, and every figure the outcome quotes is the summary's."""

from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path

from bench import compile_recompiles_summary as cr

ROOT = Path(__file__).resolve().parent.parent
DOC = ROOT / "docs" / "compile_recompiles_t4.md"
SESSION = ROOT / "results" / "compile_recompiles_t4" / "session"
SUMMARY = ROOT / "results" / "compile_recompiles_t4" / "summary.json"

# the prediction as pushed before the session (c4e81de); the outcome goes
# after these bytes, never inside them
PREDICTION_BYTES = 3487
PREDICTION_SHA256 = "1cc0da2cab503c57b625e222dad57e1dbad04143def8e69624a71d5f87b025b3"


def _summary() -> dict:
    return json.loads(SUMMARY.read_text())


def _outcome() -> str:
    return DOC.read_bytes()[PREDICTION_BYTES:].decode()


def test_the_prediction_is_the_pushed_bytes():
    head = DOC.read_bytes()[:PREDICTION_BYTES]
    assert hashlib.sha256(head).hexdigest() == PREDICTION_SHA256
    assert _outcome().startswith("\n## 2026-12-20: the outcome")


def test_the_committed_summary_is_the_scorer_on_the_committed_session():
    got = json.loads(json.dumps(cr.summarize(str(SESSION))))
    assert got == _summary()


def test_the_session_ran_the_pinned_commits_in_order():
    setup = json.loads((SESSION / "setup.result.json").read_text())
    assert setup["sha"] == setup["sha_pinned"]
    assert setup["sha"].startswith("c4e81de") and setup["base"].startswith("2e8e617")
    assert setup["dirty"] == "" and setup["gpu"] == "Tesla T4"
    for p in cr.PARTS:
        r = json.loads((SESSION / f"{p}.result.json").read_text())
        want = setup["base"] if p.startswith("main") else setup["sha"]
        assert r["sha"] == want and r["clone"] == p[:-1]
    s = _summary()
    assert s["valid"] and s["mechanism"]


def _row(label: str) -> list[str]:
    m = re.search(rf"^\| {re.escape(label)} \|(.*)\|$", _outcome(), re.M)
    assert m, label
    return [c.strip() for c in m.group(1).split("|")]


ROWS = {
    "verify7_ms": ("verify, 7 rows (ms)", 2),
    "draft_step_ms": ("draft step (ms)", 2),
    "plain_step_ms": ("graphed plain step, code (ms)", 2),
    "paired_speedup": ("paired speedup, code", 3),
}


def test_the_outcome_table_quotes_the_summary():
    figs = _summary()["figures"]
    for name, (label, nd) in ROWS.items():
        f = figs[name]
        cells = _row(label)
        want = [f"{f['values'][p]:.{nd}f}" for p in cr.PARTS]
        want += [f"{f['ratios'][o]:.3f}" for o in cr.ORDERS]
        want += [f"{100 * f['noise_floor']:.1f}%"]
        want += ["yes" if f["changed"] else "no"]
        assert cells == want, (name, cells, want)
    assert _summary()["changed"] == ["verify7_ms"]


def test_the_outcome_prose_quotes_the_summary():
    s = _summary()
    v = s["figures"]["verify7_ms"]
    text = " ".join(_outcome().split())
    main_first = f"{100 * (1 - v['ratios']['main_first']):.1f}%"
    fix_first = f"{100 * (1 - v['ratios']['fix_first']):.1f}%"
    assert f"{main_first} faster when main runs first" in text
    assert f"{fix_first} faster when the fix runs first" in text
    assert f"same-code spread of {100 * v['noise_floor']:.1f}%" in text
    assert f"the larger gain, {fix_first}" in text
    mhz = {p: f"{s['sm_mhz_mean'][p]:,.0f}" for p in cr.PARTS}
    assert f"main1 ran at a lower mean SM clock ({mhz['main1']} MHz" in text
    assert f"{mhz['main2']} to {mhz['fix2']} for the other parts" in text
    assert f"({mhz['fix2']} and {mhz['main2']} MHz)" in text
    p = s["figures"]["paired_speedup"]
    assert all(r > 1 for r in p["ratios"].values()) and not p["changed"]
    assert abs(p["ratios"]["main_first"] - 1) < p["noise_floor"]
    hits = s["recompile_limit_hits"]
    assert hits["main1"] == hits["main2"] == 1 and hits["fix1"] == hits["fix2"] == 0
    assert "Each main part logged one recompile-limit hit" in text
    tests = json.loads((SESSION / "tests.result.json").read_text())
    assert tests["last"].startswith("45 passed") and "tests passed (45)" in text


def test_the_rule_needs_both_orders_beyond_the_floor():
    parts = cr.load(str(SESSION))
    # make the fix-first pair agree with main: no figure can change
    flat = copy.deepcopy(parts)
    flat["fix2"] = copy.deepcopy(flat["main2"])
    flat["fix2"]["recompile_limit_hits"] = 0
    s = cr.score(flat)
    assert not s["figures"]["verify7_ms"]["changed"]
    # a fix part that hits the limit fails the mechanism
    hit = copy.deepcopy(parts)
    hit["fix1"]["recompile_limit_hits"] = 1
    assert not cr.score(hit)["mechanism"]
    # and so does a main part that never hit it
    quiet = copy.deepcopy(parts)
    quiet["main2"]["recompile_limit_hits"] = 0
    assert not cr.score(quiet)["mechanism"]
    # a wider same-code spread swallows the verify change
    noisy = copy.deepcopy(parts)
    noisy["main2"]["verify7_ms"] = parts["main1"]["verify7_ms"] * 1.10
    assert not cr.score(noisy)["figures"]["verify7_ms"]["changed"]


def test_the_outcome_names_the_rounding_and_the_raw_plain_step():
    s = _summary()
    raw = s["plain_step_ms_raw"]
    text = " ".join(_outcome().split())
    vals = ", ".join(f"{raw['values'][p]:.3f}" for p in cr.PARTS)
    assert f"({vals} ms in the order main1, fix1, fix2, main2)" in text
    r = raw["ratios"]
    assert f"{r['main_first']:.4f} and {r['fix_first']:.4f}" in text
    assert f"against a floor of {raw['noise_floor']:.4f}" in text
    assert all(x < 1 and abs(x - 1) > raw["noise_floor"] for x in r.values())
    fig = s["figures"]["plain_step_ms"]
    assert f"{fig['noise_floor']:.4f}" in text and not fig["changed"]
    pct = [f"{100 * (1 - r[o]):.1f}%" for o in cr.ORDERS]
    assert f"{pct[0]} and {pct[1]} faster" in text


def test_the_outcome_reports_token_exactness():
    ex = _summary()["exactness"]
    text = " ".join(_outcome().split())
    for p in cr.PARTS:
        for g in ("code", "rewrite"):
            e = ex[p][g]
            assert e["plain_graph"] == 3 and e["served"] == [3, 3, 3]
            assert e["fixed"] == {"6": 3}
    for p in ("main1", "main2"):
        e = ex[p]["prose"]
        assert e["plain_graph"] == 2 and e["served"] == [3, 3, 3]
        assert e["fixed"] == {"6": 3}
    for p in ("fix1", "fix2"):
        e = ex[p]["prose"]
        assert e["plain_graph"] == 3 and e["served"] == [2, 2, 2]
        assert e["fixed"] == {"6": 2}
    assert "Code and rewrite: 3 of 3 rows exact in every arm of every part" in text
    assert (
        "On main, the compiled graphed plain decode matched 2 of 3 prose rows "
        "and the speculative arms 3 of 3; with the fix, the plain decode "
        "matched 3 of 3 and the speculative arms (every served run and the "
        "fixed length) 2 of 3"
    ) in text


def test_beyond_the_floor_in_both_orders_implies_one_side():
    """Rule 3's same-side clause never decides alone: with the floor f the
    larger same-code spread, fix2/fix1 <= 1 + f and main1/main2 <= 1/(1 - f),
    so the fix-first ratio over the main-first one is at most
    (1 + f)/(1 - f), and ratios below 1 - f and above 1 + f cannot both
    occur (nor the reverse). Checked on random sessions."""
    import random

    rng = random.Random(0)
    seen = 0
    for _ in range(20000):
        v = {p: rng.uniform(0.8, 1.2) for p in cr.PARTS}
        ratios, floor = cr.ratios_and_floor(v)
        if all(abs(r - 1) > floor for r in ratios.values()):
            seen += 1
            assert all(r > 1 for r in ratios.values()) or all(
                r < 1 for r in ratios.values()
            )
    assert seen > 100
