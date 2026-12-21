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
    got = json.loads(json.dumps(cr.score(cr.load(str(SESSION)))))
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
