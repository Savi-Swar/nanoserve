"""The T4 profile session's committed summary: it is what the scorer makes
of the session's files, and docs/spec_draft_profile_t4.md states its
numbers."""

from __future__ import annotations

import json
import pathlib
import re

import pytest

from bench import spec_draft_profile_summary as ps

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "spec_draft_profile_t4"
DOC = (ROOT / "docs" / "spec_draft_profile_t4.md").read_text()
FLAT = " ".join(DOC.split())
GROUPS = ("code", "rewrite", "prose")
NAMES = {
    "code": "code",
    "rewrite": "structured rewrites",
    "prose": "open prose",
}


@pytest.fixture(scope="module")
def s():
    return json.loads((RES / "summary.json").read_text())


def _row(label: str) -> list[str]:
    rows = [
        [c.strip() for c in line.strip().strip("|").split("|")]
        for line in DOC.splitlines()
        if line.startswith("|")
    ]
    hits = [r for r in rows if r[0] == label]
    assert hits, label
    return hits


def test_the_summary_is_the_scorer_on_the_sessions_files(s):
    # through JSON, as the file was written (its keys are strings)
    assert json.loads(json.dumps(ps.summarize(RES / "session"))) == s
    assert json.loads((RES / "session" / "summary.json").read_text()) == s


def test_the_session_ran_clean_at_the_commit_the_doc_names(s):
    env = s["environment"]
    assert env["git"] == "2d87a89" and env["git_dirty"] is False
    assert env["gpu"] == "Tesla T4"
    assert "`2d87a89`" in DOC
    setup = json.loads((RES / "session" / "setup.result.json").read_text())
    assert setup["sha"].startswith("2d87a89") and setup["dirty"] == ""
    tests = json.loads((RES / "session" / "tests.result.json").read_text())
    assert tests["ok"] and tests["last"].startswith("46 passed")
    assert json.loads((RES / "session" / "profile.result.json").read_text())["rc"] == 0
    a = s["args"]
    assert (a["runs"], a["max_tokens"], a["k"], a["reps"]) == (5, 128, 6, 30)
    assert a["fixed"] == [1, 2, 3, 4, 6, 8, 12]
    assert "Five runs a group" in DOC and "medians of 30" in DOC


def test_the_per_forward_costs(s):
    c = s["costs_ms"]
    assert c["context_len"] == 112 and "112-token context" in DOC
    want = [
        ("target, one token (a plain step)", c["plain_step"], 1.0),
        ("draft model, one token", c["draft_step"], c["draft_over_plain"]),
        ("target verify, 2 tokens", c["verify"]["2"], c["verify_over_plain"]["2"]),
        ("target verify, 7 tokens", c["verify"]["7"], c["verify_over_plain"]["7"]),
        ("target verify, 13 tokens", c["verify"]["13"], c["verify_over_plain"]["13"]),
    ]
    for label, ms, ratio in want:
        (r,) = _row(label)
        assert r[1] == f"{ms:.1f}" and r[2] == f"{ratio:.2f}", label
    assert "costs 87% of its step" in FLAT
    assert round(c["draft_over_plain"] * 100) == 87
    assert "13 tokens for 1.2 plain steps" in FLAT


def test_the_served_rows(s):
    for g in GROUPS:
        v = s["groups"][g]["served"]
        a = v["accounting"]
        sp = v["speedup"]
        r = _row(NAMES[g])[0]
        assert r[1] == f"{sp['mean']:.2f}x ({sp['min']:.2f} to {sp['max']:.2f})", g
        assert r[2] == f"{a['tokens_per_round']:.2f}"
        assert r[3] == f"{a['accept_rate'] * 100:.0f}%"
        ms = a["ms"]
        assert r[4] == f"{ms['draft']:.1f} + {ms['verify']:.1f} + {ms['other']:.1f}"
        assert sp["max"] < 1.0  # a loss in every run
    a = s["groups"]["code"]["served"]["accounting"]
    plain = s["groups"]["code"]["plain_step_ms"]
    assert "does in 164 ms, and takes 188 ms, 147 of them" in FLAT
    assert round(a["tokens_per_round"] * plain) == 164
    assert round(a["round_ms"]) == 188 and round(a["ms"]["draft"]) == 147
    # the Mac's acceptance on code, to the token
    mac = json.loads((ROOT / "results" / "spec_draft.json").read_text())
    mac_rate = mac["results"]["code"]["runs"][0]["accept_rate"]
    assert round(mac_rate * 100) == round(a["accept_rate"] * 100) == 76
    assert "76% on code in both" in FLAT


def test_survival_by_position(s):
    for g in GROUPS:
        sv = s["groups"][g]["survival"]["s"]
        r = _row(NAMES[g])[1]
        assert r[1:] == [f"{sv[j - 1]:.2f}" for j in (1, 2, 3, 4, 6, 8, 12)], g
        assert all(a >= b - 0.02 for a, b in zip(sv, sv[1:], strict=False))


def test_the_ceilings_and_the_limit(s):
    c = s["groups"]["code"]["ceilings"]
    want = {
        "nothing": "measured",
        "every rejection (perfect acceptance)": "perfect_acceptance",
        "the verify forward's extra cost (one plain step)": "verify_at_one_plain_step",
        "the draft model's cost": "free_draft",
    }
    for label, key in want.items():
        (r,) = _row(label)
        assert r[1] == f"{c[key]['speedup']:.2f}x", label
    for g in GROUPS:
        v = s["groups"][g]
        assert v["limit"] == "free_draft", g
        assert v["ceilings"]["measured"]["speedup"] < 1.0
        assert v["reaches_target"]["free_draft"] is True
        assert v["reaches_target"]["perfect_acceptance"] is False
    cl = {g: s["groups"][g]["ceilings"] for g in GROUPS}
    assert "4.9x on rewrites and 2.8x on prose with a free draft" in FLAT
    assert f"{cl['rewrite']['free_draft']['speedup']:.1f}" == "4.9"
    assert f"{cl['prose']['free_draft']['speedup']:.1f}" == "2.8"
    assert "1.12x to 1.13x with perfect acceptance" in FLAT
    pa = [cl[g]["perfect_acceptance"]["speedup"] for g in GROUPS]
    assert f"{min(pa):.2f}" == "1.12" and f"{max(pa):.2f}" == "1.13"


def test_the_models_error_and_the_best_fixed_length(s):
    said = re.search(
        r"within (-?\d+)% to \+?(-?\d+)% on code, (-?\d+)% to \+?(-?\d+)% on "
        r"rewrites and (-?\d+)% to (-?\d+)% on prose",
        FLAT,
    )
    got = []
    for g in GROUPS:
        e = s["groups"][g]["model_error"]
        assert sorted(e, key=int) == ["1", "2", "3", "4", "6", "8", "12"]
        got += [round(min(e.values()) * 100), round(max(e.values()) * 100)]
    assert [int(x) for x in said.groups()] == got
    f = s["groups"]["code"]["fixed"]
    best = max(f, key=lambda k: f[k]["speedup"])
    assert best == "2" and f"{f[best]['speedup']:.2f}" == "0.93"
    assert "0.93x on code (length 2)" in FLAT
    for g in GROUPS:
        fx = s["groups"][g]["fixed"]
        assert max(x["speedup"] for x in fx.values()) < 1.0, g


def test_rows_that_match_plain_greedy(s):
    exact = {g: s["groups"][g]["served"]["rows_exact_min"] for g in GROUPS}
    assert exact == {"code": 3, "rewrite": 3, "prose": 2}
    raw = json.loads((RES / "session" / "spec_draft_profile.json").read_text())
    for g in GROUPS:
        runs = raw["groups"][g]["served"]["runs"]
        assert {r["rows"] for r in runs} == {3}
        assert {r["rows_exact"] for r in runs} == {exact[g]}
    assert "two of the three rows matched plain greedy" in FLAT
