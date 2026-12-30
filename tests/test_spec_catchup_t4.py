"""The merged catch-up T4 session: bench/spec_catchup_t4_summary.py on
synthetic session directories, the prediction doc against the scorer's
bands, and the Kaggle script against the runner it calls."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import re
import subprocess

import pytest

from bench import spec_catchup_t4_summary as sv
from tests.test_readme_numbers import directed

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "spec_catchup_t4.md"
KAGGLE = ROOT / "scripts" / "kaggle_spec_catchup.py"
RUNNER = ROOT / "scripts" / "spec_draft_profile.py"
SHA = "0123456789ab" + "c" * 28
# frozen once pushed: the prediction's byte length and the commit; set after
# the push (None: the whole doc is read)
PREDICTION_BYTES = 5432
PUSHED = "3ef7ebbfaa2efa22265862dc73e0fd303f392123"
SPEC_S = 0.012  # the speculative engine's seconds per token in every part
# as predicted: mc 1.45x on code, gv 1.36x
VS_GRAPHED = {
    "mc": {"code": 1.45, "rewrite": 1.31, "prose": 1.05},
    "gv": {"code": 1.36, "rewrite": 1.22, "prose": 0.98},
    "compiled": {"code": 1.6, "rewrite": 1.4, "prose": 1.1},
}
FEEDS = 500
REAL_ACCOUNTING = sv.base._accounting  # before any test stubs it


def _load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


DRAFT_MS = {"gv": 39.7, "mc": 35.9, "compiled": 31.0}  # per code round


def _profile(part, vs, eager=3.0, m2=7.6, args=None, counts=None, merged=None):
    a = (sv.ARGS.get(part) or sv.ARGS["mc"]) | (args or {})
    c = {"feeds": FEEDS, "graph_steps": FEEDS} | (counts or {})
    if merged is None:
        merged = 40 if a["merge_catchup"] else 0
    groups = {}
    for g, x in vs.items():
        groups[g] = {
            "plain_graph": {
                "step_s": x * SPEC_S,
                "rows_exact": 3,
                "feeds": 381,
                "graph_steps": 381,
            },
            "served": {
                "runs": [
                    {"decode_speedup": eager, "spec_step_s": SPEC_S, "rows": 3}
                    | {"rows_exact": 3}
                ]
                * a["runs"]
            },
        }
    costs = {"draft_step_ms": {"median": 7.1}, "verify_ms": {"7": {"median": 19}}}
    if a["merge_catchup"]:
        costs["draft_merged2_ms"] = {"median": m2}
    return {
        "environment": {"git": SHA[:7], "git_dirty": False},
        "args": a,
        "costs": costs,
        "drafter": dict(c) | {"merged": merged},
        "verifier": dict(c),
        "groups": groups,
    }


@pytest.fixture(autouse=True)
def _accounting(monkeypatch):
    """Synthetic parts carry no rounds: each part's drafting per code round
    comes from a draft_ms.json beside its profile."""

    def acc(part_dir):
        f = pathlib.Path(part_dir) / "draft_ms.json"
        if not f.exists():
            return {}
        return {"code": {"ms_per_round": {"draft": json.loads(f.read_text())}}}

    monkeypatch.setattr(sv.base, "_accounting", acc)


def _write(d, setup=None, tests=None, rc=None, parts=None, drop=(), draft=None):
    d.mkdir(parents=True, exist_ok=True)
    w = lambda n, o: (d / n).write_text(json.dumps(o))  # noqa: E731
    w(
        "setup.result.json",
        {"sha": SHA, "dirty": "", "rc_uv": 0, "rc_clone": 0, "rc_checkout": 0}
        | {"rc_sync": 0, "gpu": "Tesla T4"}
        | (setup or {}),
    )
    w(
        "tests.result.json",
        {"rc": 0, "ok": True, "cuda_skipped": False, "last": "80 passed"}
        | {"skipped": []}
        | (tests or {}),
    )
    for p in sv.PARTS:
        (d / p).mkdir(exist_ok=True)
        w(f"{p}.result.json", {"rc": (rc or {}).get(p, 0)})
        kw = (parts or {}).get(p, {})
        w(f"{p}/{sv.PROFILE_JSON}", _profile(p, VS_GRAPHED[p], **kw))
        w(f"{p}/draft_ms.json", (draft or DRAFT_MS)[p])
    for n in drop:
        (d / n).unlink()
    return d


def _sum(tmp_path, ref=SHA[:12], **kw):
    return sv.summarize(str(_write(tmp_path / "out", **kw)), ref)


def test_a_session_as_predicted_hits_every_item(tmp_path):
    s = _sum(tmp_path)
    assert {k: v["hit"] for k, v in s["items"].items()} == {
        str(i): True for i in range(1, 9)
    }
    assert s["row"] == {"row": "missed", "code_vs_graphed_plain": 1.45, "target": 1.8}
    assert s["items"]["6"]["lever"] == pytest.approx(1.45 / 1.36)
    assert s["items"]["7"]["saved_ms"] == pytest.approx(3.8)
    assert s["items"]["2"]["merged2_ms"] == 7.6
    assert s["report"]["parts"]["mc"]["merged2_ms"] == 7.6
    json.dumps(s)


def test_the_merged_step_band(tmp_path):
    b = sv.MERGED_MS
    for x, hit in [
        (b[0], True),
        (b[1], True),
        (b[0] - 0.01, False),
        (b[1] + 0.01, False),
    ]:
        got = _sum(tmp_path / str(x), parts={"mc": {"m2": x}})["items"]["2"]
        assert got["hit"] is hit, x


@pytest.mark.parametrize(
    "group, item, band",
    [("code", "3", sv.CODE), ("rewrite", "4", sv.REWRITE), ("prose", "5", sv.PROSE)],
)
def test_the_graphed_plain_bands(tmp_path, monkeypatch, group, item, band):
    monkeypatch.setitem(VS_GRAPHED, "gv", VS_GRAPHED["gv"] | {"code": 1.0})
    for x, hit in [(band[0], True), (band[1], True), (band[0] - 0.01, False)]:
        monkeypatch.setitem(VS_GRAPHED, "mc", VS_GRAPHED["mc"] | {group: x})
        got = _sum(tmp_path / f"{group}{x}")["items"][item]
        assert got["hit"] is hit and got[group] == pytest.approx(x)


def test_the_lever_band_and_the_row(tmp_path, monkeypatch):
    lo, hi = sv.LEVER
    for x, hit in [
        (lo + 1e-9, True),
        (hi - 1e-9, True),
        (lo - 0.001, False),
        (hi + 0.001, False),
    ]:
        monkeypatch.setitem(VS_GRAPHED, "gv", VS_GRAPHED["gv"] | {"code": 1.45 / x})
        got = _sum(tmp_path / f"l{x}")["items"]["6"]
        assert got["hit"] is hit and got["lever"] == pytest.approx(x)
    monkeypatch.setitem(VS_GRAPHED, "mc", VS_GRAPHED["mc"] | {"code": 1.8})
    s = _sum(tmp_path / "met")
    assert s["row"]["row"] == "met" and not s["items"]["8"]["hit"]
    monkeypatch.setitem(VS_GRAPHED, "mc", VS_GRAPHED["mc"] | {"code": 1.7999})
    assert _sum(tmp_path / "missed")["row"]["row"] == "missed"


def test_the_drafting_saved_band(tmp_path):
    lo, hi = sv.DRAFT_SAVED_MS
    for x, hit in [(lo, True), (hi, True), (lo - 0.01, False), (hi + 0.01, False)]:
        draft = DRAFT_MS | {"mc": DRAFT_MS["gv"] - x}
        got = _sum(tmp_path / f"d{x}", draft=draft)["items"]["7"]
        assert got["hit"] is hit and got["saved_ms"] == pytest.approx(x)
    got = _sum(tmp_path / "none", drop=["mc/draft_ms.json"])["items"]["7"]
    assert got == {"hit": False, "saved_ms": None, "draft_ms": {"gv": 39.7, "mc": None}}


@pytest.mark.parametrize(
    "kw, false",
    [
        ({"ref": "f" * 12}, {"sha"}),
        ({"setup": {"dirty": " M x"}}, {"clean"}),
        ({"setup": {"rc_sync": 1}}, {"setup_rc"}),
        ({"tests": {"ok": False}}, {"tests"}),
        ({"tests": {"cuda_skipped": True}}, {"cuda_test"}),
        ({"rc": {"gv": 1}}, {"rc"}),
        ({"rc": {"mc": 124}}, {"rc"}),
        (
            {"parts": {"gv": {"counts": {"graph_steps": FEEDS - 1}}}},
            {"draft_steps", "verify_steps"},
        ),
        (
            {"parts": {"mc": {"counts": {"feeds": 0, "graph_steps": 0}}}},
            {"draft_steps", "verify_steps"},
        ),
        ({"parts": {"mc": {"merged": 0}}}, {"merged"}),
        ({"parts": {"gv": {"merged": 3}}}, {"merged"}),
        ({"parts": {"mc": {"merged": True}}}, {"merged"}),
        (
            {"parts": {"mc": {"args": {"merge_catchup": False}}}},
            {"as_written", "merged"},
        ),
        (
            {"parts": {"gv": {"args": {"merge_catchup": True}}}},
            {"as_written", "merged"},
        ),
        ({"parts": {"mc": {"args": {"runs": 3}}}}, {"as_written"}),
        ({"parts": {"mc": {"args": {"verify_graph": False}}}}, {"as_written"}),
        ({"parts": {"gv": {"args": {"draft_compile": True}}}}, {"as_written"}),
        ({"parts": {"mc": {"args": {"fixed": [6]}}}}, {"as_written"}),
    ],
)
def test_each_check_of_item_1_fails_alone(tmp_path, kw, false):
    s = _sum(tmp_path, **kw)
    assert {k for k, v in s["items"]["1"]["checks"].items() if not v} == false
    assert s["row"]["row"] == "not called"


@pytest.mark.parametrize("part", ["gv", "mc"])
def test_the_graphed_plain_replays_are_checked_in_both_parts(tmp_path, part):
    d = _write(tmp_path / "out")
    p = d / part / sv.PROFILE_JSON
    prof = json.loads(p.read_text())
    prof["groups"]["prose"]["plain_graph"]["graph_steps"] = 380
    p.write_text(json.dumps(prof))
    s = sv.summarize(str(d), SHA[:12])
    assert not s["items"]["1"]["checks"]["plain_steps"]


def test_the_compiled_part_is_never_scored(tmp_path):
    a = _sum(tmp_path / "a")
    b = _sum(tmp_path / "b", rc={"compiled": 1}, drop=[f"compiled/{sv.PROFILE_JSON}"])
    assert a["items"] == b["items"] and a["row"] == b["row"]
    assert b["report"]["parts"]["compiled"]["status"] == "failed"


def test_a_broken_directory_does_not_raise(tmp_path):
    (tmp_path / "x").mkdir()
    s = sv.summarize(str(tmp_path / "x"), SHA[:12])
    assert s["row"]["row"] == "not called"
    assert not any(v["hit"] for k, v in s["items"].items() if k != "8")


# --- the doc and the script ------------------------------------------------


def _doc() -> str:
    raw = DOC.read_bytes()
    return " ".join(raw[:PREDICTION_BYTES].decode().split())


def test_the_pushed_prediction_is_a_prefix():
    if PUSHED is None:
        pytest.skip("set after the push")
    pushed = subprocess.run(
        ["git", "show", f"{PUSHED}:docs/spec_catchup_t4.md"],
        cwd=ROOT,
        capture_output=True,
    )
    if pushed.returncode:
        pytest.skip("shallow checkout")
    assert len(pushed.stdout) == PREDICTION_BYTES
    assert DOC.read_bytes().startswith(pushed.stdout)


def test_the_doc_states_the_scorers_bands():
    d = _doc()
    rows = dict(re.findall(r"\| (\d) \| ([^|]+) \|", d))
    assert sorted(rows) == [str(i) for i in range(1, 9)]
    n = lambda x: f"{x:.1f}" if x == int(x) else f"{x:g}"  # noqa: E731
    f = lambda b: f"{n(b[0])}x to {n(b[1])}x"  # noqa: E731
    assert f"{sv.MERGED_MS[0]:g} to {sv.MERGED_MS[1]:g} ms" in rows["2"]
    assert f(sv.CODE) in rows["3"] and f(sv.REWRITE) in rows["4"]
    assert f(sv.PROSE) in rows["5"] and f(sv.LEVER) in rows["6"]
    lo, hi = sv.DRAFT_SAVED_MS
    assert f"{lo:g} to {hi:g} ms" in rows["7"] and "missed" in rows["8"]
    assert f"{sv.TARGET:g}x or more" in d


def test_the_doc_quotes_the_committed_rounds():
    """The figures the lever was chosen from, read again from the last
    session's committed files."""
    import statistics as st

    res = ROOT / "results" / "spec_verify_t4"
    summ = json.loads((res / "summary.json").read_text())["report"]["parts"]["gv"]
    rounds = json.loads((res / "session/gv/spec_draft_profile_rounds.json").read_text())
    d = _doc()
    share = {}
    for g in ("code", "rewrite", "prose"):
        rows = [x for run in rounds[g]["served"] for x in run if len(x) == 7]
        two = [x for x in rows if x[5] == 2]
        share[g] = len(two) / len(rows)
        if g == "code":
            c1 = st.fmean(x[6] for x in rows if x[5] == 1)
            c2 = st.fmean(x[6] for x in two)
    assert (
        f"58% of code rounds, 56% of rewrites and 40% of prose, at {c2:.2f} ms "
        f"against {c1:.2f} for one"
    ) == (
        f"{share['code']:.0%} of code rounds, {share['rewrite']:.0%} of rewrites and "
        f"{share['prose']:.0%} of prose, at {c2:.2f} ms against {c1:.2f} for one"
    )
    assert f"at {c2:.2f} ms against {c1:.2f} for one" in d
    assert f"{summ['draft_step_ms']:.2f} timed alone, {c1:.2f} as a round's" in d
    assert f"{c2:.2f} for two catch-up tokens" in d
    code = summ["groups"]["code"]
    best = max(code["fixed"].items(), key=lambda kv: kv[1]["speedup"])
    assert (
        f"({code['vs_eager_plain']['mean']:.2f}x against {best[1]['speedup']:.2f}x "
        f"at length {best[0]} on code)"
    ) in d
    v = summ["verify_ms"]
    plain = 1000 / code["graphed_plain_tok_s"]
    assert f"({v['2']:.1f} against {plain:.1f} ms, {v['2'] / plain:.2f})" in d


def test_the_script_runs_the_parts_the_scorer_checks():
    k = _load(KAGGLE)
    sp = _load(RUNNER)
    assert list(k.PARTS) == list(sv.PARTS)
    for p in sv.PARTS:
        a = vars(sp.parse_args(k.part_cmd(p).split()[2:]))
        a["fixed"] = sorted(int(x) for x in a["fixed"].split(","))
        for key, v in (sv.ARGS.get(p) or {}).items():
            assert a[key] == v, (p, key)
    c = vars(sp.parse_args(k.part_cmd("compiled").split()[2:]))
    assert c["merge_catchup"] and c["draft_compile"] and c["verify_compile"]
    caps = sum(v for n, v in k.CAPS_S.items() if n != "summary")
    assert caps + 300 <= 1.2 * 3600
    assert "tests/test_spec_draft_graph.py" in k.TESTS
    assert k.BUNDLE.endswith("nanoserve_spec_catchup_t4.tar.gz")


# --- the outcome -------------------------------------------------------------

RES = ROOT / "results" / "spec_catchup_t4"
HEAD = "## 2026-12-17: the outcome"


@pytest.fixture
def real_accounting(monkeypatch):
    """The outcome reads the committed rounds, not the synthetic stub."""
    monkeypatch.setattr(sv.base, "_accounting", REAL_ACCOUNTING)


def _outcome() -> str:
    raw = DOC.read_text()
    return " ".join(raw[raw.index(HEAD) :].split())


def _committed():
    return json.loads((RES / "summary.json").read_text())


def _rows() -> dict:
    lines = DOC.read_text().split(HEAD)[1].splitlines()
    cells = ([c.strip() for c in x.strip().strip("|").split("|")] for x in lines)
    return {r[0]: r for r in cells if r[0].isdigit()}


def _code_rounds(part):
    import statistics as st

    r = json.loads(
        (RES / "session" / part / "spec_draft_profile_rounds.json").read_text()
    )
    rows = [x for run in r["code"]["served"] for x in run if len(x) == 7]
    after = [x[2] - x[6] for x in rows]
    steps = [x[0] - 1 for x in rows]
    return {
        "catch": st.fmean(x[6] for x in rows),
        "after": st.fmean(after),
        "steps": st.fmean(steps),
        "per_step": sum(after) / sum(steps),
    }


def test_the_summary_is_the_scorer_on_the_session(real_accounting):
    got = sv.summarize(str(RES / "session"), PUSHED[:7])
    assert json.loads(json.dumps(got)) == _committed()


def test_the_session_ran_the_pushed_prediction():
    setup = json.loads((RES / "session" / "setup.result.json").read_text())
    assert setup["sha"] == setup["sha_pinned"] == PUSHED and setup["dirty"] == ""
    assert setup["mode"] == "full" and setup["gpu"] == "Tesla T4"
    tests = json.loads((RES / "session" / "tests.result.json").read_text())
    assert tests["ok"] and not tests["cuda_skipped"] and not tests["skipped"]
    assert tests["last"].startswith("85 passed")
    rcs = json.loads((RES / "session" / "summary.result.json").read_text())["rc"]
    assert rcs == {p: 0 for p in ("tests", *sv.PARTS)}
    log = json.loads((RES / "session" / "kernel.log").read_text())
    first, last = log[0]["time"], log[-1]["time"]
    o = _outcome()
    assert f"kernel log {first:.1f} s to {last:,.1f} s" in o
    assert f"about {(last - first) / 3600:.2f} GPU-hours" in o
    assert "`3ef7ebb` was pushed with one failing test" in o


def test_the_outcome_table_is_the_summary():
    s = _committed()
    it, rep, rows = s["items"], s["report"]["parts"], _rows()
    assert sorted(rows) == [str(i) for i in range(1, 9)]
    hits = {k: v["hit"] for k, v in it.items()}
    assert hits == {str(i): i != 7 for i in range(1, 9)}
    assert s["row"]["row"] == "missed"
    assert "**7 of 8 items hit; the 1.8x row is missed.**" in _outcome()
    mc = rep["mc"]
    assert rows["2"][2] == (
        f"{it['2']['merged2_ms']:.2f} ms (two single steps in the same part: "
        f"{mc['catchup_ms']['2']:.2f})"
    )
    for k, grp in (("3", "code"), ("4", "rewrite"), ("5", "prose")):
        assert it[k][grp] == mc["groups"][grp]["vs_graphed_plain"]
        assert rows[k][2] == f"{it[k][grp]:.2f}x"
    assert (
        rows["6"][2] == f"{it['6']['lever']:.2f}x ({it['6']['gv_code']:.2f}x in part 3)"
    )
    d = it["7"]["draft_ms"]
    assert rows["7"][2] == (
        f"{it['7']['saved_ms']:.2f} ms ({d['gv']:.2f} to {d['mc']:.2f})"
    )
    dr = mc["drafter"]
    assert dr["merged"] > 0 and rep["gv"]["drafter"]["merged"] == 0
    assert (
        f"{dr['merged']:,} merged catch-ups in part 4, none in part 3" in rows["1"][2]
    )
    assert all(r[3] == ("no" if k == "7" else "yes") for k, r in rows.items())


def test_the_outcome_figures():
    s = _committed()
    o, rep = _outcome(), s["report"]["parts"]
    g, gv = rep["mc"]["groups"], rep["gv"]["groups"]
    mc = rep["mc"]
    assert (
        f"took {mc['merged2_ms']:.2f} ms in one step against "
        f"{mc['catchup_ms']['2']:.2f} in two"
    ) in o
    a, b = _code_rounds("gv"), _code_rounds("mc")
    assert f"fell from {a['catch']:.2f} ms to {b['catch']:.2f}" in o
    assert f"the {a['catch'] - b['catch']:.1f} ms item 7 was written for" in o
    lo, hi = sv.DRAFT_SAVED_MS
    assert lo <= a["catch"] - b["catch"] <= hi
    assert round(a["steps"], 2) == round(b["steps"], 2)
    assert (
        f"the same {b['steps']:.2f} a round at {b['per_step']:.2f} ms each against "
        f"{a['per_step']:.2f} in part 3, {b['after'] - a['after']:.2f} ms a round more"
    ) in o
    tok = {p: rep[p]["groups"]["code"]["graphed_plain_tok_s"] for p in ("gv", "mc")}
    mhz = {p: rep[p]["gpu"]["sm_mhz_mean"] for p in ("gv", "mc")}
    assert (
        f"ran {tok['mc']:.1f} tokens/s against {tok['gv']:.1f} in part 3, and the "
        f"mean SM clock was {mhz['mc']:,.0f} MHz against {mhz['gv']:,.0f}"
    ) in o
    assert tok["mc"] < tok["gv"] and mhz["mc"] < mhz["gv"]
    vs = {k: g[k]["vs_graphed_plain"] for k in ("code", "rewrite", "prose")}
    assert (
        f"{vs['code']:.2f}x on code, {vs['rewrite']:.2f}x on rewrites and "
        f"{vs['prose']:.2f}x on prose"
    ) in o
    r = g["code"]["ms_per_round"]
    assert (
        f"the round is {sum(r.values()):.1f} ms for {g['code']['tokens_per_round']:.2f}"
        f" tokens, {r['draft']:.1f} of them drafting"
    ) in o
    c = rep["compiled"]
    cg = c["groups"]
    assert c["rc"] == 0
    assert (
        f"the merged step took {c['merged2_ms']:.2f} ms, the single draft step "
        f"{c['draft_step_ms']:.2f}, and code reached "
        f"{cg['code']['vs_graphed_plain']:.2f}x against graphed plain (rewrites "
        f"{cg['rewrite']['vs_graphed_plain']:.2f}x, prose "
        f"{cg['prose']['vs_graphed_plain']:.2f}x)"
    ) in o
    assert cg["code"]["vs_graphed_plain"] < sv.TARGET
    best = {
        k: max(g[k]["fixed"].items(), key=lambda kv: kv[1]["speedup"])
        for k in ("code", "rewrite", "prose")
    }
    assert (
        f"was {best['code'][0]} on code ({best['code'][1]['speedup']:.2f}x), "
        f"{best['rewrite'][0]} on rewrites ({best['rewrite'][1]['speedup']:.2f}x) "
        f"and {best['prose'][0]} on prose ({best['prose'][1]['speedup']:.2f}x)"
    ) in o
    sm = {k: g[k]["vs_eager_plain"]["mean"] for k in best}
    for k in ("code", "rewrite"):
        assert sm[k] >= best[k][1]["speedup"]
    assert f"({sm['code']:.2f}x and {sm['rewrite']:.2f}x)" in o
    loss = 1 - sm["prose"] / best["prose"][1]["speedup"]
    assert f"{loss:.0%} worse on prose ({sm['prose']:.2f}x)" in o
    for x in (g, gv):
        assert (x["code"]["rows_exact_min"], x["rewrite"]["rows_exact_min"]) == (3, 3)
        assert (
            x["prose"]["rows_exact_min"] == x["prose"]["graphed_plain_rows_exact"] == 2
        )


def test_the_readme_sentence():
    it = _committed()["items"]
    readme = " ".join((ROOT / "README.md").read_text().split())
    # our speedups round down in README.md (tests/readme_numbers.json)
    assert (
        "(`merge_catchup=True`) brings that to "
        f"{directed(it['3']['code'], '{:.2f}', 'down')}x on code, {directed(it['4']['rewrite'], '{:.2f}', 'down')}x on rewrites "
        f"and {directed(it['5']['prose'], '{:.2f}', 'down')}x on prose; the row is still missed "
        "([docs/spec_catchup_t4.md](docs/spec_catchup_t4.md))"
    ) in readme
