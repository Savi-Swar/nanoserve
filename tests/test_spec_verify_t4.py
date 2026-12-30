"""The graphed-verify T4 session: bench/spec_verify_t4_summary.py on
synthetic session directories, the prediction doc against the scorer's
bands, and the Kaggle script against the runner it calls."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import re
import subprocess

import pytest

from bench import spec_verify_t4_summary as sv
from tests.test_readme_numbers import directed

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "spec_verify_t4.md"
KAGGLE = ROOT / "scripts" / "kaggle_spec_verify.py"
RUNNER = ROOT / "scripts" / "spec_draft_profile.py"
SHA = "0123456789ab" + "c" * 28
# frozen once pushed: the prediction's byte length and the commit; set after
# the push (None: the whole doc is read)
PREDICTION_BYTES = 4965
PUSHED = "78927efbe07eb51454cd646447c27a908d394a39"
SPEC_S = 0.012  # the speculative engine's seconds per token in every part
# as predicted: graphed plain 17.1 ms; gv 1.4x on code, dg 1.0x
VS_GRAPHED = {
    "gv": {"code": 1.4, "rewrite": 1.25, "prose": 0.95},
    "dg": {"code": 1.0, "rewrite": 0.85, "prose": 0.65},
    "compiled": {"code": 1.5, "rewrite": 1.3, "prose": 1.0},
}
FEEDS = 500


def _load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _profile(part, vs, eager=3.0, v7=20.0, args=None, counts=None):
    a = (sv.ARGS.get(part) or sv.ARGS["gv"]) | (args or {})
    c = {"feeds": FEEDS, "graph_steps": FEEDS} | (counts or {})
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
    return {
        "environment": {"git": SHA[:7], "git_dirty": False},
        "args": a,
        "costs": {"verify_ms": {"7": {"median": v7}}, "draft_step_ms": {"median": 7}},
        "drafter": dict(c),
        "verifier": dict(c) if a["verify_graph"] else None,
        "groups": groups,
    }


def _write(d, setup=None, tests=None, rc=None, parts=None, drop=()):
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
        {"rc": 0, "ok": True, "cuda_skipped": False, "last": "73 passed"}
        | {"skipped": []}
        | (tests or {}),
    )
    for p in sv.PARTS:
        (d / p).mkdir(exist_ok=True)
        w(f"{p}.result.json", {"rc": (rc or {}).get(p, 0)})
        kw = (parts or {}).get(p, {})
        w(f"{p}/{sv.PROFILE_JSON}", _profile(p, VS_GRAPHED[p], **kw))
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
    assert s["row"] == {"row": "missed", "code_vs_graphed_plain": 1.4, "target": 1.8}
    assert s["items"]["6"]["lever"] == pytest.approx(1.4)
    assert s["items"]["7"]["code_vs_eager_plain"] == 3.0
    assert s["items"]["2"]["verify7_ms"] == 20.0
    json.dumps(s)


@pytest.mark.parametrize(
    "item, kw, band",
    [
        ("2", lambda x: {"parts": {"gv": {"v7": x}}}, sv.VERIFY7_MS),
        ("7", lambda x: {"parts": {"gv": {"eager": x}}}, sv.CODE_EAGER),
    ],
)
def test_the_band_edges(tmp_path, item, kw, band):
    for x, hit in [
        (band[0], True),
        (band[1], True),
        (band[0] - 0.01, False),
        (band[1] + 0.01, False),
    ]:
        assert _sum(tmp_path / str(x), **kw(x))["items"][item]["hit"] is hit, x


@pytest.mark.parametrize(
    "group, item, band",
    [("code", "3", sv.CODE), ("rewrite", "4", sv.REWRITE), ("prose", "5", sv.PROSE)],
)
def test_the_graphed_plain_bands(tmp_path, monkeypatch, group, item, band):
    for x, hit in [(band[0], True), (band[1], True), (band[1] + 0.01, False)]:
        monkeypatch.setitem(VS_GRAPHED, "gv", VS_GRAPHED["gv"] | {group: x})
        got = _sum(tmp_path / f"{group}{x}")["items"][item]
        assert got["hit"] is hit and got[group] == pytest.approx(x)


def test_the_lever_and_the_row(tmp_path, monkeypatch):
    monkeypatch.setitem(VS_GRAPHED, "dg", VS_GRAPHED["dg"] | {"code": 1.4 / 1.61})
    assert not _sum(tmp_path / "a")["items"]["6"]["hit"]
    monkeypatch.setitem(VS_GRAPHED, "dg", VS_GRAPHED["dg"] | {"code": 1.4 / 1.2})
    assert _sum(tmp_path / "b")["items"]["6"]["hit"]
    monkeypatch.setitem(VS_GRAPHED, "gv", VS_GRAPHED["gv"] | {"code": 1.8})
    s = _sum(tmp_path / "c")
    assert s["row"]["row"] == "met" and not s["items"]["8"]["hit"]
    monkeypatch.setitem(VS_GRAPHED, "gv", VS_GRAPHED["gv"] | {"code": 1.7999})
    assert _sum(tmp_path / "d")["row"]["row"] == "missed"


@pytest.mark.parametrize(
    "kw, false",
    [
        ({"ref": "f" * 12}, {"sha"}),
        ({"setup": {"dirty": " M x"}}, {"clean"}),
        ({"setup": {"rc_sync": 1}}, {"setup_rc"}),
        ({"tests": {"ok": False}}, {"tests"}),
        ({"tests": {"cuda_skipped": True}}, {"cuda_test"}),
        ({"rc": {"dg": 1}}, {"rc"}),
        ({"rc": {"gv": 124}}, {"rc"}),
        ({"parts": {"dg": {"counts": {"graph_steps": FEEDS - 1}}}}, {"draft_steps"}),
        (
            {"parts": {"gv": {"counts": {"graph_steps": 0}}}},
            {"draft_steps", "verify_steps"},
        ),
        (
            {"parts": {"gv": {"counts": {"feeds": 0, "graph_steps": 0}}}},
            {"draft_steps", "verify_steps"},
        ),
        (
            {"parts": {"gv": {"args": {"verify_graph": False}}}},
            {"as_written", "verify_steps"},
        ),
        ({"parts": {"dg": {"args": {"verify_graph": True}}}}, {"as_written"}),
        ({"parts": {"gv": {"args": {"runs": 3}}}}, {"as_written"}),
        ({"parts": {"gv": {"args": {"verify_compile": True}}}}, {"as_written"}),
        ({"parts": {"dg": {"args": {"fixed": [4]}}}}, {"as_written"}),
    ],
)
def test_each_check_of_item_1_fails_alone(tmp_path, kw, false):
    s = _sum(tmp_path, **kw)
    assert {k for k, v in s["items"]["1"]["checks"].items() if not v} == false
    assert s["row"]["row"] == "not called"


def test_the_graphed_plain_replays_are_checked(tmp_path):
    d = _write(tmp_path / "out")
    p = d / "gv" / sv.PROFILE_JSON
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
        ["git", "show", f"{PUSHED}:docs/spec_verify_t4.md"],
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
    assert f"{sv.VERIFY7_MS[0]:g} to {sv.VERIFY7_MS[1]:g} ms" in rows["2"]
    assert f(sv.CODE) in rows["3"] and f(sv.REWRITE) in rows["4"]
    assert f(sv.PROSE) in rows["5"] and f(sv.LEVER) in rows["6"]
    assert f(sv.CODE_EAGER) in rows["7"] and "missed" in rows["8"]
    assert "or more" in d and f"{sv.TARGET:g}x" in d


def test_the_script_runs_the_parts_the_scorer_checks():
    k = _load(KAGGLE)
    sp = _load(RUNNER)
    assert list(k.PARTS) == list(sv.PARTS)
    for p in sv.PARTS:
        a = vars(sp.parse_args(k.part_cmd(p).split()[2:]))
        a["fixed"] = sorted(int(x) for x in a["fixed"].split(","))
        for key, v in (sv.ARGS.get(p) or {}).items():
            assert a[key] == v, (p, key)
    assert vars(sp.parse_args(k.part_cmd("compiled").split()[2:]))["verify_compile"]
    caps = sum(v for n, v in k.CAPS_S.items() if n != "summary")
    assert caps + 300 <= 1.2 * 3600
    assert "tests/test_spec_draft_graph.py" in k.TESTS
    assert k.BUNDLE.endswith("nanoserve_spec_verify_t4.tar.gz")


# --- the outcome -------------------------------------------------------------

RES = ROOT / "results" / "spec_verify_t4"
HEAD = "## 2026-12-17: the outcome"


def _outcome() -> str:
    raw = DOC.read_text()
    return " ".join(raw[raw.index(HEAD) :].split())


def _committed():
    return json.loads((RES / "summary.json").read_text())


def _rows() -> dict:
    lines = DOC.read_text().split(HEAD)[1].splitlines()
    cells = ([c.strip() for c in x.strip().strip("|").split("|")] for x in lines)
    return {r[0]: r for r in cells if r[0].isdigit()}


def test_the_summary_is_the_scorer_on_the_session():
    got = sv.summarize(str(RES / "session"), PUSHED[:7])
    assert json.loads(json.dumps(got)) == _committed()


def test_the_session_ran_the_pushed_prediction():
    setup = json.loads((RES / "session" / "setup.result.json").read_text())
    assert setup["sha"] == setup["sha_pinned"] == PUSHED and setup["dirty"] == ""
    assert setup["mode"] == "full" and setup["gpu"] == "Tesla T4"
    tests = json.loads((RES / "session" / "tests.result.json").read_text())
    assert tests["ok"] and not tests["cuda_skipped"] and not tests["skipped"]
    assert tests["last"].startswith("73 passed")
    rcs = json.loads((RES / "session" / "summary.result.json").read_text())["rc"]
    assert rcs == {p: 0 for p in ("tests", *sv.PARTS)}
    log = json.loads((RES / "session" / "kernel.log").read_text())
    first, last = log[0]["time"], log[-1]["time"]
    o = _outcome()
    assert f"kernel log {first:.1f} s to {last:,.1f} s" in o
    assert f"about {(last - first) / 3600:.2f} GPU-hours" in o


def test_the_outcome_table_is_the_summary():
    s = _committed()
    it, rep, rows = s["items"], s["report"]["parts"], _rows()
    assert sorted(rows) == [str(i) for i in range(1, 9)]
    assert all(v["hit"] for v in it.values()) and s["row"]["row"] == "missed"
    assert "**8 of 8 items hit; the 1.8x row is missed.**" in _outcome()
    gv = rep["gv"]
    assert rows["2"][2] == (
        f"{it['2']['verify7_ms']:.1f} ms (eager in the same part: "
        f"{gv['eager_verify_ms']['7']:.1f})"
    )
    for k, grp in (("3", "code"), ("4", "rewrite"), ("5", "prose")):
        assert it[k][grp] == gv["groups"][grp]["vs_graphed_plain"]
        assert rows[k][2] == f"{it[k][grp]:.2f}x"
    assert (
        rows["6"][2] == f"{it['6']['lever']:.2f}x ({it['6']['dg_code']:.2f}x in part 3)"
    )
    e = gv["groups"]["code"]["vs_eager_plain"]
    assert e["mean"] == it["7"]["code_vs_eager_plain"]
    assert rows["7"][2] == f"{e['mean']:.2f}x ({e['min']:.2f} to {e['max']:.2f})"
    v, d = gv["verifier"], gv["drafter"]
    assert v["feeds"] == v["graph_steps"] and d["feeds"] == d["graph_steps"]
    assert (
        f"{v['feeds']:,} of {v['graph_steps']:,} verify steps, "
        f"{d['feeds']:,} of {d['graph_steps']:,} draft forwards"
    ) in rows["1"][2]
    assert all(r[3] == "yes" for r in rows.values())


def test_the_outcome_figures():
    s = _committed()
    o, rep = _outcome(), s["report"]["parts"]
    gv, g, dg = rep["gv"], rep["gv"]["groups"], rep["dg"]["groups"]
    plain = 1000 / g["code"]["graphed_plain_tok_s"]
    ver, eag = gv["verify_ms"].values(), gv["eager_verify_ms"].values()
    assert sorted(gv["verify_ms"], key=int) == [str(n) for n in range(1, 14)]
    assert (
        f"costs {min(ver):.1f} to {max(ver):.1f} ms for 1 to 13 tokens, "
        f"{min(ver) / plain:.2f} to {max(ver) / plain:.2f} graphed plain steps, "
        f"against {min(eag):.1f} to {max(eag):.1f} ms eager"
    ) in o
    r0, r1 = dg["code"]["ms_per_round"], g["code"]["ms_per_round"]
    assert (
        f"from {sum(r0.values()):.1f} ms to {sum(r1.values()):.1f}: "
        f"{r1['draft']:.1f} ms drafting, {r1['verify']:.1f} verifying"
    ) in o
    assert r1["draft"] > 2 * r1["verify"]  # "two thirds of the round"
    tpr = g["code"]["tokens_per_round"]
    assert tpr == dg["code"]["tokens_per_round"]
    assert f"({tpr:.2f} tokens a round on code)" in o
    tok = g["code"]["graphed_plain_tok_s"]
    assert f"graphed decode, {tok:.1f} tokens/s ({plain:.1f} ms a token)" in o
    vs = {k: g[k]["vs_graphed_plain"] for k in ("code", "rewrite", "prose")}
    assert (
        f"wins on code ({vs['code']:.2f}x) and rewrites ({vs['rewrite']:.2f}x) "
        f"and breaks even on prose ({vs['prose']:.2f}x)"
    ) in o
    need = plain / sv.TARGET * tpr
    assert f"At {tpr:.2f} tokens a round, 1.8x on code needs a round of {need:.1f}" in o
    assert (
        f"from {r1['draft']:.1f} ms to about {need - r1['verify'] - r1['other']:.1f}"
    ) in o
    c = rep["compiled"]
    assert c["rc"] == 0
    cc = c["groups"]["code"]
    assert (
        f"7 tokens took {c['verify_ms']['7']:.1f} ms, the draft step "
        f"{c['draft_step_ms']:.1f} ms, and code reached "
        f"{cc['vs_graphed_plain']:.2f}x against graphed plain "
        f"({cc['vs_eager_plain']['mean']:.2f}x against eager plain)"
    ) in o
    assert cc["vs_graphed_plain"] < sv.TARGET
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
    x = rep["gv"]["groups"]
    assert (x["code"]["rows_exact_min"], x["rewrite"]["rows_exact_min"]) == (3, 3)
    assert x["prose"]["rows_exact_min"] == x["prose"]["graphed_plain_rows_exact"] == 2
    mhz = {p: rep[p]["gpu"]["sm_mhz_mean"] for p in rep}
    assert (
        f"Mean SM clock: {mhz['dg']:,.0f} MHz in part 3, {mhz['gv']:,.0f} in "
        f"part 4 and {mhz['compiled']:,.0f} in part 5"
    ) in o


def test_the_readme_sentence():
    it = _committed()["items"]
    readme = " ".join((ROOT / "README.md").read_text().split())
    # our speedups round down in README.md (tests/readme_numbers.json)
    code = directed(it["3"]["code"], "{:.2f}", "down")
    rewrite = directed(it["4"]["rewrite"], "{:.2f}", "down")
    prose = directed(it["5"]["prose"], "{:.2f}", "down")
    eager = directed(it["7"]["code_vs_eager_plain"], "{:.2f}", "down")
    assert (
        f"(`verify_graph=True`) lifts that to {code}x on code, "
        f"{rewrite}x on rewrites and {prose}x on "
        f"prose against the target's graphed decode "
        f"({eager}x on code against eager plain); "
        "the row is still missed, and drafting is now two thirds of each round "
        "([docs/spec_verify_t4.md](docs/spec_verify_t4.md))"
    ) in readme
