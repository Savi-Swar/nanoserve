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

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "spec_verify_t4.md"
KAGGLE = ROOT / "scripts" / "kaggle_spec_verify.py"
RUNNER = ROOT / "scripts" / "spec_draft_profile.py"
SHA = "0123456789ab" + "c" * 28
# frozen once pushed: the prediction's byte length and the commit; set after
# the push (None: the whole doc is read)
PREDICTION_BYTES = None
PUSHED = None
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
