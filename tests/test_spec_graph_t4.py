"""The draft model through the CUDA-graphed step on a T4
(docs/spec_graph_t4.md): its scorer (bench/spec_graph_t4_summary.py) on
synthetic session directories, and its Kaggle script
(scripts/kaggle_spec_graph.py), read and driven with a fake shell, never
run."""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import pathlib
import re
import statistics
import subprocess
import time

import pytest

from bench import spec_draft_profile_summary as ps
from bench import spec_graph_t4_summary as sg
from tests.test_readme_numbers import directed

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "spec_graph_t4.md"
SCRIPT = ROOT / "scripts" / "kaggle_spec_graph.py"
RUNNER = ROOT / "scripts" / "spec_draft_profile.py"
OLD = ROOT / "results" / "spec_draft_profile_t4" / "session"
REF = "0123456789ab"
SHA = REF + "c" * 28
# The prediction is frozen once pushed: its byte length at the push, and the
# commit that pushed it (the one the session ran)
PREDICTION_BYTES = 6798
PUSHED = "277d015bb26884d4cd0d752a469dc13a7db6ac68"

# a session as predicted: the eager drafter a loss, the graphed one ahead of
# eager plain and about level with graphed plain
SPEED = {
    "eager1": {"code": 0.87, "rewrite": 0.79, "prose": 0.68},
    "graph": {"code": 1.8, "rewrite": 1.5, "prose": 1.2},
    "eager2": {"code": 0.86, "rewrite": 0.81, "prose": 0.67},
    "compiled": {"code": 1.95, "rewrite": 1.55, "prose": 1.25},
}
GRAPHED = {"code": 1.1, "rewrite": 0.95, "prose": 0.8}
STEP_MS = {"eager1": 29.1, "graph": 9.0, "eager2": 29.3, "compiled": 7.5}
EAGER_STEP_MS = 29.2
SPEC_STEP_S = 1 / 64  # a power of two: ratios against it are exact
FEEDS = 4000
PART_ARGS = dict(sg.ARGS) | {
    "compiled": sg.COMMON_ARGS
    | {
        "draft_graph": True,
        "draft_compile": True,
        "plain_graph": False,
        "runs": 3,
        "fixed": [6],
    }
}
CSV_HEAD = (
    "timestamp, clocks.current.sm [MHz], power.draw [W], temperature.gpu, "
    "utilization.gpu [%], clocks_event_reasons.active"
)
CSV_ROW = "2026/12/17 01:00:0{}.000, {} MHz, {} W, 50, 40 %, {}"


def _with_mean(v: float, n: int) -> list[float]:
    """n runs at v. Their fmean is v exactly for the defaults above (it is
    not for every float: no three floats have a mean of 0.95)."""
    return [v] * n


def _rounds(k: int, n: int = 10) -> dict:
    """n rounds that each draft k, accept all but two (at least none), and
    take 60 ms drafting, 40 ms verifying and 105 ms in all."""
    one = {
        "drafted": k,
        "accepted": max(k - 2, 0),
        "draft_s": 0.060,
        "verify_s": 0.040,
        "round_s": 0.105,
        "catchup_tokens": 5,
        "catchup_s": 0.012,
        "step_s": [0.0096] * (k - 1),
    }
    return ps.aggregate([dict(one) for _ in range(n)])


def _profile(part, speed, graphed, step_ms, drafter, args, dirty, rows_exact=3):
    a = PART_ARGS[part] | (args or {})
    runs = a["runs"] if isinstance(a["runs"], int) else 3
    fixed = a["fixed"] if isinstance(a["fixed"], list) else [6]
    groups = {}
    for g, v in speed.items():
        vs = v if isinstance(v, list) else _with_mean(v, runs)
        plain_step = statistics.fmean(vs) * SPEC_STEP_S
        ratio = (graphed or {}).get(g)
        groups[g] = {
            "plain_graph": None
            if ratio is None
            else {
                "step_s": ratio * SPEC_STEP_S,
                "rows_exact": 3,
                "feeds": 381,
                "graph_steps": 381,
            },
            "draft_graph_steps": FEEDS if a["draft_graph"] else 0,
            "served": {
                "runs": [
                    {
                        "order": ["plain", "spec"],
                        "plain_tok_s": 1 / (x * SPEC_STEP_S),
                        "spec_tok_s": 1 / SPEC_STEP_S,
                        # whole wall time, prefill included: not the scored one
                        "speedup": 0.9 * x,
                        "plain_step_s": x * SPEC_STEP_S,
                        "spec_step_s": SPEC_STEP_S,
                        "decode_speedup": x,
                        "rows_exact": rows_exact,
                        "rows": 3,
                    }
                    for x in vs
                ],
                "rounds": _rounds(6),
                "start_s": 0.3,
                "requests": 3 * runs,
            },
            "fixed": {
                str(k): {
                    "start_s": 0.1,
                    "tok_s": 60.0,
                    "step_s": plain_step / (1 + k / 8),
                    "rows_exact": 3,
                    "rounds": _rounds(k),
                }
                for k in fixed
            },
            "plain_bracket_step_s": [0.9 * plain_step, 1.1 * plain_step],
            "plain_bracket_tok_s": [30.0, 29.0],
        }
    ms = lambda x: {"median": x, "p10": x, "p90": x, "n": 30}  # noqa: E731
    costs = {
        "context_len": 90,
        "reps": 30,
        "plain_step_ms": ms(34.0),
        "verify_ms": {str(n): ms(34.0 + n) for n in range(1, max(fixed) + 2)},
        "draft_step_ms": ms(step_ms),
        "draft_catchup_ms": {str(n): ms(step_ms + n) for n in range(1, 5)},
    }
    if a["draft_graph"]:
        costs["eager_draft_step_ms"] = ms(EAGER_STEP_MS)
    return {
        "environment": {"git": SHA[:7], "git_dirty": dirty, "gpu": "Tesla T4"},
        "args": {"device": "cuda", "reps": 30, "groups": list(speed)} | a,
        "target_device": "cuda:0",
        "dtype": "torch.float16",
        "costs": costs,
        "drafter": drafter,
        "groups": groups,
    }


def _csv(mhz=(1200, 1500), watts=("40.00", "60.00"), reasons=("0x0", "0x4")):
    rows = [CSV_ROW.format(i, *r) for i, r in enumerate(zip(mhz, watts, reasons))]
    return "\n".join([CSV_HEAD, *rows]) + "\n"


def _write(
    d: pathlib.Path,
    speed=None,
    graphed=None,
    step_ms=None,
    drafter="as written",
    setup=None,
    tests=None,
    rc=None,
    args=None,
    dirty=None,
    drop=(),
    raw=None,
    rows_exact=3,
    plain_counts=None,
):
    """A session out directory as predicted. plain_counts overrides the
    graphed plain decode's counts in part graph ({group: {...}}). speed, args, dirty, rc and
    step_ms are per part ({part: ...}) over the defaults; graphed is part
    graph's {group: speedup against graphed plain}; drop names files to
    remove and raw files to overwrite with text."""
    d.mkdir(parents=True, exist_ok=True)
    w = lambda n, o: (d / n).write_text(json.dumps(o))  # noqa: E731
    w(
        "setup.result.json",
        {"sha": SHA, "dirty": "", "rc_uv": 0, "rc_clone": 0, "rc_checkout": 0}
        | {"rc_sync": 0, "torch": "2.15.0", "triton": "3.9.0", "gpu": "Tesla T4"}
        | (setup or {}),
    )
    w(
        "tests.result.json",
        {"rc": 0, "ok": True, "cuda_skipped": False, "last": "58 passed in 40s"}
        | {"failed": [], "skipped": []}
        | (tests or {}),
    )
    for p in sg.PARTS:
        (d / p).mkdir(exist_ok=True)
        w(f"{p}.result.json", {"rc": (rc or {}).get(p, 0), "minutes": 9.0})
        a = PART_ARGS[p] | (args or {}).get(p, {})
        dr = None
        if a["draft_graph"]:
            dr = {"feeds": FEEDS, "graph_steps": FEEDS}
            if p == "graph" and drafter != "as written":
                dr = drafter
        prof = _profile(
            p,
            SPEED[p] | (speed or {}).get(p, {}),
            GRAPHED | (graphed or {}) if a["plain_graph"] is True else None,
            (STEP_MS | (step_ms or {}))[p],
            dr,
            (args or {}).get(p),
            (dirty or {}).get(p, False),
            rows_exact,
        )
        if p == "graph":
            for g, over in (plain_counts or {}).items():
                prof["groups"][g]["plain_graph"] = (
                    prof["groups"][g]["plain_graph"] | over
                )
        w(f"{p}/{sg.PROFILE_JSON}", prof)
        (d / p / "gpu_samples.csv").write_text(_csv())
    for n in drop:
        (d / n).unlink()
    for n, text in (raw or {}).items():
        (d / n).write_text(text)
    return d


def _sum(tmp_path, ref=REF, **kw):
    return sg.summarize(str(_write(tmp_path / "out", **kw)), ref)


def _hits(s):
    return {k: v["hit"] for k, v in s["items"].items()}


def _false(s):
    return {k for k, v in s["items"]["1"]["checks"].items() if not v}


ALL = {str(i): True for i in range(1, 9)}


# --- a session as predicted -----------------------------------------------


def test_a_session_as_predicted_hits_every_item(tmp_path):
    s = _sum(tmp_path)
    assert _hits(s) == ALL
    assert all(s["items"]["1"]["checks"].values())
    assert len(s["items"]["1"]["checks"]) == 12
    assert s["row"] == {"row": "missed", "code_vs_graphed_plain": 1.1, "target": 1.8}
    assert s["items"]["2"]["draft_step_ms"] == 9.0
    assert s["items"]["3"]["code"] == 1.8
    assert s["items"]["4"]["rewrite"] == 1.5
    assert s["items"]["5"]["prose"] == 1.2
    assert s["items"]["6"]["code"] == {"eager1": 0.87, "eager2": 0.86}
    assert s["items"]["7"]["code_vs_graphed_plain"] == 1.1
    assert s["items"]["8"]["row"] == "missed"
    assert s["ref"] == REF
    json.dumps(s)  # the summary is plain JSON


def _edge(target: str, v) -> dict:
    if target == "step":
        return {"step_ms": {"graph": v}}
    if target == "graphed":
        return {"graphed": {"code": v}}
    # four equal runs, whose mean is the value exactly (no three floats have
    # a mean of 0.95)
    if target in ("code", "rewrite", "prose"):
        return {"speed": {"graph": {target: [v] * 4}}}
    return {"speed": {p: {"code": [v] * 4} for p in target.split("+")}}


def _scored(s: dict, target: str) -> list:
    it = s["items"]
    if target in ("code", "rewrite", "prose"):
        return [it[{"code": "3", "rewrite": "4", "prose": "5"}[target]][target]]
    if target == "step":
        return [it["2"]["draft_step_ms"]]
    if target == "graphed":
        return [it["7"]["code_vs_graphed_plain"]]
    return [it["6"]["code"][p] for p in target.split("+")]


_UNDER = math.nextafter(0.95, 0)


@pytest.mark.parametrize(
    "item, target, v, hit",
    [
        ("2", "step", 6.0, True),
        ("2", "step", 13.0, True),
        ("2", "step", math.nextafter(6.0, 0), False),
        ("2", "step", math.nextafter(13.0, 99), False),
        ("2", "step", 0.0, False),
        ("2", "step", 29.1, False),
        ("3", "code", 1.45, True),
        ("3", "code", 2.2, True),
        ("3", "code", math.nextafter(1.45, 0), False),
        ("3", "code", math.nextafter(2.2, 9), False),
        ("4", "rewrite", 1.25, True),
        ("4", "rewrite", 1.9, True),
        ("4", "rewrite", math.nextafter(1.25, 0), False),
        ("4", "rewrite", math.nextafter(1.9, 9), False),
        ("5", "prose", 1.0, True),
        ("5", "prose", 1.4, True),
        ("5", "prose", math.nextafter(1.0, 0), False),
        ("5", "prose", math.nextafter(1.4, 9), False),
        ("6", "eager1+eager2", _UNDER, True),
        ("6", "eager1+eager2", 0.95, False),
        ("6", "eager1", 0.95, False),
        ("6", "eager2", 0.95, False),
        ("6", "eager1", 1.3, False),
        ("6", "eager2", 1.3, False),
        ("6", "eager1+eager2", 0.1, True),
        ("7", "graphed", 0.8, True),
        ("7", "graphed", 1.3, True),
        ("7", "graphed", math.nextafter(0.8, 0), False),
        ("7", "graphed", math.nextafter(1.3, 9), False),
    ],
)
def test_each_band_edge_is_inclusive(tmp_path, item, target, v, hit):
    s = _sum(tmp_path, **_edge(target, v))
    assert _scored(s, target) == [v] * len(_scored(s, target))  # exactly
    assert _hits(s) == ALL | {item: hit}
    assert s["row"]["row"] == "missed"


def test_the_edges_are_the_docs_numbers():
    assert sg.DRAFT_STEP_MS == (6.0, 13.0)
    assert sg.CODE == (1.45, 2.2)
    assert sg.REWRITE == (1.25, 1.9)
    assert sg.PROSE == (1.0, 1.4)
    assert sg.EAGER_LOSS == 0.95
    assert sg.CODE_GRAPHED == (0.8, 1.3)
    assert sg.TARGET == 1.8


def test_items_3_to_5_read_part_graph_and_item_6_the_eager_parts(tmp_path):
    # the other parts' groups in band or out of it change nothing
    s = _sum(
        tmp_path,
        speed={
            "eager1": {"rewrite": 1.5, "prose": 1.2},
            "eager2": {"rewrite": 0.1, "prose": 9.0},
            "compiled": {"code": 0.5, "rewrite": 0.5, "prose": 0.5},
        },
        step_ms={"eager1": 9.0, "eager2": 50.0, "compiled": 50.0},
    )
    assert _hits(s) == ALL
    # the graphed part's code against eager plain is not item 6's
    s = _sum(tmp_path / "b", speed={"graph": {"code": 2.0}})
    assert s["items"]["6"] == {"hit": True, "code": {"eager1": 0.87, "eager2": 0.86}}


# --- the row ---------------------------------------------------------------


@pytest.mark.parametrize(
    "ratio, row",
    [
        (1.8, "met"),
        (2.5, "met"),
        (math.nextafter(1.8, 0), "missed"),
        (1.799, "missed"),
        (1.1, "missed"),
        (0.5, "missed"),
    ],
)
def test_the_row_is_met_from_1_8x_against_graphed_plain(tmp_path, ratio, row):
    s = _sum(tmp_path, graphed={"code": ratio})
    assert s["items"]["1"]["hit"]
    assert s["row"] == {"row": row, "code_vs_graphed_plain": ratio, "target": 1.8}
    assert s["items"]["8"] == {"hit": row == "missed", "row": row}


def test_the_row_is_scored_against_graphed_plain_not_eager_plain(tmp_path):
    # 2.1x against eager plain, 1.1x against graphed plain: missed
    s = _sum(tmp_path, speed={"graph": {"code": 2.1}})
    assert s["row"]["row"] == "missed" and s["items"]["3"]["hit"]
    # 1.5x against eager plain, 1.9x against graphed plain: met
    s = _sum(tmp_path / "b", speed={"graph": {"code": 1.5}}, graphed={"code": 1.9})
    assert s["row"]["row"] == "met" and s["items"]["3"]["hit"]
    assert not s["items"]["7"]["hit"] and not s["items"]["8"]["hit"]


@pytest.mark.parametrize("ratio", [1.1, 1.8, 2.5])
def test_the_row_is_not_called_when_item_1_fails(tmp_path, ratio):
    s = _sum(tmp_path, graphed={"code": ratio}, setup={"dirty": " M x.py"})
    assert not s["items"]["1"]["hit"]
    assert s["row"]["row"] == "not called"
    assert s["row"]["code_vs_graphed_plain"] == ratio
    assert s["items"]["8"] == {"hit": False, "row": "not called"}


def test_no_graphed_plain_is_not_called(tmp_path):
    d = _write(tmp_path / "out")
    p = d / "graph" / sg.PROFILE_JSON
    prof = json.loads(p.read_text())
    prof["groups"]["code"]["plain_graph"] = None
    p.write_text(json.dumps(prof))
    s = sg.summarize(str(d), REF)
    assert _false(s) == {"plain_steps"}
    assert s["row"]["row"] == "not called" and not s["items"]["7"]["hit"]
    assert _hits(s) == ALL | {"1": False, "7": False, "8": False}


# --- item 1, one check at a time --------------------------------------------

_G, _E1, _E2 = "graph", "eager1", "eager2"
_GONE = {"file", "git_clean", "as_written"}


@pytest.mark.parametrize(
    "kw, false",
    [
        ({"setup": {"sha": "f" * 40}}, {"sha"}),
        ({"setup": {"sha": None}}, {"sha"}),
        ({"setup": {"sha": SHA[1:]}}, {"sha"}),
        ({"setup": {"dirty": " M server/spec_draft.py"}}, {"clean"}),
        ({"setup": {"dirty": None}}, {"clean"}),
        ({"setup": {"rc_uv": 1}}, {"setup_rc"}),
        ({"setup": {"rc_clone": 128}}, {"setup_rc"}),
        ({"setup": {"rc_checkout": 1}}, {"setup_rc"}),
        ({"setup": {"rc_sync": 124}}, {"setup_rc"}),
        ({"setup": {"rc_sync": None}}, {"setup_rc"}),
        ({"setup": {"rc_sync": False}}, {"setup_rc"}),
        ({"drop": ["setup.result.json"]}, {"sha", "clean", "setup_rc"}),
        ({"tests": {"ok": False}}, {"tests"}),
        ({"tests": {"ok": 1}}, {"tests"}),
        ({"tests": {"rc": 1}}, {"tests"}),
        ({"tests": {"rc": None}}, {"tests"}),
        ({"drop": ["tests.result.json"]}, {"tests", "cuda_test"}),
        ({"tests": {"cuda_skipped": True}}, {"cuda_test"}),
        ({"tests": {"cuda_skipped": None}}, {"cuda_test"}),
        ({"tests": {"cuda_skipped": 0}}, {"cuda_test"}),
        (
            {
                "tests": {
                    "skipped": [
                        "SKIPPED [1] tests/test_spec_draft_graph.py:181: needs CUDA"
                    ]
                }
            },
            {"cuda_test"},
        ),
        ({"rc": {_E1: 1}}, {"rc"}),
        ({"rc": {_G: 124}}, {"rc"}),
        ({"rc": {_E2: 137}}, {"rc"}),
        ({"rc": {_G: None}}, {"rc"}),
        ({"rc": {_G: False}}, {"rc"}),
        ({"rc": {_G: "raised: x"}}, {"rc"}),
        ({"drop": ["eager1.result.json"]}, {"rc"}),
        ({"drop": ["graph.result.json"]}, {"rc"}),
        ({"drop": ["eager2.result.json"]}, {"rc"}),
        ({"drop": [f"eager1/{sg.PROFILE_JSON}"]}, _GONE),
        ({"drop": [f"eager2/{sg.PROFILE_JSON}"]}, _GONE),
        (
            {"drop": [f"graph/{sg.PROFILE_JSON}"]},
            _GONE | {"feeds", "graph_steps", "plain_steps"},
        ),
        ({"plain_counts": {"code": {"graph_steps": 380}}}, {"plain_steps"}),
        ({"plain_counts": {"prose": {"graph_steps": 0}}}, {"plain_steps"}),
        ({"plain_counts": {"rewrite": {"graph_steps": 382}}}, {"plain_steps"}),
        ({"plain_counts": {"code": {"feeds": 0, "graph_steps": 0}}}, {"plain_steps"}),
        ({"plain_counts": {"code": {"feeds": None}}}, {"plain_steps"}),
        ({"plain_counts": {"code": {"graph_steps": 381.0}}}, {"plain_steps"}),
        (
            {"plain_counts": {"code": {"feeds": True, "graph_steps": True}}},
            {"plain_steps"},
        ),
        ({"raw": {f"eager2/{sg.PROFILE_JSON}": "{not json"}}, _GONE),
        ({"raw": {f"eager2/{sg.PROFILE_JSON}": "[1, 2]"}}, _GONE),
        ({"dirty": {_E1: True}}, {"git_clean"}),
        ({"dirty": {_G: True}}, {"git_clean"}),
        ({"dirty": {_E2: True}}, {"git_clean"}),
        ({"dirty": {_G: None}}, {"git_clean"}),
        ({"drafter": {"feeds": 0, "graph_steps": 0}}, {"feeds"}),
        ({"drafter": {"feeds": FEEDS, "graph_steps": FEEDS - 1}}, {"graph_steps"}),
        ({"drafter": {"feeds": FEEDS, "graph_steps": FEEDS + 1}}, {"graph_steps"}),
        ({"drafter": {"feeds": FEEDS, "graph_steps": 0}}, {"graph_steps"}),
        ({"drafter": {"feeds": FEEDS}}, {"feeds", "graph_steps"}),
        ({"drafter": {"feeds": -1, "graph_steps": -1}}, {"feeds"}),
        ({"drafter": {"feeds": 1.5, "graph_steps": 1.5}}, {"feeds", "graph_steps"}),
        ({"drafter": None}, {"feeds", "graph_steps"}),
        ({"drafter": "all"}, {"feeds", "graph_steps"}),
        # a part run without the graph has no drafter counts either
        (
            {"args": {_G: {"draft_graph": False}}},
            {"as_written", "feeds", "graph_steps"},
        ),
        ({"args": {_G: {"plain_graph": False}}}, {"as_written", "plain_steps"}),
        ({"args": {_G: {"draft_compile": True}}}, {"as_written"}),
        ({"args": {_G: {"runs": 3}}}, {"as_written"}),
        ({"args": {_G: {"runs": "5"}}}, {"as_written"}),
        ({"args": {_G: {"runs": 5.0}}}, {"as_written"}),
        ({"args": {_G: {"plain_graph": 1}}}, {"as_written", "plain_steps"}),
        ({"args": {_G: {"draft_compile": 0}}}, {"as_written"}),
        ({"args": {_E1: {"plain_graph": 0}}}, {"as_written"}),
        ({"args": {_E2: {"k": 6.0}}}, {"as_written"}),
        ({"args": {_G: {"fixed": [6]}}}, {"as_written"}),
        ({"args": {_G: {"fixed": [1, 2, 3, 4, 6, 8]}}}, {"as_written"}),
        ({"args": {_G: {"fixed": "1,2,3,4,6,8,12"}}}, {"as_written"}),
        ({"args": {_G: {"k": 4}}}, {"as_written"}),
        ({"args": {_G: {"max_tokens": 64}}}, {"as_written"}),
        ({"args": {_G: {"target": "Qwen/Qwen2.5-3B-Instruct"}}}, {"as_written"}),
        ({"args": {_G: {"draft": "Qwen/Qwen2.5-1.5B-Instruct"}}}, {"as_written"}),
        ({"args": {_E1: {"draft_graph": True}}}, {"as_written"}),
        ({"args": {_E2: {"draft_graph": True}}}, {"as_written"}),
        ({"args": {_E1: {"plain_graph": True}}}, {"as_written"}),
        ({"args": {_E1: {"runs": 5}}}, {"as_written"}),
        ({"args": {_E2: {"runs": 1}}}, {"as_written"}),
        ({"args": {_E1: {"fixed": [1, 2, 3, 4, 6, 8, 12]}}}, {"as_written"}),
        ({"args": {_E2: {"fixed": [4]}}}, {"as_written"}),
        ({"args": {_E2: {"k": 8}}}, {"as_written"}),
        ({"args": {_E1: {"max_tokens": 32}}}, {"as_written"}),
        ({"args": {_E1: {"draft": "Qwen/Qwen2.5-1.5B-Instruct"}}}, {"as_written"}),
    ],
)
def test_each_check_of_item_1_fails_alone_and_is_not_called(tmp_path, kw, false):
    s = _sum(tmp_path, **kw)
    assert _false(s) == false
    assert not s["items"]["1"]["hit"]
    assert s["row"]["row"] == "not called"
    assert s["items"]["8"] == {"hit": False, "row": "not called"}


@pytest.mark.parametrize(
    "ref, hit",
    [
        (REF, True),
        (SHA, True),
        (SHA[:7], True),
        ("", False),
        ("123456789abc", False),
        (SHA + "c", False),
        (REF.upper().replace("0123456789", "0123456789"), False),
    ],
)
def test_the_ref_must_prefix_the_setup_sha(tmp_path, ref, hit):
    s = _sum(tmp_path, ref=ref)
    assert s["items"]["1"]["checks"]["sha"] is hit
    assert _false(s) == (set() if hit else {"sha"})
    assert s["row"]["row"] == ("missed" if hit else "not called")


def test_items_2_to_7_are_scored_whatever_item_1(tmp_path):
    s = _sum(tmp_path, tests={"ok": False}, speed={"graph": {"prose": 0.9}})
    assert _hits(s) == ALL | {"1": False, "5": False, "8": False}


def test_the_drafter_counts_are_part_graphs(tmp_path):
    # the compiled part falling out of its graph is reported, not scored
    d = _write(tmp_path / "out")
    p = d / "compiled" / sg.PROFILE_JSON
    prof = json.loads(p.read_text())
    prof["drafter"] = {"feeds": 10, "graph_steps": 3}
    p.write_text(json.dumps(prof))
    s = sg.summarize(str(d), REF)
    assert _hits(s) == ALL
    assert s["report"]["parts"]["compiled"]["drafter"] == {
        "feeds": 10,
        "graph_steps": 3,
    }


# --- partial and broken sessions --------------------------------------------

NONE = {str(i): False for i in range(1, 9)}


def _not_called(s):
    assert _hits(s) == NONE
    assert s["row"]["row"] == "not called"
    json.dumps(s)


def test_an_empty_or_missing_directory_is_not_called(tmp_path):
    _not_called(sg.summarize(str(tmp_path / "nowhere"), REF))
    (tmp_path / "empty").mkdir()
    s = sg.summarize(str(tmp_path / "empty"), REF)
    _not_called(s)
    assert s["session"]["tests"] is None
    assert s["report"]["parts"]["graph"]["status"] == "failed"
    assert s["report"]["parts"]["graph"]["gpu"] == {"n": 0}
    _not_called(sg.summarize(tmp_path / "empty", ""))  # a path, no ref


BROKEN = [
    "",
    "{not json",
    "null",
    "[]",
    "3",
    '"text"',
    "{}",
    '{"groups": [], "costs": [], "args": [], "environment": [], "drafter": []}',
    '{"groups": {"code": []}, "costs": {"draft_step_ms": []}}',
    '{"groups": {"code": {"served": [], "plain_graph": [], "fixed": []}}}',
    '{"groups": {"code": {"served": {"runs": 3}, "plain_graph": {"step_s": "x"}}}}',
    '{"groups": {"code": {"served": {"runs": [3, null, "x", {}]}, "fixed": {"6": 1}}}}',
    '{"groups": {"code": {"served": {"runs": [{"decode_speedup": "1.8"}]}}}}',
    '{"groups": {"code": {"served": {"runs": []}, "plain_graph": {"step_s": 0}}}}',
    '{"groups": {"code": {"plain_bracket_step_s": ["a"], "fixed": {"6": {}}}}}',
    '{"costs": {"draft_step_ms": {"median": true}}, "drafter": {"feeds": true}}',
    '{"costs": {"draft_step_ms": {"median": NaN}}, "groups": {"code": 1}}',
    "\x00\xff binary",
]


@pytest.mark.parametrize("text", BROKEN)
def test_broken_files_everywhere_do_not_raise(tmp_path, text):
    d = tmp_path / "out"
    d.mkdir()
    for p in sg.PARTS:
        (d / p).mkdir()
        (d / f"{p}.result.json").write_text(text, errors="surrogateescape")
        (d / p / sg.PROFILE_JSON).write_text(text, errors="surrogateescape")
        (d / p / "gpu_samples.csv").write_text(text, errors="surrogateescape")
    (d / "setup.result.json").write_text(text, errors="surrogateescape")
    (d / "tests.result.json").write_text(text, errors="surrogateescape")
    _not_called(sg.summarize(str(d), REF))


@pytest.mark.parametrize("text", BROKEN)
@pytest.mark.parametrize(
    "name, lost",
    [
        (f"graph/{sg.PROFILE_JSON}", {"1", "2", "3", "4", "5", "7", "8"}),
        (f"eager1/{sg.PROFILE_JSON}", {"1", "6", "8"}),
        (f"eager2/{sg.PROFILE_JSON}", {"1", "6", "8"}),
        ("setup.result.json", {"1", "8"}),
        ("tests.result.json", {"1", "8"}),
        ("graph.result.json", {"1", "8"}),
    ],
)
def test_one_broken_file_fails_its_items_only(tmp_path, name, lost, text):
    s = _sum(tmp_path, raw={name: text})
    assert _hits(s) == ALL | dict.fromkeys(lost, False)
    assert s["row"]["row"] == "not called"
    json.dumps(s)


def test_a_file_where_a_directory_should_be_does_not_raise(tmp_path):
    d = tmp_path / "out"
    d.mkdir()
    for p in sg.PARTS:
        (d / p).write_text("not a directory")
        (d / f"{p}.result.json").mkdir()
    (d / "setup.result.json").mkdir()
    _not_called(sg.summarize(str(d), REF))


def test_a_run_without_its_number_fails_the_item_not_the_mean(tmp_path):
    # one served run of five lacks decode_speedup: no mean of the other four
    d = _write(tmp_path / "out")
    p = d / "graph" / sg.PROFILE_JSON
    prof = json.loads(p.read_text())
    del prof["groups"]["code"]["served"]["runs"][2]["decode_speedup"]
    del prof["groups"]["rewrite"]["served"]["runs"][0]["spec_step_s"]
    prof["groups"]["prose"]["served"]["runs"][4]["decode_speedup"] = None
    p.write_text(json.dumps(prof))
    s = sg.summarize(str(d), REF)
    assert _hits(s) == ALL | {"3": False, "5": False}
    assert s["items"]["3"]["code"] is None and s["items"]["5"]["prose"] is None
    g = s["report"]["parts"]["graph"]["groups"]
    assert g["code"]["vs_eager_plain"] == {"mean": None, "min": None, "max": None}
    assert g["rewrite"]["vs_graphed_plain"] is None
    assert g["rewrite"]["vs_eager_plain"]["mean"] == 1.5


# --- the compiled part is reported, never scored ----------------------------


@pytest.mark.parametrize(
    "kw",
    [
        {"rc": {"compiled": 1}},
        {"rc": {"compiled": 124}},
        {"rc": {"compiled": "raised: RuntimeError('x')"}},
        {"drop": ["compiled.result.json"]},
        {"drop": [f"compiled/{sg.PROFILE_JSON}"]},
        {"drop": [f"compiled/{sg.PROFILE_JSON}"], "rc": {"compiled": 1}},
        {"raw": {f"compiled/{sg.PROFILE_JSON}": "{cut"}},
        {"dirty": {"compiled": True}},
        {"args": {"compiled": {"runs": 1, "draft_graph": False}}},
        {"speed": {"compiled": {"code": 0.1}}, "step_ms": {"compiled": 99.0}},
    ],
)
def test_the_compiled_part_failing_changes_no_item_and_no_row(tmp_path, kw):
    want = _sum(tmp_path / "a")
    s = _sum(tmp_path / "b", **kw)
    assert s["items"] == want["items"] and _hits(s) == ALL
    assert s["row"] == want["row"] and s["row"]["row"] == "missed"
    c = s["report"]["parts"]["compiled"]
    failed = "rc" in kw or "drop" in kw or "raw" in kw
    assert c["status"] == ("failed" if failed else "ok")
    for p in sg.SCORED_PARTS:
        assert s["report"]["parts"][p] == want["report"]["parts"][p]


def test_the_compiled_part_missing_altogether(tmp_path):
    d = _write(tmp_path / "out")
    for f in (d / "compiled").iterdir():
        f.unlink()
    (d / "compiled").rmdir()
    (d / "compiled.result.json").unlink()
    s = sg.summarize(str(d), REF)
    assert _hits(s) == ALL and s["row"]["row"] == "missed"
    c = s["report"]["parts"]["compiled"]
    assert c["rc"] is None and c["status"] == "failed" and c["gpu"] == {"n": 0}
    assert c["groups"]["code"]["vs_eager_plain"]["mean"] is None


# --- the two baselines, by hand ---------------------------------------------


def _by_hand() -> dict:
    runs = [
        # plain_step_s over spec_step_s is not decode_speedup here, and
        # speedup (prefill included) is something else again
        {"decode_speedup": 1.5, "spec_step_s": 0.02, "plain_step_s": 0.09}
        | {"speedup": 7.0, "rows_exact": 3, "rows": 3},
        {"decode_speedup": 1.6, "spec_step_s": 0.025, "plain_step_s": 0.09}
        | {"speedup": 8.0, "rows_exact": 2, "rows": 3},
        {"decode_speedup": 2.0, "spec_step_s": 0.045, "plain_step_s": 0.09}
        | {"speedup": 9.0, "rows_exact": 3, "rows": 3},
    ]
    return {
        "groups": {
            "code": {
                "served": {"runs": runs},
                "plain_graph": {"step_s": 0.033, "rows_exact": 3},
                "plain_bracket_step_s": [0.05, 0.07],
                "fixed": {"2": {"step_s": 0.03, "rows_exact": 3}},
            }
        }
    }


def test_against_eager_plain_is_the_mean_decode_speedup():
    # (1.5 + 1.6 + 2.0) / 3: the mean, not the median (1.6)
    assert sg.vs_eager_plain(_by_hand(), "code") == pytest.approx(1.7, abs=1e-12)
    assert sg.vs_eager_plain(_by_hand(), "prose") is None
    assert sg.vs_eager_plain(None, "code") is None


def test_against_graphed_plain_is_its_step_over_the_mean_speculative_step():
    # 0.033 / ((0.02 + 0.025 + 0.045) / 3) = 0.033 / 0.03 (the median is 0.025)
    assert sg.vs_graphed_plain(_by_hand(), "code") == pytest.approx(1.1, abs=1e-12)
    # (not the mean of the per-run ratios: (1.65 + 1.32 + 0.733) / 3 = 1.23)
    d = _by_hand()
    d["groups"]["code"]["plain_graph"] = None
    assert sg.vs_graphed_plain(d, "code") is None
    d["groups"]["code"]["plain_graph"] = {"step_s": 0.0}
    assert sg.vs_graphed_plain(d, "code") is None
    assert sg.vs_graphed_plain(None, "code") is None


def test_the_group_report_by_hand():
    r = sg._group_report(_by_hand(), "code", {})
    assert r["vs_eager_plain"]["mean"] == pytest.approx(1.7)
    assert (r["vs_eager_plain"]["min"], r["vs_eager_plain"]["max"]) == (1.5, 2.0)
    assert r["rows_exact_min"] == 2 and r["rows"] == 3
    assert r["vs_graphed_plain"] == pytest.approx(1.1)
    assert r["graphed_plain_tok_s"] == pytest.approx(1 / 0.033)
    assert r["graphed_plain_rows_exact"] == 3
    assert r["graphed_plain_feeds"] is None
    # the eager plain runs either side: (0.05 + 0.07) / 2 over 0.03
    assert r["fixed"] == {"2": {"speedup": pytest.approx(2.0), "rows_exact": 3}}
    assert r["tokens_per_round"] is None and r["ms_per_round"] is None


# --- the unscored report ----------------------------------------------------


def test_the_report_on_a_session_as_predicted(tmp_path):
    s = _sum(tmp_path, rows_exact=2)
    parts = s["report"]["parts"]
    assert list(parts) == ["eager1", "graph", "eager2", "compiled"]
    g = parts["graph"]
    assert g["rc"] == 0 and g["status"] == "ok" and g["git"] == SHA[:7]
    assert g["drafter"] == {"feeds": FEEDS, "graph_steps": FEEDS}
    assert g["draft_step_ms"] == 9.0 and g["eager_draft_step_ms"] == EAGER_STEP_MS
    assert g["gpu"] == {
        "n": 2,
        "sm_mhz_mean": 1350.0,
        "sm_mhz_min": 1200.0,
        "sm_mhz_max": 1500.0,
        "power_w_mean": 50.0,
        "throttle_reasons": ["0x0", "0x4"],
    }
    assert list(g["groups"]) == list(sg.GROUPS)
    code = g["groups"]["code"]
    assert code["vs_eager_plain"] == {"mean": 1.8, "min": 1.8, "max": 1.8}
    assert code["vs_graphed_plain"] == 1.1
    assert code["graphed_plain_tok_s"] == pytest.approx(64 / 1.1)
    assert code["graphed_plain_rows_exact"] == 3 and code["rows_exact_min"] == 2
    assert code["graphed_plain_feeds"] == code["graphed_plain_graph_steps"] == 381
    assert g["groups"]["prose"]["vs_graphed_plain"] == 0.8
    # ten rounds of 6 drafted, 4 accepted: 5 tokens a round, 60 + 40 + 5 ms
    assert code["tokens_per_round"] == 5.0
    assert code["ms_per_round"] == pytest.approx(
        {"draft": 60, "verify": 40, "other": 5}
    )
    # a fixed length k took 1 / (1 + k / 8) of a plain step
    assert list(code["fixed"]) == ["1", "2", "3", "4", "6", "8", "12"]
    assert code["fixed"]["8"] == {"speedup": pytest.approx(2.0), "rows_exact": 3}
    assert code["fixed"]["12"]["speedup"] == pytest.approx(2.5)
    e = parts["eager1"]
    assert e["drafter"] is None and e["eager_draft_step_ms"] is None
    assert e["draft_step_ms"] == 29.1
    assert e["groups"]["code"]["vs_eager_plain"]["mean"] == 0.87
    assert e["groups"]["code"]["vs_graphed_plain"] is None
    assert e["groups"]["code"]["graphed_plain_tok_s"] is None
    assert list(e["groups"]["code"]["fixed"]) == ["6"]
    assert e["groups"]["code"]["tokens_per_round"] == 5.0
    c = parts["compiled"]
    assert c["rc"] == 0 and c["status"] == "ok" and c["draft_step_ms"] == 7.5
    assert c["groups"]["rewrite"]["vs_eager_plain"]["mean"] == 1.55
    # the session keeps what the checks read, not the profiles
    assert s["session"]["parts"]["graph"]["args"] == sg.ARGS["graph"]
    assert "profile" not in s["session"]["parts"]["graph"]
    assert s["session"]["setup"]["sha"] == SHA


def test_the_accounting_is_the_profile_summarys(tmp_path):
    d = _write(tmp_path / "out")
    want = ps.summarize(str(d / "graph"))["groups"]["rewrite"]["served"]["accounting"]
    got = sg.summarize(str(d), REF)["report"]["parts"]["graph"]["groups"]["rewrite"]
    assert got["tokens_per_round"] == want["tokens_per_round"]
    assert got["ms_per_round"] == want["ms"]


def test_a_profile_the_summary_cannot_read_still_reports_the_rest(tmp_path):
    d = _write(tmp_path / "out")
    p = d / "graph" / sg.PROFILE_JSON
    prof = json.loads(p.read_text())
    del prof["costs"]["verify_ms"]
    p.write_text(json.dumps(prof))
    with pytest.raises(KeyError):
        ps.summarize(str(d / "graph"))
    s = sg.summarize(str(d), REF)
    assert _hits(s) == ALL
    code = s["report"]["parts"]["graph"]["groups"]["code"]
    assert code["tokens_per_round"] is None and code["ms_per_round"] is None
    assert code["vs_eager_plain"]["mean"] == 1.8


def test_the_cli_writes_the_summary(tmp_path, capsys):
    d = _write(tmp_path / "out")
    out = tmp_path / "summary.json"
    assert sg.main([str(d), "--ref", REF, "--out", str(out)]) == 0
    line = json.loads(capsys.readouterr().out)
    assert line == {"items": ALL, "row": "missed", "code_vs_graphed_plain": 1.1}
    assert json.loads(out.read_text()) == json.loads(
        json.dumps(sg.summarize(str(d), REF))
    )
    assert sg.main([str(tmp_path / "nowhere"), "--ref", REF]) == 0
    assert json.loads(capsys.readouterr().out)["row"] == "not called"
    with pytest.raises(SystemExit):
        sg.main([str(d)])  # the ref is required


def test_the_scorer_imports_nothing_from_scripts():
    tree = ast.parse(pathlib.Path(sg.__file__).read_text())
    mods = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            mods.append(node.module or "")
    assert not [m for m in mods if m.split(".")[0] == "scripts"]
    assert "bench.spec_draft_profile_summary" in mods
    assert "importlib" not in mods and "sys" not in mods


# --- the doc -----------------------------------------------------------------


def test_the_pushed_prediction_is_a_prefix():
    pushed = subprocess.run(
        ["git", "show", f"{PUSHED}:docs/spec_graph_t4.md"],
        cwd=ROOT,
        capture_output=True,
    )
    if pushed.returncode:
        pytest.skip("shallow checkout")
    assert len(pushed.stdout) == PREDICTION_BYTES
    assert DOC.read_bytes().startswith(pushed.stdout)


def _doc() -> str:
    raw = DOC.read_bytes()
    return raw[:PREDICTION_BYTES].decode()


def _rows() -> list[tuple[str, str]]:
    return re.findall(r"^\| (\d) +\| (.*?) +\|$", _doc(), re.M)


def test_the_docs_table_has_the_scorers_items():
    rows = _rows()
    assert [n for n, _ in rows] == [str(i) for i in range(1, 9)]
    s = sg.summarize(str(ROOT / "nowhere"), REF)
    assert list(s["items"]) == [n for n, _ in rows]


def test_the_doc_states_the_scorers_bands():
    rows = dict(_rows())
    x = lambda b: f"{b[0]}x to {b[1]}x"  # noqa: E731
    assert "(`graph_steps` equals `feeds`)" in rows["1"]
    assert "clean tree" in rows["1"] and "the tests pass" in rows["1"]
    assert "parts 3 to 5 return 0" in rows["1"]
    assert "the tests pass with the CUDA test run" in rows["1"]
    assert "of the graphed draft model and of the graphed plain decode" in rows["1"]
    lo, hi = sg.DRAFT_STEP_MS
    assert "step through the graph, the median of 30 timed forwards" in rows["2"]
    assert f"as in the profile: {lo:g} to {hi:g} ms" in rows["2"]
    assert rows["3"] == "code, against eager plain: " + x(sg.CODE)
    assert rows["4"] == "structured rewrites, against eager plain: " + x(sg.REWRITE)
    assert rows["5"] == "open prose, against eager plain: " + x(sg.PROSE)
    assert "on code in both eager parts" in rows["6"]
    assert f"under {sg.EAGER_LOSS}x in each" in rows["6"]
    assert rows["7"] == "code, against graphed plain: " + x(sg.CODE_GRAPHED)
    assert rows["8"] == "the row: missed"
    flat = " ".join(_doc().split())
    assert "Bands are inclusive." in flat
    assert "Figures are means over the part's served runs" in flat
    assert (
        "**met**: item 1 holds and the code speedup against graphed plain in "
        f"part 4 is {sg.TARGET}x or more" in flat
    )
    assert f"**missed**: item 1 holds and it is under {sg.TARGET}x" in flat
    assert "**not called**: item 1 fails" in flat
    assert "seconds per token after the first" in flat
    assert "The roadmap row is scored against graphed plain" in flat


def test_the_doc_writes_the_session_the_scorer_checks():
    flat = " ".join(_doc().split())
    a, e = sg.ARGS["graph"], sg.ARGS["eager1"]
    assert sg.ARGS["eager2"] == e
    assert (
        f"with {a['target'].split('/')[1]} drafted by {a['draft'].split('/')[1]}"
        in flat
    )
    assert (
        f"{a['max_tokens']} tokens, the served policy's longest draft {a['k']}" in flat
    )
    assert (
        f"3. eager1: the eager drafter, {e['runs']} served runs, fixed length" in flat
    )
    assert f"fixed length {e['fixed'][0]} only" in flat and len(e["fixed"]) == 1
    lengths = ", ".join(map(str, a["fixed"][:-1])) + f" and {a['fixed'][-1]}"
    assert (
        f"4. graph: `--draft-graph --plain-graph`, {a['runs']} served runs, "
        f"fixed lengths {lengths}." in flat
    )
    assert "5. eager2: as eager1." in flat
    assert "6. compiled: `--draft-graph --draft-compile`, 3 served runs, fixed" in flat
    assert "Reported, not scored; its failure does not void the session." in flat
    assert "(`scripts/kaggle_spec_graph.py`)" in flat
    assert "`scripts/spec_draft_profile.py`" in flat
    assert "If any fails, the session stops." in flat
    assert SCRIPT.exists() and RUNNER.exists()


# --- the Kaggle script, read and driven, never run ---------------------------


def _load(path: pathlib.Path, text: str | None = None):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    if text is None:
        spec.loader.exec_module(mod)  # main() is behind __name__ == "__main__"
    else:
        exec(compile(text, str(path), "exec"), mod.__dict__)  # noqa: S102
    return mod


@pytest.fixture()
def kg(monkeypatch):
    monkeypatch.delenv("NANOSERVE_SG_MODE", raising=False)
    monkeypatch.delenv("NANOSERVE_SHA", raising=False)
    return _load(SCRIPT)


@pytest.fixture(scope="module")
def sp():
    return _load(RUNNER)


def _argv(cmd: str) -> list[str]:
    head = ".venv/bin/python scripts/spec_draft_profile.py "
    assert cmd.startswith(head)
    return cmd[len(head) :].split()


def test_the_parts_are_the_docs_in_the_docs_order(kg):
    assert list(kg.PARTS) == ["eager1", "graph", "eager2", "compiled"]
    assert tuple(kg.PARTS) == sg.PARTS
    assert kg.PARTS["eager1"] == kg.PARTS["eager2"] == "--runs 3 --fixed 6"
    assert kg.PARTS["graph"] == (
        "--draft-graph --plain-graph --runs 5 --fixed 1,2,3,4,6,8,12"
    )
    assert kg.PARTS["compiled"] == "--draft-graph --draft-compile --runs 3 --fixed 6"
    flat = " ".join(_doc().split())
    order = [flat.index(f" {i + 3}. {p}: ") for i, p in enumerate(kg.PARTS)]
    assert order == sorted(order)


@pytest.mark.parametrize("part", ["eager1", "graph", "eager2", "compiled"])
def test_each_parts_command_line(kg, sp, part):
    cmd = kg.part_cmd(part)
    argv = _argv(cmd)
    common = (
        "--device cuda --target Qwen/Qwen2.5-1.5B-Instruct "
        "--draft Qwen/Qwen2.5-0.5B-Instruct --max-tokens 128 --k 6 --reps 30"
    )
    assert " ".join(argv[:12]) == common
    assert argv[-2:] == ["--out", f"/kaggle/working/out/{part}"]
    flags = {x for x in argv if x.startswith("--")}
    extra = {
        "eager1": set(),
        "eager2": set(),
        "graph": {"--draft-graph", "--plain-graph"},
        "compiled": {"--draft-graph", "--draft-compile"},
    }[part]
    assert flags == extra | {
        "--device",
        "--target",
        "--draft",
        "--max-tokens",
        "--k",
        "--reps",
        "--runs",
        "--fixed",
        "--out",
    }
    assert [argv.count(f) for f in flags] == [1] * len(flags)  # no flag twice
    if part.startswith("eager"):
        assert "--draft-graph" not in cmd and "graph" not in cmd.replace(kg.OUT, "")
    # the runner's own parser takes it, and reads what the scorer checks
    a = sp.parse_args(argv)
    got = vars(a) | {"fixed": sorted({int(k) for k in a.fixed.split(",")})}
    assert {k: got[k] for k in PART_ARGS[part]} == PART_ARGS[part]
    assert (a.device, a.reps, a.groups) == ("cuda", 30, None)
    assert a.out == f"{kg.OUT}/{part}"
    want = {"eager1": (3, "6"), "eager2": (3, "6"), "compiled": (3, "6")}
    assert (a.runs, a.fixed) == want.get(part, (5, "1,2,3,4,6,8,12"))


def test_the_runner_writes_the_file_and_keys_the_scorer_reads(sp):
    src = RUNNER.read_text()
    assert f'(out / "{sg.PROFILE_JSON}").write_text(' in src
    for key in (
        '"drafter": {"feeds": gd.feeds, "graph_steps": gd.graph_steps}',
        '"decode_speedup": got["plain"]["step_s"] / got["spec"]["step_s"]',
        '"spec_step_s": got["spec"]["step_s"]',
        '"plain_graph": graphed,',
        '"step_s": gp["step_s"],',
        'costs["eager_draft_step_ms"] = costs["draft_step_ms"]',
        '"draft_step_ms": stat(many(1)),',
        '"plain_bracket_step_s": [ref["step_s"], after["step_s"]],',
        'args = {**vars(a), "fixed": fixed, "groups": groups}',
    ):
        assert key in src, key
    # the graphed plain decode's step_s is seconds per token after the first
    assert '"step_s": decode_s / toks' in src
    from bench.spec_draft_study import PROMPTS

    assert tuple(PROMPTS) == sg.GROUPS


def test_the_summary_follows_each_part(kg):
    for part in kg.PARTS:
        assert kg.summary_cmd(part) == (
            ".venv/bin/python -m bench.spec_draft_profile_summary "
            f"/kaggle/working/out/{part} --out /kaggle/working/out/{part}/summary.json"
        )


def test_the_scripts_constants(kg):
    assert kg.TESTS == (
        ".venv/bin/python -m pytest -q -rs tests/test_spec_draft_graph.py "
        "tests/test_spec_draft_profile.py"
    )
    for f in kg.TESTS.split()[-2:]:
        assert (ROOT / f).exists() and f"`{f}`" in " ".join(_doc().split())
    assert kg.CAPS_S == {
        "tests": 10 * 60,
        "eager1": 13 * 60,
        "graph": 24 * 60,
        "eager2": 10 * 60,
        "compiled": 8 * 60,
        "summary": 300,
    }
    # the doc's cap, 1.2 GPU-hours, with five minutes for setup and bundling
    assert sum(v for k, v in kg.CAPS_S.items() if k != "summary") + 300 <= 1.2 * 3600
    assert kg.BUNDLE == "/kaggle/working/nanoserve_spec_graph_t4.tar.gz"
    assert kg.OUT == "/kaggle/working/out" and kg.MODES == ("full", "smoke")
    assert kg.CUDA_TEST == sg.CUDA_TEST == "test_spec_draft_graph"
    assert (ROOT / "tests" / f"{kg.CUDA_TEST}.py").exists()
    # the first card only: the kernel has two, and the models are on cuda:0
    assert kg.GPU_QUERY.split()[:3] == ["nvidia-smi", "-i", "0"]
    assert "clocks.sm,power.draw" in kg.GPU_QUERY and "-lms 500" in kg.GPU_QUERY
    lines = SCRIPT.read_text().splitlines()
    assert 'SHA = os.environ.get("NANOSERVE_SHA", "__SHA__")' in lines
    assert 'MODE = os.environ.get("NANOSERVE_SG_MODE", "__MODE__")' in lines


@pytest.mark.parametrize(
    "env, placeholder, mode",
    [
        (None, None, "full"),  # the placeholder left as it is
        (None, "smoke", "smoke"),
        (None, "full", "full"),
        ("smoke", None, "smoke"),
        ("full", "smoke", "full"),
        ("smoke", "full", "smoke"),
    ],
)
def test_the_mode_is_the_variable_or_the_replaced_placeholder(
    monkeypatch, env, placeholder, mode
):
    src = SCRIPT.read_text()
    assert src.count("__MODE__") == 1 and src.count("__SHA__") == 1
    monkeypatch.delenv("NANOSERVE_SG_MODE", raising=False)
    if env is not None:
        monkeypatch.setenv("NANOSERVE_SG_MODE", env)
    if placeholder is not None:  # as the push replaces it, everywhere
        src = src.replace("__MODE__", placeholder)
    assert _load(SCRIPT, src).MODE == mode


LAST = "58 passed, 18 warnings in 40.12s"


@pytest.mark.parametrize(
    "rc, lines, ok, cuda_skipped",
    [
        (0, ["....", LAST], True, False),
        (0, [], False, False),
        (1, ["....", LAST], False, False),
        (124, ["...."], False, False),
        (0, ["57 passed, 1 failed in 40s"], False, False),
        (0, ["57 passed, 2 errors in 40s"], False, False),
        (0, ["no tests ran in 0.1s"], False, False),
        # the CUDA test skipped: not ok, whatever else passed
        (
            0,
            [
                "SKIPPED [1] tests/test_spec_draft_graph.py:181: needs CUDA: real graphs",
                "57 passed, 1 skipped in 40s",
            ],
            False,
            True,
        ),
        # a skip in the other file is not the CUDA test's
        (
            0,
            [
                "SKIPPED [1] tests/test_spec_draft_profile.py:12: no such thing",
                "57 passed, 1 skipped in 40s",
            ],
            True,
            False,
        ),
        # the file named in a line that is not a skip
        (0, ["tests/test_spec_draft_graph.py ....", LAST], True, False),
        (
            0,
            ["  SKIPPED is not at the start: test_spec_draft_graph", LAST],
            True,
            False,
        ),
    ],
)
def test_the_tests_part_is_ok_only_with_the_cuda_test_run(
    kg, rc, lines, ok, cuda_skipped
):
    r = kg.tests_result(rc, lines)
    assert (r["rc"], r["ok"], r["cuda_skipped"]) == (rc, ok, cuda_skipped)
    assert r["last"] == (lines[-1] if lines else "")
    assert r["skipped"] == [x for x in lines if x.startswith("SKIPPED")]
    # ... and the scorer reads it the same way
    d = {"tests": {**r}, "setup": {}, "parts": {p: _part() for p in sg.PARTS}}
    checks = sg.item_1(d, REF)["checks"]
    assert checks["cuda_test"] is (not cuda_skipped)
    assert checks["tests"] is ok


def _part():
    return {
        "rc": None,
        "present": False,
        "git_dirty": None,
        "drafter": None,
        "args": {},
    }


def test_a_cuda_skip_past_the_eighth_skip_line_still_counts(kg):
    lines = [f"SKIPPED [1] tests/test_spec_draft_profile.py:{i}: x" for i in range(9)]
    lines += ["SKIPPED [1] tests/test_spec_draft_graph.py:181: needs CUDA", LAST]
    r = kg.tests_result(0, lines)
    assert len(r["skipped"]) == 8 and r["cuda_skipped"] is True and r["ok"] is False


def test_the_cuda_test_is_the_one_that_skips_without_a_gpu():
    src = (ROOT / "tests" / f"{sg.CUDA_TEST}.py").read_text()
    assert "cuda.is_available()" in src and "skipif" in src
    assert "def test_on_cuda_every_draft_forward_replays_a_graph" in src


@pytest.mark.parametrize(
    "sha", ["__SHA__", "", "abc1234", "a" * 39, "a" * 41, "A" * 40, "g" * 40]
)
def test_the_script_refuses_a_sha_that_is_not_40_hex(kg, monkeypatch, sha):
    assert kg.SHA == "__SHA__"
    monkeypatch.setattr(kg, "SHA", sha)
    monkeypatch.setattr(kg.os, "makedirs", lambda *a, **kw: pytest.fail("ran"))
    monkeypatch.setattr(kg, "sh", lambda *a, **kw: pytest.fail("ran"))
    with pytest.raises(SystemExit, match="40-hex"):
        kg.main()


@pytest.mark.parametrize("mode", ["", "Smoke", "fast", "smoke "])
def test_the_script_refuses_a_mode_it_does_not_know(kg, monkeypatch, mode):
    monkeypatch.setattr(kg, "SHA", SHA)
    monkeypatch.setattr(kg, "MODE", mode)
    monkeypatch.setattr(kg.os, "makedirs", lambda *a, **kw: pytest.fail("ran"))
    monkeypatch.setattr(kg, "sh", lambda *a, **kw: pytest.fail("ran"))
    with pytest.raises(SystemExit, match="NANOSERVE_SG_MODE"):
        kg.main()


def test_the_scripts_sh_keeps_the_commands_rc(kg, tmp_path):
    log = tmp_path / "x.log"
    assert kg.sh("echo hi; exit 3", 30, cwd=str(tmp_path), log=str(log)) == 3
    assert log.read_text() == "hi\n"
    assert kg.sh("false | cat", 30, cwd=str(tmp_path), log=str(log)) == 1
    assert kg.sh("true", 30, cwd=str(tmp_path), log=str(log)) == 0
    assert kg.sh("sleep 5", 0.5, cwd=str(tmp_path)) == 124


def test_the_scorers_gpu_samples_is_the_scripts(kg, tmp_path):
    p = tmp_path / "gpu_samples.csv"
    rows = [
        CSV_ROW.format(0, 1200, "30.50", "0x0000000000000000"),
        CSV_ROW.format(1, 1500, "60.25", "0x0000000000000004"),
        CSV_ROW.format(2, 1590, "70.00", "0x0000000000000000"),
        "2026/12/17 01:00:03.000, 1300 MHz",  # cut short by the kill
        CSV_ROW.format(4, "[N/A]", "55.00", "0x0000000000000020"),
        "",
    ]
    p.write_text("\n".join([CSV_HEAD, *rows]) + "\n")
    want = {
        "n": 3,
        "sm_mhz_mean": 1430.0,
        "sm_mhz_min": 1200.0,
        "sm_mhz_max": 1590.0,
        "power_w_mean": 53.6,
        "throttle_reasons": ["0x0000000000000000", "0x0000000000000004"],
    }
    assert kg.gpu_samples(str(p)) == sg.gpu_samples(str(p)) == want
    for text in ("", CSV_HEAD + "\n", "x\ny\n"):
        p.write_text(text)
        assert kg.gpu_samples(str(p)) == sg.gpu_samples(str(p)) == {"n": 0}
    missing = str(tmp_path / "missing.csv")
    assert kg.gpu_samples(missing) == sg.gpu_samples(missing) == {"n": 0}
    # the last session's real samples
    old = str(OLD / "gpu_samples.csv")
    assert kg.gpu_samples(old) == sg.gpu_samples(old)
    assert sg.gpu_samples(old)["n"] == 3668


def test_the_parts_compact_result(kg, tmp_path):
    d = _write(tmp_path / "out")
    r = kg.part_result(kg.load(str(d / "graph" / sg.PROFILE_JSON)))
    assert r["git"] == SHA[:7] and r["git_dirty"] is False
    assert r["drafter"] == {"feeds": FEEDS, "graph_steps": FEEDS}
    assert r["draft_step_ms"] == 9.0 and r["eager_draft_step_ms"] == EAGER_STEP_MS
    assert r["decode"] == {"code": [1.8] * 5, "rewrite": [1.5] * 5, "prose": [1.2] * 5}
    assert r["served"]["code"] == [1.62] * 5
    assert r["graphed_plain_tok_s"] == {"code": 58.2, "rewrite": 67.4, "prose": 80.0}
    assert "missing" not in r
    r = kg.part_result(kg.load(str(d / "eager1" / sg.PROFILE_JSON)))
    assert r["drafter"] is None and "graphed_plain_tok_s" not in r
    assert r["decode"]["code"] == [0.87] * 3 and r["eager_draft_step_ms"] is None
    # a missing or broken profile: the same keys, nothing raised
    r = kg.part_result(kg.load(str(d / "nowhere.json")))
    assert r["served"] == {} and r["git"] is None and "missing" in r
    for text in BROKEN:
        (d / "x.json").write_text(text, errors="surrogateescape")
        json.dumps(kg.part_result(kg.load(str(d / "x.json"))))


class _Fake:
    """The script's shell, faked: records each command, writes what the real
    one would (the tests log, a part's profile) and returns the code set."""

    def __init__(self, kg, tmp_path, monkeypatch, rc=None, log=None, write=True):
        self.cmds, self.rc, self.kg = [], rc or {}, kg
        self.log = ["....", LAST] if log is None else log
        self.write = write
        self.src = _write(tmp_path / "src")
        self.out = tmp_path / "kaggle" / "out"
        monkeypatch.setattr(kg, "SHA", SHA)
        monkeypatch.setattr(kg, "OUT", str(self.out))
        monkeypatch.setattr(kg, "BUNDLE", str(tmp_path / "kaggle" / "b.tar.gz"))
        (tmp_path / "samples.csv").write_text(_csv())
        monkeypatch.setattr(kg, "GPU_QUERY", f"cat {tmp_path / 'samples.csv'}")
        monkeypatch.setattr(kg, "sh", self.sh)
        monkeypatch.setattr(kg, "out", self.out_)

    def out_(self, cmd, cwd=None):
        if cmd == "git rev-parse HEAD":
            return SHA
        return "" if cmd == "git status --porcelain" else "x"

    def sh(self, cmd, cap_s=None, cwd=None, env=None, log=None):
        self.cmds.append((cmd, cap_s))
        if cmd == self.kg.TESTS:
            pathlib.Path(log).write_text("\n".join(self.log) + "\n")
            return self.rc.get("tests", 0)
        for part in self.kg.PARTS:
            if cmd == self.kg.summary_cmd(part):
                return self.rc.get("summary", 0)
            if cmd == self.kg.part_cmd(part):
                rc = self.rc.get(part, 0)
                csv = self.out / part / "gpu_samples.csv"
                for _ in range(500):  # the sampler started beside the part
                    if csv.stat().st_size:
                        break
                    time.sleep(0.01)
                if rc == "raise":
                    raise RuntimeError("the shell broke")
                if self.write and rc == 0:
                    text = (self.src / part / sg.PROFILE_JSON).read_text()
                    (self.out / part / sg.PROFILE_JSON).write_text(text)
                return rc
        return 0

    def result(self, name):
        return json.loads((self.out / f"{name}.result.json").read_text())

    def ran(self):
        """The parts whose command ran, in order."""
        by = {self.kg.part_cmd(p): p for p in self.kg.PARTS} | {self.kg.TESTS: "tests"}
        return [by[c] for c, _ in self.cmds if c in by]


def test_a_full_session_runs_the_parts_in_order_and_scores_as_written(
    kg, tmp_path, monkeypatch, capsys
):
    f = _Fake(kg, tmp_path, monkeypatch)
    assert kg.MODE == "full"
    assert kg.main() == 0
    assert f.ran() == ["tests", "eager1", "graph", "eager2", "compiled"]
    caps = dict(f.cmds)
    assert caps[kg.TESTS] == 600
    assert [caps[kg.part_cmd(p)] for p in kg.PARTS] == [780, 1440, 600, 480]
    cmds = [c for c, _ in f.cmds]
    for p in kg.PARTS:  # each part's summary right after it
        assert cmds[cmds.index(kg.part_cmd(p)) + 1] == kg.summary_cmd(p)
        assert caps[kg.summary_cmd(p)] == 300
        assert (f.out / p / "gpu_samples.csv").exists()
    assert f.result("summary") == {
        "sha": SHA,
        "mode": "full",
        "rc": {"tests": 0, "eager1": 0, "graph": 0, "eager2": 0, "compiled": 0},
        "minutes": f.result("summary")["minutes"],
    }
    g = f.result("graph")
    assert g["rc"] == 0 and g["rc_summary"] == 0 and g["git_dirty"] is False
    assert g["drafter"] == {"feeds": FEEDS, "graph_steps": FEEDS}
    assert g["decode"]["code"] == [1.8] * 5 and g["draft_step_ms"] == 9.0
    assert g["graphed_plain_tok_s"]["code"] == 58.2
    assert g["gpu_samples"]["n"] == 2 and g["gpu_samples"]["sm_mhz_mean"] == 1350.0
    assert f.result("tests")["ok"] is True
    assert f.result("tests")["cuda_skipped"] is False
    assert f.result("setup")["mode"] == "full"
    # what the script leaves is what the scorer reads: a session as written
    s = sg.summarize(str(f.out), REF)
    assert _hits(s) == ALL and s["row"]["row"] == "missed"
    assert s["report"]["parts"]["graph"]["gpu"]["n"] == 2
    out = capsys.readouterr().out
    for name in ("setup", "tests", *kg.PARTS, "summary"):
        assert f"===RESULT {name}" in out
    assert (tmp_path / "kaggle" / "b.tar.gz").stat().st_size > 0


def test_smoke_mode_stops_after_the_tests(kg, tmp_path, monkeypatch):
    f = _Fake(kg, tmp_path, monkeypatch)
    monkeypatch.setattr(kg, "MODE", "smoke")
    assert kg.main() == 0
    assert f.ran() == ["tests"]
    assert f.result("summary") == {
        "sha": SHA,
        "mode": "smoke",
        "rc": {"tests": 0},
        "minutes": f.result("summary")["minutes"],
    }
    assert f.result("setup")["mode"] == "smoke"
    assert not [p for p in kg.PARTS if (f.out / p).exists()]
    assert not sg.summarize(str(f.out), REF)["items"]["1"]["hit"]


@pytest.mark.parametrize("mode", ["full", "smoke"])
@pytest.mark.parametrize(
    "rc, log",
    [
        (1, ["57 passed, 1 failed in 40s"]),
        (0, ["SKIPPED [1] tests/test_spec_draft_graph.py:181: needs CUDA", LAST]),
        (124, ["...."]),
    ],
)
def test_the_session_stops_when_the_tests_are_not_ok(
    kg, tmp_path, monkeypatch, mode, rc, log
):
    f = _Fake(kg, tmp_path, monkeypatch, rc={"tests": rc}, log=log)
    monkeypatch.setattr(kg, "MODE", mode)
    with pytest.raises(SystemExit, match="the tests did not pass"):
        kg.main()
    assert f.ran() == ["tests"]
    assert f.result("tests")["ok"] is False
    assert f.result("summary")["rc"] == {"tests": rc}
    assert f.result("summary")["mode"] == mode


def test_the_session_stops_when_setup_fails(kg, tmp_path, monkeypatch):
    f = _Fake(kg, tmp_path, monkeypatch)
    real = f.sh
    monkeypatch.setattr(
        kg, "sh", lambda cmd, *a, **kw: 1 if "uv sync" in cmd else real(cmd, *a, **kw)
    )
    with pytest.raises(SystemExit, match="setup failed"):
        kg.main()
    assert f.ran() == [] and f.result("setup")["rc_sync"] == 1


@pytest.mark.parametrize("part", ["eager1", "graph", "eager2", "compiled"])
@pytest.mark.parametrize("rc", [1, 124, "raise"])
def test_a_failed_part_stops_nothing_after_it(kg, tmp_path, monkeypatch, part, rc):
    f = _Fake(kg, tmp_path, monkeypatch, rc={part: rc})
    assert kg.main() == 0
    assert f.ran() == ["tests", "eager1", "graph", "eager2", "compiled"]
    rcs = f.result("summary")["rc"]
    assert list(rcs) == ["tests", "eager1", "graph", "eager2", "compiled"]
    assert {k: v for k, v in rcs.items() if v != 0}.keys() == {part}
    if rc == "raise":
        assert rcs[part].startswith("raised: RuntimeError")
    else:
        assert rcs[part] == rc and f.result(part)["rc"] == rc
        assert f.result(part)["rc_summary"] is None and "missing" in f.result(part)
    s = sg.summarize(str(f.out), REF)
    if part == "compiled":  # voids nothing
        assert _hits(s) == ALL and s["row"]["row"] == "missed"
        assert s["report"]["parts"]["compiled"]["status"] == "failed"
    else:
        assert not s["items"]["1"]["hit"] and s["row"]["row"] == "not called"
        assert "rc" in _false(s)


def test_a_failed_summary_is_recorded_beside_the_parts_code(kg, tmp_path, monkeypatch):
    f = _Fake(kg, tmp_path, monkeypatch, rc={"summary": 2})
    assert kg.main() == 0
    assert f.result("summary")["rc"] == dict.fromkeys(["tests", *kg.PARTS], 0)
    for p in kg.PARTS:
        assert f.result(p)["rc"] == 0 and f.result(p)["rc_summary"] == 2
    s = sg.summarize(str(f.out), REF)  # the scorer reads the profile itself
    assert _hits(s) == ALL and s["row"]["row"] == "missed"


def test_a_part_that_wrote_no_profile_is_not_summarized(kg, tmp_path, monkeypatch):
    f = _Fake(kg, tmp_path, monkeypatch, write=False)
    assert kg.main() == 0
    assert not [c for c, _ in f.cmds if "spec_draft_profile_summary" in c]
    assert f.result("graph")["rc"] == 0 and f.result("graph")["rc_summary"] is None
    s = sg.summarize(str(f.out), REF)
    assert _false(s) >= {"file"} and s["row"]["row"] == "not called"


# --- the outcome ---------------------------------------------------------------

RES = ROOT / "results" / "spec_graph_t4"


def _outcome() -> str:
    raw = DOC.read_text()
    return " ".join(raw[raw.index("## 2026-12-17: the outcome") :].split())


def _committed():
    return json.loads((RES / "summary.json").read_text())


def test_the_summary_is_the_scorer_on_the_session():
    got = sg.summarize(str(RES / "session"), PUSHED[:7])
    assert json.loads(json.dumps(got)) == _committed()


def test_the_session_ran_the_pushed_prediction():
    setup = json.loads((RES / "session" / "setup.result.json").read_text())
    assert setup["sha"] == setup["sha_pinned"] == PUSHED and setup["dirty"] == ""
    assert setup["mode"] == "full" and setup["gpu"] == "Tesla T4"
    tests = json.loads((RES / "session" / "tests.result.json").read_text())
    assert tests["ok"] and not tests["cuda_skipped"]
    assert tests["last"].startswith("59 passed")
    rcs = json.loads((RES / "session" / "summary.result.json").read_text())["rc"]
    assert rcs == {p: 0 for p in ("tests", *sg.PARTS)}
    log = json.loads((RES / "session" / "kernel.log").read_text())
    first, last = log[0]["time"], log[-1]["time"]
    o = _outcome()
    assert f"kernel log {first:.1f} s to {last:,.1f} s" in o
    assert f"about {(last - first) / 3600:.2f} GPU-hours" in o


def test_the_outcome_table_is_the_summary():
    s = _committed()
    it = s["items"]
    assert all(v["hit"] for v in it.values()) and s["row"]["row"] == "missed"
    assert "**8 of 8 items hit; the 1.8x row is missed.**" in _outcome()
    rows = {
        r[0]: r
        for r in (
            [c.strip() for c in line.strip().strip("|").split("|")]
            for line in DOC.read_text()
            .split("## 2026-12-17: the outcome")[1]
            .splitlines()
            if line.startswith("| ")
        )
    }
    rep = s["report"]["parts"]
    g = rep["graph"]
    assert rows["2"][2] == (
        f"{it['2']['draft_step_ms']:.1f} ms (eager in the same part: "
        f"{g['eager_draft_step_ms']:.1f})"
    )
    for k, grp in (("3", "code"), ("4", "rewrite"), ("5", "prose")):
        v = g["groups"][grp]["vs_eager_plain"]
        assert v["mean"] == it[k][grp]
        assert rows[k][2] == f"{v['mean']:.2f}x ({v['min']:.2f} to {v['max']:.2f})"
    e = it["6"]["code"]
    assert rows["6"][2] == f"{e['eager1']:.2f}x and {e['eager2']:.2f}x"
    assert rows["7"][2] == f"{it['7']['code_vs_graphed_plain']:.2f}x"
    dr = g["drafter"]
    assert dr["feeds"] == dr["graph_steps"]
    assert f"{dr['feeds']:,} of {dr['graph_steps']:,} draft forwards" in rows["1"][2]
    assert all(r[3] == "yes" for k, r in rows.items() if k.isdigit())


def test_the_outcome_figures():
    s = _committed()
    o = _outcome()
    rep = s["report"]["parts"]
    g, e1 = rep["graph"]["groups"], rep["eager1"]["groups"]
    assert f"from {rep['eager1']['draft_step_ms']:.1f} ms (eager1)" in o
    r0, r1 = e1["code"]["ms_per_round"], g["code"]["ms_per_round"]
    assert (
        f"from {sum(r0.values()):.1f} ms to {sum(r1.values()):.1f}: "
        f"{r1['draft']:.1f} ms drafting, {r1['verify']:.1f} verifying"
    ) in o
    assert f"{r1['verify']:.1f} of the {sum(r1.values()):.1f} ms" in o
    assert r1["verify"] > r1["draft"]
    assert e1["code"]["tokens_per_round"] == g["code"]["tokens_per_round"]
    assert f"({g['code']['tokens_per_round']:.2f} tokens a round on code" in o
    tok = g["code"]["graphed_plain_tok_s"]
    assert f"graphed decode, {tok:.1f} tokens/s ({1000 / tok:.1f} ms a token)" in o
    vs = {k: g[k]["vs_graphed_plain"] for k in ("code", "rewrite", "prose")}
    assert (
        f"on code ({vs['code']:.2f}x) and loses on rewrites ({vs['rewrite']:.2f}x)"
        f" and prose ({vs['prose']:.2f}x)"
    ) in o
    assert vs["rewrite"] < 1 and vs["prose"] < 1
    # against the served graphed engine's range from earlier sessions
    spec_ms = 1000 / tok / vs["code"]
    lo, hi = 1000 / 48.3 / spec_ms, 1000 / 45.9 / spec_ms
    assert "engine's 45.9 to 48.3 tokens/s at concurrency 1" in o
    assert f"about {lo:.2f}x to {hi:.2f}x: the row is missed either way" in o
    assert hi < 1.8
    best = {
        k: max(g[k]["fixed"].items(), key=lambda kv: kv[1]["speedup"])
        for k in ("code", "rewrite", "prose")
    }
    assert (
        f"was {best['code'][0]} on code ({best['code'][1]['speedup']:.2f}x), "
        f"{best['rewrite'][0]} on rewrites ({best['rewrite'][1]['speedup']:.2f}x) "
        f"and {best['prose'][0]} on prose ({best['prose'][1]['speedup']:.2f}x)"
    ) in o
    served = g["code"]["vs_eager_plain"]["mean"]
    assert served >= 0.98 * best["code"][1]["speedup"]
    c = rep["compiled"]
    assert c["rc"] == 0
    assert f"draft step to {c['draft_step_ms']:.1f} ms and code to " in o
    assert f"{c['groups']['code']['vs_eager_plain']['mean']:.2f}x" in o
    for p in ("graph", "compiled", "eager1", "eager2"):
        x = rep[p]["groups"]
        assert (x["code"]["rows_exact_min"], x["rewrite"]["rows_exact_min"]) == (3, 3)
        assert x["prose"]["rows_exact_min"] == 2
    assert g["prose"]["graphed_plain_rows_exact"] == 2
    mhz = {p: rep[p]["gpu"]["sm_mhz_mean"] for p in rep}
    assert (
        f"(mean {mhz['graph']:,.0f} and {mhz['compiled']:,.0f} MHz) and lower in "
        f"the eager ones ({mhz['eager1']:,.0f} and {mhz['eager2']:,.0f} MHz)"
    ) in o


def test_the_readme_sentence():
    it = _committed()["items"]
    readme = " ".join((ROOT / "README.md").read_text().split())
    # our speedups round down in README.md (tests/readme_numbers.json)
    assert (
        f"the eager draft model is a loss ({directed(it['6']['code']['eager1'], '{:.2f}', 'down')}x on code"
    ) in readme
    assert (
        f"gives {directed(it['3']['code'], '{:.2f}', 'down')}x on code, {directed(it['4']['rewrite'], '{:.2f}', 'down')}x on "
        f"rewrites and {directed(it['5']['prose'], '{:.2f}', 'down')}x on prose against the same eager "
        f"plain decode, but {directed(it['7']['code_vs_graphed_plain'], '{:.2f}', 'down')}x on code "
        "against the target's own graphed decode, so the row is still missed"
    ) in readme
