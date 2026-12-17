"""The compiled-layers T4 session: bench/spec_compile_t4_summary.py on
synthetic session directories, the prediction doc against the scorer's
bands and the committed figures it quotes, and the Kaggle script against
the runner it calls."""

from __future__ import annotations

import datetime as dt
import importlib.util
import json
import pathlib
import re
import statistics as st
import subprocess

import pytest

from bench import spec_compile_t4_summary as sv

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "spec_compile_t4.md"
KAGGLE = ROOT / "scripts" / "kaggle_spec_compile.py"
RUNNER = ROOT / "scripts" / "spec_draft_profile.py"
LAST = ROOT / "results" / "spec_catchup_t4"
SHA = "0123456789ab" + "c" * 28
# frozen once pushed: the prediction's byte length and the commit; set after
# the push (None: the whole doc is read)
PREDICTION_BYTES = None
PUSHED = None
FEEDS = 500
OFFSET = 0  # the synthetic machine's seconds east of UTC
T0 = 1_800_000_000.0  # the first arm's start, epoch seconds
ARM_S = 4.0  # each arm's length in the synthetic windows
# as predicted: graphed plain steps per part, the speculative one by group
GPLAIN_S = {"uc": 0.0174, "cc": 0.0157}
VS = {
    "uc": {"code": 1.48, "rewrite": 1.33, "prose": 1.07},
    "cc": {"code": 1.49, "rewrite": 1.34, "prose": 1.07},
}
MHZ = {"spec": 1350.0, "gplain": 1360.0, "plain": 1380.0}


def _load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _profile(part, vs=None, args=None, counts=None, merged=40, run_edit=None):
    """A profile whose served runs keep the order and windows the runner
    writes; returns it and the windows by arm, in time order."""
    a = sv.ARGS[part] | (args or {})
    c = {"feeds": FEEDS, "graph_steps": FEEDS} | (counts or {})
    groups, wins, t = {}, [], T0 + (0 if part == "uc" else 10_000)
    for g, x in (vs or VS[part]).items():
        runs = []
        for i in range(a["runs"]):
            key = "gplain_first" if i % 2 == 0 else "spec_first"
            order = list(sv.ORDERS[key])
            w = {}
            for arm in order:
                w[arm] = [t, t + ARM_S]
                wins.append((arm, t, t + ARM_S))
                t += ARM_S + 1
            gp = GPLAIN_S[part]
            r = {
                "order": order,
                "spec_step_s": gp / x,
                "gplain_step_s": gp,
                "vs_graphed_plain": x,
                "decode_speedup": 3.0,
                "rows_exact": 3,
                "gplain_rows_exact": 3,
                "rows": 3,
                "windows": w,
            }
            runs.append(run_edit(g, i, r) if run_edit else r)
        groups[g] = {
            "plain_graph": {"step_s": GPLAIN_S[part], "rows_exact": 3}
            | {"feeds": 381, "graph_steps": 381},
            "served": {"runs": runs},
        }
    prof = {
        "environment": {"git": SHA[:7], "git_dirty": False, "utc_offset_s": OFFSET},
        "args": a,
        "costs": {
            "draft_step_ms": {"median": 6.3},
            "verify_ms": {"1": {"median": 16.4}},
        },
        "drafter": dict(c) | {"merged": merged},
        "verifier": dict(c),
        "groups": groups,
    }
    return prof, wins


def _csv(wins, mhz=None, per_arm=8, offset=OFFSET):
    """nvidia-smi rows in local time: per_arm samples inside each window,
    at that arm's clock, and one between windows that no arm may take."""
    tz = dt.timezone(dt.timedelta(seconds=offset))
    m = MHZ | (mhz or {})
    lines = [
        "timestamp, clocks.current.sm [MHz], power.draw [W], temperature.gpu, "
        "utilization.gpu [%], clocks_event_reasons.active"
    ]

    def row(t, clock):
        s = dt.datetime.fromtimestamp(t, tz).strftime("%Y/%m/%d %H:%M:%S.%f")[:-3]
        return f"{s}, {clock:.0f} MHz, 60.00 W, 70, 90 %, 0x0000000000000000"

    for arm, a, b in wins:
        for k in range(per_arm):
            lines.append(row(a + (b - a) * (k + 0.5) / per_arm, m[arm]))
        lines.append(row(b + 0.5, 300.0))  # between arms: in no window
    return "\n".join(lines) + "\n"


@pytest.fixture(autouse=True)
def _accounting(monkeypatch):
    monkeypatch.setattr(sv.base, "_accounting", lambda part_dir: {})


def _write(d, setup=None, tests=None, rc=None, parts=None, gpu=None, drop=()):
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
        prof, wins = _profile(p, **(parts or {}).get(p, {}))
        w(f"{p}/{sv.PROFILE_JSON}", prof)
        (d / p / "gpu_samples.csv").write_text(_csv(wins, **(gpu or {}).get(p, {})))
    for n in drop:
        (d / n).unlink()
    return d


def _sum(tmp_path, ref=SHA[:12], **kw):
    return sv.summarize(str(_write(tmp_path / "out", **kw)), ref)


def _hits(s):
    return {k: v["hit"] for k, v in s["items"].items()}


def test_a_session_as_predicted_hits_every_item(tmp_path):
    s = _sum(tmp_path)
    assert _hits(s) == {str(i): True for i in range(1, 10)}
    it = s["items"]
    assert s["row"] == {
        "row": "missed",
        "code_vs_compiled_graphed_plain": pytest.approx(1.49),
        "target": 1.8,
    }
    assert it["2"]["gplain_gain"] == pytest.approx(0.0174 / 0.0157)
    assert it["7"]["lever"] == pytest.approx((0.0174 / 1.48) / (0.0157 / 1.49))
    assert it["6"]["orders"] == {
        "gplain_first": pytest.approx(1.49),
        "spec_first": pytest.approx(1.49),
    }
    assert it["8"]["clock"] == {p: pytest.approx(1350 / 1360) for p in sv.PARTS}
    arms = s["report"]["parts"]["cc"]["gpu_by_arm"]
    n = 3 * 5 * 8  # groups, runs, samples per window: none from between arms
    assert {a: arms[a]["n"] for a in sv.ARMS} == {a: n for a in sv.ARMS}
    assert arms["plain"]["sm_mhz_mean"] == 1380 and arms["spec"]["power_w_mean"] == 60


def test_the_samples_turn_local_time_to_utc(tmp_path):
    """A machine nine hours east of UTC: its stamps read the profile's
    offset; the same rows read as UTC fall outside every window."""
    nine = 9 * 3600
    parts = {p: {} for p in sv.PARTS}
    d = _write(
        tmp_path / "out", gpu={p: {"offset": nine} for p in sv.PARTS}, parts=parts
    )
    for p in sv.PARTS:
        f = d / p / sv.PROFILE_JSON
        prof = json.loads(f.read_text())
        prof["environment"]["utc_offset_s"] = nine
        f.write_text(json.dumps(prof))
    assert _hits(sv.summarize(str(d), SHA[:12]))["8"] is True
    for p in sv.PARTS:
        f = d / p / sv.PROFILE_JSON
        prof = json.loads(f.read_text())
        prof["environment"]["utc_offset_s"] = 0
        f.write_text(json.dumps(prof))
    s = sv.summarize(str(d), SHA[:12])
    assert s["report"]["parts"]["cc"]["gpu_by_arm"]["spec"]["n"] == 0
    assert _hits(s)["8"] is False and s["items"]["1"]["checks"]["samples"] is False


def _with_vs(part, **vs):
    return {part: {"vs": VS[part] | vs}}


@pytest.mark.parametrize(
    "group,item,band",
    [("code", "3", sv.CODE), ("rewrite", "4", sv.REWRITE), ("prose", "5", sv.PROSE)],
)
def test_the_paired_bands(tmp_path, group, item, band):
    for v, hit in ((band[0], True), (band[1], True)):
        assert (
            _hits(_sum(tmp_path / str(v), parts=_with_vs("cc", **{group: v})))[item]
            is hit
        )
    for v in (band[0] - 1e-6, band[1] + 1e-6):
        assert not _hits(_sum(tmp_path / str(v), parts=_with_vs("cc", **{group: v})))[
            item
        ]


def test_the_score_is_the_mean_of_the_runs_ratios(tmp_path):
    """Not the mean graphed plain step over the mean speculative one."""

    def edit(g, i, r):
        x = (1.3, 1.7, 1.3, 1.7, 1.5)[i] if g == "code" else r["vs_graphed_plain"]
        return r | {"vs_graphed_plain": x, "spec_step_s": r["gplain_step_s"] / x}

    s = _sum(tmp_path, parts={"cc": {"run_edit": edit}})
    assert s["items"]["3"]["code"] == pytest.approx(1.5)
    o = s["items"]["6"]["orders"]
    assert o == {
        "gplain_first": pytest.approx((1.3 + 1.3 + 1.5) / 3),
        "spec_first": pytest.approx(1.7),
    }


def test_each_order_must_reach_the_floor(tmp_path):
    def edit(g, i, r):
        x = 1.39 if (g == "code" and i % 2) else r["vs_graphed_plain"]
        return r | {"vs_graphed_plain": x}

    s = _sum(tmp_path, parts={"cc": {"run_edit": edit}})
    assert s["items"]["6"]["orders"]["spec_first"] == pytest.approx(1.39)
    assert _hits(s)["6"] is False


def test_the_gain_and_the_lever_bands(tmp_path, monkeypatch):
    lo, hi = sv.GPLAIN_GAIN
    for gain, hit in (
        (lo + 1e-9, True),
        (hi - 1e-9, True),
        (lo - 1e-4, False),
        (hi + 1e-4, False),
    ):
        monkeypatch.setitem(GPLAIN_S, "cc", GPLAIN_S["uc"] / gain)
        s = _sum(tmp_path / f"g{gain}")
        assert _hits(s)["2"] is hit, gain
    monkeypatch.setitem(GPLAIN_S, "cc", 0.0157)
    for x, hit in ((1.5, True), (1.3, False)):
        # cc's code step is 0.0157/1.49; uc's is 0.0174/x
        s = _sum(tmp_path / f"l{x}", parts=_with_vs("uc", code=x))
        lever = (0.0174 / x) / (0.0157 / 1.49)
        assert s["items"]["7"]["lever"] == pytest.approx(lever)
        assert _hits(s)["7"] is hit and sv._in(lever, sv.LEVER) is hit


@pytest.mark.parametrize(
    "spec,hit",
    [
        (1360 * 0.97 + 0.5, True),
        (1360 * 1.03 - 0.5, True),
        (1300, False),
        (1410, False),
    ],
)
def test_the_clock_band(tmp_path, spec, hit):
    s = _sum(tmp_path, gpu={"cc": {"mhz": {"spec": spec}}})
    assert _hits(s)["8"] is hit
    assert _hits(s)["1"] is True


def test_the_clock_needs_samples_in_each_arm(tmp_path):
    s = _sum(tmp_path, gpu={"uc": {"per_arm": 0}})
    assert _hits(s)["8"] is False and _hits(s)["1"] is False
    # three windows per run, three runs, three groups: 9 windows a group
    s = _sum(tmp_path / "few", gpu={p: {"per_arm": 1} for p in sv.PARTS})
    assert s["report"]["parts"]["uc"]["gpu_by_arm"]["spec"]["n"] == 9
    assert _hits(s)["8"] is False and _hits(s)["1"] is True


def test_the_row(tmp_path):
    s = _sum(tmp_path, parts=_with_vs("cc", code=1.8))
    assert s["row"]["row"] == "met" and _hits(s)["9"] is False
    s = _sum(tmp_path / "x", setup={"dirty": "M x"})
    assert s["row"]["row"] == "not called" and _hits(s)["9"] is False


def _swap_order(g, i, r):
    return r | {"order": list(reversed(r["order"]))} if i == 1 else r


def _drop_window(g, i, r):
    if i != 1:
        return r
    return r | {"windows": {k: v for k, v in r["windows"].items() if k != "plain"}}


def _drop_ratio(g, i, r):
    return {k: v for k, v in r.items() if k != "vs_graphed_plain"} if i == 2 else r


@pytest.mark.parametrize(
    "kw,false",
    [
        ({"ref": "fedcba"}, ["sha"]),
        ({"setup": {"dirty": " M x"}}, ["clean"]),
        ({"setup": {"rc_sync": 1}}, ["setup_rc"]),
        ({"tests": {"ok": False}}, ["tests"]),
        ({"tests": {"cuda_skipped": True}}, ["cuda_test"]),
        ({"rc": {"cc": 1}}, ["rc"]),
        (
            {"parts": {"cc": {"counts": {"graph_steps": FEEDS - 1}}}},
            ["draft_steps", "verify_steps"],
        ),
        ({"parts": {"uc": {"merged": 0}}}, ["merged"]),
        ({"parts": {"cc": {"run_edit": _swap_order}}}, ["paired"]),
        ({"parts": {"uc": {"run_edit": _drop_window}}}, ["paired"]),
        ({"parts": {"cc": {"run_edit": _drop_ratio}}}, ["paired"]),
        ({"parts": {"cc": {"args": {"plain_compile": False}}}}, ["as_written"]),
        ({"parts": {"uc": {"args": {"pair_graphed": False}}}}, ["as_written"]),
        ({"parts": {"cc": {"args": {"runs": 4}}}}, ["as_written"]),
    ],
)
def test_each_check_of_item_1_fails_alone(tmp_path, kw, false):
    ref = kw.pop("ref", SHA[:12])
    s = _sum(tmp_path, ref=ref, **kw)
    checks = s["items"]["1"]["checks"]
    assert [k for k, v in checks.items() if not v] == false
    assert _hits(s)["1"] is False


def test_a_missing_profile_fails_item_1(tmp_path):
    s = _sum(tmp_path, drop=["uc/spec_draft_profile.json"])
    checks = s["items"]["1"]["checks"]
    assert checks["file"] is False and _hits(s)["1"] is False


def test_a_broken_directory_does_not_raise(tmp_path):
    (tmp_path / "out").mkdir()
    s = sv.summarize(str(tmp_path / "out"), SHA[:12])
    assert not any(_hits(s).values()) and s["row"]["row"] == "not called"
    d = _write(tmp_path / "x")
    (d / "cc" / "gpu_samples.csv").write_text("garbage\n1,2\n")
    (d / "uc" / sv.PROFILE_JSON).write_text("{not json")
    s = sv.summarize(str(d), SHA[:12])
    assert _hits(s)["1"] is False


# --- the doc and the script ------------------------------------------------


def _doc() -> str:
    raw = DOC.read_bytes()
    return " ".join(raw[: PREDICTION_BYTES or len(raw)].decode().split())


def test_the_pushed_prediction_is_a_prefix():
    if PUSHED is None:
        pytest.skip("set after the push")
    pushed = subprocess.run(
        ["git", "show", f"{PUSHED}:docs/spec_compile_t4.md"],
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
    assert sorted(rows) == [str(i) for i in range(1, 10)]
    f = lambda b: f"{b[0]:g}x to {b[1]:g}x"  # noqa: E731
    assert f(sv.GPLAIN_GAIN) in rows["2"] and f(sv.CODE) in rows["3"]
    assert f(sv.REWRITE) in rows["4"] and f(sv.PROSE) in rows["5"]
    assert f"at least {sv.ORDER_FLOOR:g}x in each run order" in rows["6"]
    assert f(sv.LEVER) in rows["7"]
    assert (
        f"is {sv.CLOCK[0]:g} to {sv.CLOCK[1]:g} of the graphed plain arm's" in rows["8"]
    )
    assert f"at least {sv.MIN_SAMPLES} samples in each" in rows["8"]
    assert f"at {sv.TARGET:g}x or more: missed" in rows["9"]


def test_the_doc_quotes_the_committed_figures():
    """The bands' arithmetic, read again from PR 90's committed session."""
    s = json.loads((LAST / "summary.json").read_text())["report"]["parts"]
    d = _doc()
    gp, v1 = {}, {}
    for p in ("gv", "mc"):
        gp[p] = 1000 / s[p]["groups"]["code"]["graphed_plain_tok_s"]
        v1[p] = s[p]["verify_ms"]["1"]
    r = {p: gp[p] / v1[p] for p in gp}
    assert (
        f"{r['gv']:.3f} and {r['mc']:.3f} of the one-token graphed verify in the two "
        f"uncompiled parts ({gp['gv']:.2f} against {v1['gv']:.2f} ms, {gp['mc']:.2f} "
        f"against {v1['mc']:.2f})"
    ) in d
    c, cg = s["compiled"], s["compiled"]["groups"]
    est = c["verify_ms"]["1"] * st.fmean(r.values())
    unc = 1000 / cg["code"]["graphed_plain_tok_s"]
    gain = unc / est
    assert f"The compiled verify took {c['verify_ms']['1']:.2f} ms" in d
    assert f"should take about {est:.2f} ms. That is {gain:.3f}x faster" in d
    assert f"in the same part ({unc:.2f} ms)" in d
    vs = {k: cg[k]["vs_graphed_plain"] for k in ("code", "rewrite", "prose")}
    assert (
        f"that part's {vs['code']:.2f}x, {vs['rewrite']:.2f}x and {vs['prose']:.2f}x by "
        f"{gain:.3f} gives {vs['code'] / gain:.2f}x on code, {vs['rewrite'] / gain:.2f}x "
        f"on rewrites and {vs['prose'] / gain:.2f}x on prose"
    ) in d
    for k, band in (("code", sv.CODE), ("rewrite", sv.REWRITE), ("prose", sv.PROSE)):
        assert sv._in(vs[k] / gain, band)
    assert sv._in(gain, sv.GPLAIN_GAIN)
    spec_c = unc / vs["code"]
    mc = s["mc"]["groups"]["code"]
    spec_u = 1000 / mc["graphed_plain_tok_s"] / mc["vs_graphed_plain"]
    assert (
        f"{spec_c:.2f} ms compiled and {spec_u:.2f} ms uncompiled, {spec_u / spec_c:.3f}x"
    ) in d
    assert sv._in(spec_u / spec_c, sv.LEVER)
    # the ceiling
    rounds = json.loads(
        (LAST / "session/compiled/spec_draft_profile_rounds.json").read_text()
    )
    rows = [x for run in rounds["code"]["served"] for x in run if len(x) == 7]
    catch = st.fmean(x[6] for x in rows)
    tpr = cg["code"]["tokens_per_round"]
    draft = cg["code"]["ms_per_round"]["draft"]
    need = est / sv.TARGET
    cut = (spec_c - need) * tpr
    assert f"A code token costs {spec_c:.2f} ms with compiled layers" in d
    assert f"against a {est:.2f} ms compiled plain step needs {need:.2f} ms" in d
    assert (
        f"each {tpr:.2f}-token round would have to lose {cut:.1f} ms of its "
        f"{spec_c * tpr:.1f}. That is {cut / draft:.0%} of its {draft:.1f} ms of drafting"
    ) in d
    free = spec_c - catch / tpr
    assert (
        f"The catch-up is {catch:.2f} ms of each code round ({catch / tpr:.2f} ms a "
        f"token). With it free, a token would cost {free:.2f} ms: {est / free:.2f}x"
    ) in d
    assert est / free < sv.TARGET


def test_the_script_runs_the_parts_the_scorer_checks():
    k = _load(KAGGLE)
    sp = _load(RUNNER)
    assert list(k.PARTS) == list(sv.PARTS)
    for p in sv.PARTS:
        a = vars(sp.parse_args(k.part_cmd(p).split()[2:]))
        a["fixed"] = sorted(int(x) for x in a["fixed"].split(","))
        for key, v in sv.ARGS[p].items():
            assert a[key] == v, (p, key)
    caps = sum(v for n, v in k.CAPS_S.items() if n != "summary")
    assert caps + 300 <= 1.0 * 3600
    assert "tests/test_spec_draft_graph.py" in k.TESTS
    assert k.BUNDLE.endswith("nanoserve_spec_compile_t4.tar.gz")
    assert "spec_compile_t4_summary" in k.__doc__


def test_the_doc_names_the_parts_as_the_script_runs_them():
    d, k = _doc(), _load(KAGGLE)
    assert (
        "Both parts run `--draft-graph --verify-graph --plain-graph --merge-catchup "
        "--pair-graphed`"
    ) in d
    assert (
        k.GRAPHED
        == "--draft-graph --verify-graph --plain-graph --merge-catchup --pair-graphed"
    )
    assert "**cc:** `--draft-compile --verify-compile --plain-compile`" in d
    assert k.COMPILED == "--draft-compile --verify-compile --plain-compile"
    for p, cap in (("uc", 15), ("cc", 25)):
        assert k.CAPS_S[p] == cap * 60
        assert f"(cap {cap} min)" in d
    assert (
        "3 served runs, fixed length 4" in d
        and "5 served runs, fixed lengths 2, 4 and 6" in d
    )
