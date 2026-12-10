"""The rule-on serving run's result (docs/l4_pf_serve.md#result): the bundle
is the pinned commit's, the prediction above it is the merged text, and
every verdict, table row and figure is recomputed from results/l4_pf_serve."""

from __future__ import annotations

import datetime
import json
import pathlib
import statistics
import subprocess

import pytest

from bench import repro_summary as rs

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "l4_pf_serve.md"
RUN = ROOT / "results" / "l4_pf_serve"
LAST = ROOT / "results" / "l4_tc_serve"
FROZEN_AT = "b4d3b2e440ce"  # the merge that published the prediction
PIN = "c22773d3a0a9"  # the commit the run measured
STEMS = (
    ("headline_pf", "headline_tc", "shared prefix"),
    ("short_pf", "short_tc", "short prompts"),
)
CELLS = [(pf, tc, name, c) for pf, tc, name in STEMS for c in (8, 32)]
ON = rs.PF


def _j(name: str):
    return json.loads((RUN / name).read_text())


def summ() -> dict:
    return rs.build(str(RUN))


def pooled(pf: str, c: int) -> dict:
    return summ()[pf][str(c)]["pooled"]


def last(tc: str, c: int) -> dict:
    ns = []
    for o in rs.ORDERS:
        ns += rs.runs_of(rs._load(str(LAST / f"{tc}_{o}.json")), rs.NANOSERVE_PREFIX, c)
    return rs._side(ns, c)


def flat(text: str | None = None) -> str:
    return " ".join((DOC.read_text() if text is None else text).split())


def result() -> str:
    return flat(DOC.read_text().split("## Result", 1)[1])


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)


def full_history():
    if git("rev-parse", "--is-shallow-repository").stdout.strip() != "false":
        pytest.skip("needs the full history")


def pct(a: float, b: float) -> float:
    return 100 * (a / b - 1)


def decode_tail(pf: str, c: int, server: str) -> float:
    """Median over the waves of the time from the wave's last first token to
    its last finished request, in ms (waves in send order)."""
    spans = []
    for o in rs.ORDERS:
        d = _j(f"{pf}_{o}.json")
        for r in rs.runs_of(d, server, c):
            s = sorted(r["samples"], key=lambda x: x["t_send"])
            for i in range(len(s) // c):
                w = s[i * c : (i + 1) * c]
                spans.append(max(x["t_end"] for x in w) - max(x["t_first"] for x in w))
    return 1e3 * statistics.median(spans)


# --- the bundle and the freeze ------------------------------------------------


def test_the_bundle_is_the_pinned_commit_clean_and_complete():
    setup, done = _j("setup.result.json"), _j("done.result.json")
    assert setup["sha"].startswith(PIN) and setup["dirty"] == ""
    assert done["rc"] == {
        f"{pf}_{o}": 0 for pf in ("headline_pf", "short_pf") for o in rs.ORDERS
    } | {"summary": 0}
    for pf, _, _ in STEMS:
        for o in rs.ORDERS:
            d = _j(f"{pf}_{o}.json")
            e = d["environment"]
            assert d["complete"] and e["git"] == PIN[:7] and e["git_dirty"] is False
            assert "NVIDIA L4" in e["gpu"]
            assert e["nanoserve_env"]["NANOSERVE_FUSED_ATTN"] == "3"
            assert e["nanoserve_env"]["NANOSERVE_GRAPH_PREFILL"] == "1"
            assert "NANOSERVE_PREFILL_FIRST" not in e["nanoserve_env"]
            assert d["args"]["max_tokens"] == 128 and d["args"]["runs"] == 3
            for cell in d["cells"]:
                assert len(cell["runs"]) == 3
                assert all(
                    r["errors"] == 0
                    and r["requests"] == {8: 32, 32: 64}[cell["concurrency"]]
                    for r in cell["runs"]
                )
    # the summary in the bundle is the one the pinned code builds
    assert json.loads(json.dumps(summ())) == _j("summary.json")


def test_the_run_came_after_the_prediction_was_merged():
    full_history()
    merged = datetime.datetime.fromisoformat(
        git("show", "-s", "--format=%cI", FROZEN_AT).stdout.strip()
    )
    for pf, _, _ in STEMS:
        for o in rs.ORDERS:
            ran = datetime.datetime.fromisoformat(
                _j(f"{pf}_{o}.json")["environment"]["date"]
            )
            assert ran > merged


def test_the_pinned_code_is_the_reviewed_code():
    full_history()
    files = git("diff", "--name-only", PIN, FROZEN_AT).stdout.split()
    assert files and all(
        f.startswith(("docs/", "tests/")) or f == "scripts/l4_pf_serve.py"
        for f in files
    ), files
    assert f'REF = "{PIN}"' in git("show", f"{FROZEN_AT}:scripts/l4_pf_serve.py").stdout


def test_the_prediction_is_the_merged_text():
    full_history()
    merged = git("show", f"{FROZEN_AT}:docs/l4_pf_serve.md").stdout
    assert merged and "## Result" not in merged
    assert DOC.read_text().startswith(merged)


# --- the score ---------------------------------------------------------------


def verdicts() -> dict[str, tuple[str, bool]]:
    s = summ()
    P = {(pf, c): pooled(pf, c) for pf, _, _, c in CELLS}
    L = {(pf, c): last(tc, c) for pf, tc, _, c in CELLS}
    keys = [(pf, c) for pf, _, _, c in CELLS]
    # 1
    d_tps = [pct(P[k]["off"]["mean"], L[k]["mean"]) for k in keys]
    d_ttft = [
        pct(P[k]["off"]["ttft_p50_ms"]["mean"], L[k]["ttft_p50_ms"]["mean"])
        for k in keys
    ]
    v1 = (
        f"tokens/s {min(d_tps):+.1f}% to {max(d_tps):+.1f}%; "
        f"TTFT {min(d_ttft):+.1f}% to {max(d_ttft):+.1f}%",
        all(abs(x) <= 2 for x in d_tps) and all(abs(x) <= 10 for x in d_ttft),
    )
    # 2
    two = [
        P[k]["on"]["waves_by_clusters"].get("2", 0) / P[k]["on"]["waves"] for k in keys
    ]
    gap = [P[k]["off"]["gap_ms_median"] - P[k]["on"]["gap_ms_median"] for k in keys]
    v2 = (
        f"{100 * min(two):.0f}% two clusters; gap {min(gap):.1f} to {max(gap):.1f} ms lower",
        min(two) >= 0.9 and all(40 <= g <= 75 for g in gap),
    )
    # 3
    drop = [-P[k]["on_vs_off"]["ttft_p50_ms_diff"] for k in keys]
    ap3 = [P[k]["on_vs_off"]["latency_apart"]["ttft_p50_ms"] for k in keys]
    v3 = (
        f"{min(drop):.1f} to {max(drop):.1f} ms, apart in all {sum(ap3)}"
        if all(ap3)
        else f"{min(drop):.1f} to {max(drop):.1f} ms, apart in {sum(ap3)}",
        all(40 <= x <= 75 for x in drop) and all(ap3),
    )
    # 4
    tp = [
        pct(P[k]["on"]["tpot_p50_ms"]["mean"], P[k]["off"]["tpot_p50_ms"]["mean"])
        for k in keys
    ]
    v4 = (f"{min(tp):+.2f}% to {max(tp):+.2f}%", all(abs(x) <= 0.5 for x in tp))
    # 5
    r5 = [P[k]["on_vs_off"]["ratio"] for k in keys]
    ap5 = sum(P[k]["on_vs_off"]["apart"] for k in keys)
    v5 = (
        f"{min(r5):.4f} to {max(r5):.4f}, apart in {ap5}",
        all(1.003 <= x <= 1.012 for x in r5) and ap5 >= 3,
    )
    # 6
    dv = {k: P[k]["on_vs_vllm"]["ttft_p50_ms_diff"] for k in keys}
    short8_apart = P[("short_pf", 8)]["on_vs_vllm"]["latency_apart"]["ttft_p50_ms"]
    v6 = (
        f"c8 {dv[('headline_pf', 8)]:+.1f} and {dv[('short_pf', 8)]:+.1f} ms"
        f"{', short apart' if short8_apart else ''}; short c32 {dv[('short_pf', 32)]:+.1f}; "
        f"shared c32 {dv[('headline_pf', 32)]:+.1f}",
        dv[("headline_pf", 8)] < 0
        and dv[("short_pf", 8)] < 0
        and short8_apart
        and abs(dv[("short_pf", 32)]) <= 25
        and 20 <= dv[("headline_pf", 32)] <= 80,
    )
    # 7
    r7 = {k: P[k]["on_vs_vllm"]["ratio"] for k in keys}
    v7 = (
        f"c8 {r7[('headline_pf', 8)]:.3f}, {r7[('short_pf', 8)]:.3f}; "
        f"c32 {r7[('headline_pf', 32)]:.3f}, {r7[('short_pf', 32)]:.3f}",
        all(0.990 <= r7[(pf, 8)] <= 0.999 for pf, _, _ in STEMS)
        and all(1.000 <= r7[(pf, 32)] <= 1.025 for pf, _, _ in STEMS),
    )
    # 8: the rule as reported, rc 0, and the wall time (end_by in minutes)
    reported = all(
        s[pf][str(c)][o]["prefill_first"] == {"vllm": None, "off": False, "on": True}
        for pf, _, _, c in CELLS
        for o in rs.ORDERS
    )
    rc0 = all(v == 0 for v in _j("done.result.json")["rc"].values())
    mins = end_by_minutes()
    v8 = (
        f"as given, rc 0, ended within {mins:.0f} minutes",
        reported and rc0 and mins <= 110,
    )
    return {str(i): v for i, v in enumerate((v1, v2, v3, v4, v5, v6, v7, v8), 1)}


SPAWN = "2026-12-10T06:12+00:00"  # control's record of the spawn, not in the bundle


def end_by_minutes() -> float:
    """An upper bound on the wrapper's wall time: from the spawn to the
    latest the parts' process can have ended. That process started before
    the first compare session (dated to the minute) and ran done.minutes."""
    first = min(
        datetime.datetime.fromisoformat(_j(f"{pf}_{o}.json")["environment"]["date"])
        for pf in ("headline_pf", "short_pf")
        for o in rs.ORDERS
    )
    start = datetime.datetime.fromisoformat(SPAWN)
    return (first - start).total_seconds() / 60 + 1 + _j("done.result.json")["minutes"]


def score_rows() -> list[list[str]]:
    sec = (
        DOC.read_text()
        .split("<!-- pf-score:start -->")[1]
        .split("<!-- pf-score:end -->")[0]
    )
    lines = [x for x in sec.strip().splitlines() if x.startswith("|")][2:]
    return [[c.strip() for c in x.strip("|").split("|")] for x in lines]


def test_every_verdict_and_measured_value_is_recomputed():
    v, rows = verdicts(), score_rows()
    assert [r[0] for r in rows] == [str(i) for i in range(1, 9)]
    for r in rows:
        meas, ok = v[r[0]]
        assert r[2] == meas, (r[0], r[2], meas)
        assert r[3] == ("hit" if ok else "miss"), r[0]
    hits = [k for k, (_, ok) in v.items() if ok]
    assert hits == ["2", "3", "8"]
    assert "Three of eight hit." in result()


def test_the_decision_follows_the_written_rule():
    v, f = verdicts(), result()
    r5 = [pooled(pf, c)["on_vs_off"]["ratio"] for pf, _, _, c in CELLS]
    flip = v["3"][1] and v["4"][1] and all(x >= 1.000 for x in r5)
    assert not flip and v["3"][1] and not v["4"][1] and min(r5) < 1.000
    assert "The rule stays opt-in." in f


# --- tables and figures ----------------------------------------------------------


def cell(x: dict) -> str:
    return f"{x['mean']:.1f} ({x['min']:.1f}–{x['max']:.1f})"


def table_rows(block: str) -> list[list[str]]:
    sec = (
        DOC.read_text()
        .split(f"<!-- {block}:start -->")[1]
        .split(f"<!-- {block}:end -->")[0]
    )
    lines = [x for x in sec.strip().splitlines() if x.startswith("|")][2:]
    return [[c.strip() for c in x.strip("|").split("|")] for x in lines]


def test_the_ttft_table():
    want = []
    for pf, _, name, c in CELLS:
        p = pooled(pf, c)
        want.append(
            [
                name,
                str(c),
                cell(p["off"]["ttft_p50_ms"]),
                cell(p["on"]["ttft_p50_ms"]),
                f"{-p['on_vs_off']['ttft_p50_ms_diff']:.1f}",
                cell(p["vllm"]["ttft_p50_ms"]),
                f"{p['on_vs_vllm']['ttft_p50_ms_diff']:+.1f}",
            ]
        )
    assert table_rows("pf-ttft") == want


def test_the_throughput_table():
    want = []
    for pf, _, name, c in CELLS:
        p = pooled(pf, c)
        want.append(
            [
                name,
                str(c),
                cell(p["off"]),
                cell(p["on"]),
                cell(p["vllm"]),
                f"{p['on_vs_off']['ratio']:.4f}",
                f"{p['on_vs_vllm']['ratio']:.3f}",
                cell(p["off"]["tpot_p50_ms"]).split(" ")[0],
                cell(p["on"]["tpot_p50_ms"]).split(" ")[0],
            ]
        )
    assert table_rows("pf-tps") == want


def test_the_tail_table_and_the_one_step_reading():
    want, f = [], result()
    for pf, _, name, c in CELLS:
        off = decode_tail(pf, c, rs.NANOSERVE_PREFIX)
        on = decode_tail(pf, c, ON)
        # rule on spends 128 step-times after the last first token, rule off 127
        assert abs(on / 128 - off / 127) < 0.05
        want.append(
            [
                name,
                str(c),
                f"{off:.1f}",
                f"{on:.1f}",
                f"{on - off:.1f}",
                f"{off / 127:.2f}",
                f"{on / 128:.2f}",
            ]
        )
    assert table_rows("pf-tail") == want
    diffs = [
        abs(
            decode_tail(pf, c, ON) / 128 - decode_tail(pf, c, rs.NANOSERVE_PREFIX) / 127
        )
        for pf, _, _, c in CELLS
    ]
    assert max(diffs) < 0.05 and "agree within 0.05 ms in every cell" in f
    # one step over the 127 tokens after the first
    tp = [
        pct(
            pooled(pf, c)["on"]["tpot_p50_ms"]["mean"],
            pooled(pf, c)["off"]["tpot_p50_ms"]["mean"],
        )
        for pf, _, _, c in CELLS
    ]
    assert (
        all(abs(x - 100 / 127) < 0.05 for x in tp)
        and f"one step over 127 tokens is the {100 / 127:.1f}%" in f
    )


def test_the_result_prose():
    f = result()
    # rule-off's earliest row ends with the rest
    lag = []
    for pf, _, _, c in CELLS:
        for o in rs.ORDERS:
            for r in rs.runs_of(_j(f"{pf}_{o}.json"), rs.NANOSERVE_PREFIX, c):
                ss = sorted(r["samples"], key=lambda x: x["t_send"])
                for i in range(len(ss) // c):
                    w = ss[i * c : (i + 1) * c]
                    first = min(w, key=lambda x: x["t_first"])
                    lag.append(1e3 * (max(x["t_end"] for x in w) - first["t_end"]))
    assert f"within {max(lag):.0f} ms of the wave's last request" in f
    a = json.loads((ROOT / "results" / "l4_admit" / "admitprof.json").read_text())
    S = {(x["workload"], x["c"], x["prefill_first"]): x for x in a["burst_summary"]}
    drops = [
        S[(wl, c, False)]["ttft_p50_ms_mean"] - S[(wl, c, True)]["ttft_p50_ms_mean"]
        for wl in ("short", "shared-prefix")
        for c in (8, 32)
    ]
    assert f"in-process ({min(drops):.1f} to {max(drops):.1f} ms)" in f
    p = pooled("headline_pf", 32)
    assert (
        f"{p['on_vs_off']['ttft_p50_ms_diff'] * -1:.1f} ms of the {p['off_vs_vllm']['ttft_p50_ms_diff']:.1f} ms"
        in f
    )
    assert all(
        pooled(pf, c)[k]["gpu"]["throttle_seen"] == ["sw_power_cap"]
        and pooled(pf, c)[k]["gpu"]["runs_slowed"] == 6
        for pf, _, _, c in CELLS
        for k in ("vllm", "off", "on")
    )
    assert "in all 72 runs" in f
    sess = [
        _j(f"{pf}_{o}.result.json")["minutes"]
        for pf in ("headline_pf", "short_pf")
        for o in rs.ORDERS
    ]
    assert sess == sorted(sess)
    lens = [b - a for a, b in zip([0.0, *sess], sess)]
    assert f"{min(lens[1:]):.1f} to {max(lens):.1f} minutes" in f
    assert f"{_j('setup.result.json')['minutes']:.1f} minutes of setup" in f
    # Limits: the session-to-session spread and the spawn record
    d_ttft = [
        pct(
            pooled(pf, c)["off"]["ttft_p50_ms"]["mean"],
            last(tc, c)["ttft_p50_ms"]["mean"],
        )
        for pf, tc, _, c in CELLS
    ]
    assert (
        f"Rule-off TTFT was {min(d_ttft):.1f}% to {max(d_ttft):.1f}% above the last session's"
        in f
    )
    assert f"control's spawn record ({SPAWN[11:16]} UTC)" in f
    first = min(
        _j(f"{pf}_{o}.json")["environment"]["date"]
        for pf in ("headline_pf", "short_pf")
        for o in rs.ORDERS
    )
    assert first.endswith("+00:00")
    assert f"first session started at {first[11:16]} UTC on {first[:10]}" in f
    full_history()
    merged = git("show", "-s", "--format=%cI", FROZEN_AT).stdout.strip()
    m = datetime.datetime.fromisoformat(merged).astimezone(datetime.timezone.utc)
    assert f"(`{FROZEN_AT[:7]}`, {m:%H:%M} UTC)" in f
