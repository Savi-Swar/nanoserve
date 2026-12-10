"""The packed-prefill and idle-step run's result (docs/l4_packed.md#result):
the bundle is the pinned commit's, the prediction above it is the merged
text, and every verdict, table row and figure is recomputed from
results/l4_packed (and, for the in-process comparison, results/l4_admit)."""

from __future__ import annotations

import datetime
import json
import math
import pathlib
import statistics
import subprocess

import pytest

from bench import repro_summary as rs

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "l4_packed.md"
RUN = ROOT / "results" / "l4_packed"
LAST = ROOT / "results" / "l4_pf_serve"
ADMIT = ROOT / "results" / "l4_admit" / "admitprof.json"
FROZEN_AT = "828474c0656b"  # the merge that published the prediction
HEAD_OF_PREDICTION = "3f2074298c4e"  # its last commit
PIN = "486445f7b869"  # the commit the run measured
SPAWN = "2026-12-10T09:22+00:00"  # control's record of the spawn, not in the bundle
STEMS = (
    ("headline_ps", "headline_pf", "shared prefix"),
    ("short_ps", "short_pf", "short prompts"),
)
CELLS = [(ps, pf, name, c) for ps, pf, name in STEMS for c in (8, 32)]
SESSIONS = [f"{ps}_{o}" for ps, _, _ in STEMS for o in rs.ORDERS]


def _j(name: str):
    return json.loads((RUN / name).read_text())


def summ() -> dict:
    return rs.build(str(RUN))


def pooled(ps: str, c: int) -> dict:
    return summ()[ps][str(c)]["pooled"]


def last_on(pf: str, c: int) -> dict:
    return json.loads((LAST / "summary.json").read_text())[pf][str(c)]["pooled"]["on"]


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


def tail(ps: str, c: int, server: str) -> float:
    """Median over the waves of the time from the wave's last first token to
    its last finished request, in ms (waves in send order)."""
    spans = []
    for o in rs.ORDERS:
        for r in rs.runs_of(_j(f"{ps}_{o}.json"), server, c):
            s = sorted(r["samples"], key=lambda x: x["t_send"])
            for i in range(len(s) // c):
                w = s[i * c : (i + 1) * c]
                spans.append(max(x["t_end"] for x in w) - max(x["t_first"] for x in w))
    return 1e3 * statistics.median(spans)


def split(which: str, path: str, B: int) -> dict:
    d = _j("admitprof_packed.json") if which == "new" else json.loads(ADMIT.read_text())
    (r,) = [r for r in d["split"] if r["path"] == path and r["B"] == B]
    return r


def kernels(r: dict, *names: str) -> float:
    return sum(
        k["gpu_ms"] for k in r["top_kernels"] if any(n in k["kernel"] for n in names)
    )


def attn(r: dict) -> float:
    return kernels(r, "fmha")


def copies(r: dict) -> float:
    return kernels(r, "direct_copy", "CatArrayBatchedCopy")


def gemm(r: dict) -> float:
    """GEMM ms without attention: the admission run's profiler filed the
    attention kernel under GEMM (attention_ms 0, docs/l4_admit.md)."""
    return r["gemm_ms"] - attn(r) if r["attention_ms"] == 0 else r["gemm_ms"]


def admit_change(path: str, B: int) -> float:
    return pct(
        split("new", path, B)["admit_ms_median"],
        split("old", path, B)["admit_ms_median"],
    )


# --- the bundle and the freeze ------------------------------------------------


def test_the_bundle_is_the_pinned_commit_clean_and_complete():
    setup, done = _j("setup.result.json"), _j("done.result.json")
    assert setup["sha"].startswith(PIN) and setup["dirty"] == ""
    assert "NVIDIA L4" in setup["nvidia_smi"]
    assert done["rc"] == {s: 0 for s in SESSIONS} | {
        "admitprof_packed": 0,
        "summary": 0,
    }
    prof = _j("admitprof_packed.result.json")
    assert prof["rc"] == 0 and prof["env"]["NANOSERVE_PACKED_PREFILL"] == "1"
    a = _j("admitprof_packed.json")["environment"]
    assert a["git"] == PIN[:7] and a["git_dirty"] is False and a["gpu"] == "NVIDIA L4"
    for s in SESSIONS:
        d = _j(f"{s}.json")
        e = d["environment"]
        assert d["complete"] and e["git"] == PIN[:7] and e["git_dirty"] is False
        assert "NVIDIA L4" in e["gpu"]
        assert e["nanoserve_env"]["NANOSERVE_FUSED_ATTN"] == "3"
        assert e["nanoserve_env"]["NANOSERVE_GRAPH_PREFILL"] == "1"
        for flag in ("PREFILL_FIRST", "PACKED_PREFILL", "SKIP_IDLE_STEP"):
            assert f"NANOSERVE_{flag}" not in e["nanoserve_env"]
        assert d["args"]["max_tokens"] == 128 and d["args"]["runs"] == 3
        for cell in d["cells"]:
            assert len(cell["runs"]) == 3
            assert all(
                r["errors"] == 0
                and r["requests"] == {8: 32, 32: 64}[cell["concurrency"]]
                for r in cell["runs"]
            )
    # the summary in the bundle is the one this code builds from the files
    assert json.loads(json.dumps(summ())) == _j("summary.json")


def test_the_run_came_after_the_prediction_was_merged():
    full_history()
    merged = datetime.datetime.fromisoformat(
        git("show", "-s", "--format=%cI", FROZEN_AT).stdout.strip()
    )
    dates = [_j(f"{s}.json")["environment"]["date"] for s in SESSIONS]
    dates.append(_j("admitprof_packed.json")["environment"]["date"])
    assert all(datetime.datetime.fromisoformat(d) > merged for d in dates)
    assert datetime.datetime.fromisoformat(SPAWN) >= merged.replace(second=0)


def test_the_pinned_code_is_the_reviewed_code():
    full_history()
    assert (
        git("merge-base", "--is-ancestor", HEAD_OF_PREDICTION, FROZEN_AT).returncode
        == 0
    )
    files = git("diff", "--name-only", PIN, FROZEN_AT).stdout.split()
    assert files and all(
        f.startswith(("docs/", "tests/")) or f == "scripts/l4_packed.py" for f in files
    ), files
    assert f'REF = "{PIN}"' in git("show", f"{FROZEN_AT}:scripts/l4_packed.py").stdout


def test_the_prediction_is_the_merged_text():
    full_history()
    merged = git("show", f"{FROZEN_AT}:docs/l4_packed.md").stdout
    assert merged and "## Result" not in merged
    assert DOC.read_text().startswith(merged)


# --- the score ---------------------------------------------------------------


def end_by_minutes() -> float:
    """An upper bound on the wrapper's wall time: from the spawn to the
    latest the parts' process can have ended. That process started before
    its first part (dated to the minute) and ran done.minutes."""
    first = datetime.datetime.fromisoformat(
        _j("admitprof_packed.json")["environment"]["date"]
    )
    assert all(
        datetime.datetime.fromisoformat(_j(f"{s}.json")["environment"]["date"]) > first
        for s in SESSIONS
    )
    start = datetime.datetime.fromisoformat(SPAWN)
    return (first - start).total_seconds() / 60 + 1 + _j("done.result.json")["minutes"]


def verdicts() -> dict[str, tuple[str, bool]]:
    s = summ()
    keys = [(ps, c) for ps, _, _, c in CELLS]
    P = {k: pooled(*k) for k in keys}
    L = {(ps, c): last_on(pf, c) for ps, pf, _, c in CELLS}
    # 1
    d_tps = [pct(P[k]["pf"]["mean"], L[k]["mean"]) for k in keys]
    d_ttft = [
        pct(P[k]["pf"]["ttft_p50_ms"]["mean"], L[k]["ttft_p50_ms"]["mean"])
        for k in keys
    ]
    v1 = (
        f"tokens/s {min(d_tps):+.1f}% to {max(d_tps):+.1f}%; "
        f"TTFT {min(d_ttft):+.1f}% to {max(d_ttft):+.1f}%",
        all(abs(x) <= 2 for x in d_tps) and all(abs(x) <= 15 for x in d_ttft),
    )
    # 2
    T = {k: (tail(*k, rs.PF), tail(*k, rs.PS)) for k in keys}
    shorter = [a - b for a, b in T.values()]
    per = [abs(b / 127 - a / 128) for a, b in T.values()]
    v2 = (
        f"{min(shorter):.1f} to {max(shorter):.1f} ms shorter; per step within {max(per):.2f} ms",
        all(50 <= x <= 75 for x in shorter) and max(per) <= 0.5,
    )
    # 3
    tp = [
        -pct(P[k]["ps"]["tpot_p50_ms"]["mean"], P[k]["pf"]["tpot_p50_ms"]["mean"])
        for k in keys
    ]
    ap3 = [P[k]["ps_vs_pf"]["latency_apart"]["tpot_p50_ms"] for k in keys]
    v3 = (
        f"{min(tp):.2f}% to {max(tp):.2f}% below, apart in all {sum(ap3)}"
        if all(ap3)
        else f"{min(tp):.2f}% to {max(tp):.2f}% below, apart in {sum(ap3)}",
        all(0.5 <= x <= 1.1 for x in tp) and all(ap3),
    )
    # 4
    d4 = {k: P[k]["ps_vs_pf"]["ttft_p50_ms_diff"] for k in keys}
    a4 = {k: P[k]["ps_vs_pf"]["latency_apart"]["ttft_p50_ms"] for k in keys}
    sh, sp = ("short_ps", 32), ("headline_ps", 32)
    v4 = (
        f"short c32 {d4[sh]:+.1f}{' (apart)' if a4[sh] else ''}; "
        f"shared c32 {d4[sp]:+.1f}{' (apart)' if a4[sp] else ''}; "
        f"shared c8 {d4[('headline_ps', 8)]:+.1f}; short c8 {d4[('short_ps', 8)]:+.1f}",
        -70 <= d4[sh] <= -25
        and a4[sh]
        and -120 <= d4[sp] <= -60
        and a4[sp]
        and -25 <= d4[("headline_ps", 8)] <= 0
        and abs(d4[("short_ps", 8)]) <= 10,
    )
    # 5
    r5 = {k: P[k]["ps_vs_pf"]["ratio"] for k in keys}
    ap5 = sum(P[k]["ps_vs_pf"]["apart"] for k in keys)
    v5 = (
        f"c8 {r5[('headline_ps', 8)]:.4f}, {r5[('short_ps', 8)]:.4f}; "
        f"c32 {r5[('headline_ps', 32)]:.4f}, {r5[('short_ps', 32)]:.4f}; apart in {ap5}",
        all(
            (1.005 <= r5[k] <= 1.013) if k[1] == 8 else (1.008 <= r5[k] <= 1.025)
            for k in keys
        )
        and ap5 >= 3,
    )
    # 6
    dv = {k: P[k]["ps_vs_vllm"]["ttft_p50_ms_diff"] for k in keys}
    rv = {k: P[k]["ps_vs_vllm"]["ratio"] for k in keys}
    v6 = (
        f"c8 {dv[('headline_ps', 8)]:+.1f} and {dv[('short_ps', 8)]:+.1f} ms; "
        f"short c32 {dv[sh]:+.1f}; shared c32 {dv[sp]:+.1f}; "
        f"tokens/s c8 {rv[('headline_ps', 8)]:.3f}, {rv[('short_ps', 8)]:.3f}, "
        f"c32 {rv[sp]:.3f}, {rv[sh]:.3f}",
        dv[("headline_ps", 8)] < 0
        and dv[("short_ps", 8)] < 0
        and dv[sh] <= 10
        and abs(dv[sp]) <= 40
        and all(
            (0.990 <= rv[k] <= 1.002) if k[1] == 8 else (1.008 <= rv[k] <= 1.035)
            for k in keys
        ),
    )
    # 7
    m31, h31, h7 = (
        split("new", p, b)["admit_ms_median"]
        for p, b in (("miss", 31), ("hit", 31), ("hit", 7))
    )
    v7 = (
        f"miss 31 {m31:.1f}, hit 31 {h31:.1f}, hit 7 {h7:.1f}",
        185 <= m31 <= 220 and 150 <= h31 <= 205 and 88 <= h7 <= 102,
    )
    # 8
    ch = {k: admit_change(*k) for k in (("miss", 1), ("miss", 7), ("hit", 1))}
    v8 = (
        f"miss 1 {ch[('miss', 1)]:+.2f}%, miss 7 {ch[('miss', 7)]:+.2f}%, "
        f"hit 1 {ch[('hit', 1)]:+.2f}%",
        all(abs(x) <= 7 for x in ch.values()),
    )
    # 9
    g = split("new", "hit", 31)["phases_ms"]["gather"]
    v9 = (f"{g:.1f} ms", g <= 5)
    # 10: the flags as reported, rc 0, and the wall time
    want = {
        "vllm": dict.fromkeys(rs.PS_INFO),
        "pf": {"prefill_first": True, "packed_prefill": False, "skip_idle_step": False},
        "ps": {"prefill_first": True, "packed_prefill": True, "skip_idle_step": True},
    }
    reported = all(
        s[ps][str(c)][o]["flags"] == want for ps, _, _, c in CELLS for o in rs.ORDERS
    )
    rc0 = all(v == 0 for v in _j("done.result.json")["rc"].values())
    mins = end_by_minutes()
    v10 = (
        f"as given, rc 0, ended within {math.ceil(mins)} minutes",
        reported and rc0 and mins <= 115,
    )
    vs = (v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    return {str(i): v for i, v in enumerate(vs, 1)}


def table_rows(block: str) -> list[list[str]]:
    sec = (
        DOC.read_text()
        .split(f"<!-- {block}:start -->")[1]
        .split(f"<!-- {block}:end -->")[0]
    )
    lines = [x for x in sec.strip().splitlines() if x.startswith("|")][2:]
    return [[c.strip() for c in x.strip("|").split("|")] for x in lines]


def test_every_verdict_and_measured_value_is_recomputed():
    v, rows = verdicts(), table_rows("ps-score")
    assert [r[0] for r in rows] == [str(i) for i in range(1, 11)]
    for r in rows:
        meas, ok = v[r[0]]
        assert r[2] == meas, (r[0], r[2], meas)
        assert r[3] == ("hit" if ok else "miss"), r[0]
    hits = [k for k, (_, ok) in v.items() if ok]
    assert hits == ["1", "2", "3", "10"]
    assert "Four of ten hit." in result()


def test_the_near_misses_are_stated_exactly():
    f = result()
    r = pooled("headline_ps", 32)["ps_vs_pf"]["ratio"]
    assert 1.0079 < r < 1.008 and f"is {r:.5f}, under the 1.008 floor" in f
    m7 = admit_change("miss", 7)
    assert -7.1 < m7 < -7.0 and f"it was {-m7:.2f}% faster here" in f
    # the batch of 7 misses took the captured graph in both runs
    for w in ("new", "old"):
        ph = split(w, "miss", 7)["phases_ms"]
        assert ph["forward_graph"] > 0 and "forward_eager" not in ph


def test_the_decision_follows_the_written_rule():
    v, f = verdicts(), result()
    assert v["2"][1] and v["3"][1]
    assert (
        "the skip becomes the default, and the prefill-first rule with it, in one PR"
        in f
    )
    short8 = pooled("short_ps", 8)["ps_vs_pf"]["ttft_p50_ms_diff"]
    packing = v["4"][1] and short8 <= 10 and v["8"][1]
    assert not packing and "packing stays opt-in" in f
    assert "the README's 7B L4 rows do not move to `ps` figures" in f


# --- tables and figures ----------------------------------------------------------


def cell(x: dict) -> str:
    return f"{x['mean']:.1f} ({x['min']:.1f}–{x['max']:.1f})"


def yn(b: bool) -> str:
    return "yes" if b else "no"


def test_the_ttft_table():
    want = []
    for ps, _, name, c in CELLS:
        p = pooled(ps, c)
        want.append(
            [
                name,
                str(c),
                cell(p["pf"]["ttft_p50_ms"]),
                cell(p["ps"]["ttft_p50_ms"]),
                f"{p['ps_vs_pf']['ttft_p50_ms_diff']:+.1f}",
                yn(p["ps_vs_pf"]["latency_apart"]["ttft_p50_ms"]),
                cell(p["vllm"]["ttft_p50_ms"]),
                f"{p['ps_vs_vllm']['ttft_p50_ms_diff']:+.1f}",
            ]
        )
    assert table_rows("ps-ttft") == want


def test_the_throughput_table_and_the_vllm_reading():
    want = []
    for ps, _, name, c in CELLS:
        p = pooled(ps, c)
        want.append(
            [
                name,
                str(c),
                cell(p["pf"]),
                cell(p["ps"]),
                cell(p["vllm"]),
                f"{p['ps_vs_pf']['ratio']:.4f}",
                f"{p['ps_vs_vllm']['ratio']:.3f}",
                yn(p["ps_vs_vllm"]["apart"]),
                f"{p['pf']['tpot_p50_ms']['mean']:.2f}",
                f"{p['ps']['tpot_p50_ms']['mean']:.2f}",
            ]
        )
    assert table_rows("ps-tps") == want
    f = result()
    p = pooled("short_ps", 32)
    assert p["ps_vs_vllm"]["apart"] and p["ps"]["min"] > p["vllm"]["max"]
    assert (
        f"`ps` serves {pct(p['ps']['mean'], p['vllm']['mean']):.1f}% more tokens/s than vLLM"
        in f
    )
    assert (
        f"its slowest run ({p['ps']['min']:.1f}) beat vLLM's fastest ({p['vllm']['max']:.1f})"
        in f
    )
    q = pooled("headline_ps", 32)
    assert not q["ps_vs_vllm"]["apart"]
    assert (
        f"the {pct(q['ps']['mean'], q['vllm']['mean']):.1f}% lead is inside the noise"
        in f
    )
    behind = [
        -pct(pooled(ps, 8)["ps"]["mean"], pooled(ps, 8)["vllm"]["mean"])
        for ps, _, _ in STEMS
    ]
    assert all(pooled(ps, 8)["ps_vs_vllm"]["apart"] for ps, _, _ in STEMS)
    assert (
        f"{min(behind):.1f}% to {max(behind):.1f}% behind, with the ranges apart" in f
    )
    # short prompts: below vLLM's mean at both concurrencies, apart only at 8
    assert all(
        pooled("short_ps", c)["ps_vs_vllm"]["ttft_p50_ms_diff"] < 0 for c in (8, 32)
    )
    assert not pooled("short_ps", 32)["ps_vs_vllm"]["latency_apart"]["ttft_p50_ms"]
    assert f"trails vLLM by {q['ps_vs_vllm']['ttft_p50_ms_diff']:.1f} ms" in f


def test_the_tail_table():
    want = []
    for ps, _, name, c in CELLS:
        a, b = tail(ps, c, rs.PF), tail(ps, c, rs.PS)
        want.append(
            [
                name,
                str(c),
                f"{a:.1f}",
                f"{b:.1f}",
                f"{a - b:.1f}",
                f"{a / 128:.2f}",
                f"{b / 127:.2f}",
            ]
        )
    assert table_rows("ps-tail") == want


def test_the_summary_paragraph():
    f = result()
    keys = [(ps, c) for ps, _, _, c in CELLS]
    r = {k: pooled(*k)["ps_vs_pf"]["ratio"] for k in keys}
    rest = [r[k] for k in keys if k != ("short_ps", 32)]
    assert (
        f"Tokens/s rose {100 * (min(rest) - 1):.2f}% to {100 * (max(rest) - 1):.2f}% in the three cells"
        in f
    )
    assert f"and {100 * (r[('short_ps', 32)] - 1):.2f}% on short prompts at 32" in f
    tp = [
        -pct(
            pooled(*k)["ps"]["tpot_p50_ms"]["mean"],
            pooled(*k)["pf"]["tpot_p50_ms"]["mean"],
        )
        for k in keys
    ]
    assert (
        all(abs(x - 0.8) < 0.05 for x in tp)
        and "fell by the 0.8% the rule had added" in f
    )
    d = {k: -pooled(*k)["ps_vs_pf"]["ttft_p50_ms_diff"] for k in keys}
    assert (
        f"time to first token fell {d[('short_ps', 32)]:.1f} ms with the ranges apart"
        in f
    )
    assert f"On shared prefix at 32 it fell {d[('headline_ps', 32)]:.1f} ms" in f
    o, n = split("old", "hit", 31), split("new", "hit", 31)
    assert (
        f"lost {gemm(o) - gemm(n):.0f} ms of GEMM and gained {attn(n) - attn(o):.0f} ms of attention"
        in f
    )


def test_the_in_process_tables_and_prose():
    rows = [
        ("miss", 31, "yes"),
        ("hit", 31, "yes"),
        ("hit", 7, "yes"),
        ("miss", 1, "no"),
        ("miss", 7, "no (captured graph)"),
        ("hit", 1, "no"),
    ]
    want = [
        [
            p,
            str(b),
            runs,
            f"{split('old', p, b)['admit_ms_median']:.1f}",
            f"{split('new', p, b)['admit_ms_median']:.1f}",
            f"{admit_change(p, b):+.2f}%",
        ]
        for p, b, runs in rows
    ]
    assert table_rows("ps-admit") == want

    def arrow(a, b):
        return f"{a:.1f} → {b:.1f}"

    want = []
    for p in ("miss", "hit"):
        o, n = split("old", p, 31), split("new", p, 31)
        gather = (
            arrow(o["phases_ms"]["gather"], n["phases_ms"]["gather"])
            if p == "hit"
            else "–"
        )
        assert p == "hit" or "gather" not in n["phases_ms"]
        want.append(
            [
                p,
                "31",
                arrow(gemm(o), gemm(n)),
                arrow(attn(o), attn(n)),
                arrow(copies(o), copies(n)),
                gather,
                arrow(o["admit_ms_median"], n["admit_ms_median"]),
            ]
        )
    assert table_rows("ps-split") == want

    f = result()
    o, n = split("old", "miss", 31), split("new", "miss", 31)
    assert (
        attn(o) > 0
        and o["attention_ms"] == 0
        and abs(n["attention_ms"] - attn(n)) < 0.01
    )
    assert f"GEMM time fell {gemm(o) - gemm(n):.1f} ms" in f
    assert round(o["gemm_ms"] / 6) == 35 and "one tile in six (35 ms)" in f
    assert f"attention grew {attn(n) - attn(o):.1f} ms" in f
    assert f"the {-admit_change('miss', 31):.2f}% drop in admission time" in f
    o, n = split("old", "hit", 31), split("new", "hit", 31)
    assert f"On the hit path GEMM time fell {gemm(o) - gemm(n):.1f} ms" in f
    assert f"but attention grew {attn(n) - attn(o):.1f} ms" in f
    took = 100 * (attn(n) - attn(o)) / (gemm(o) - gemm(n))
    assert f"it took back {took:.0f}% of the GEMM saving" in f
    # the shapes: one packed row against the 31 padded ones
    suf = [p - c for p, c in zip(n["prompt_tokens"], n["cached_tokens"])]
    q, keys = sum(suf), sum(set(n["cached_tokens"])) + sum(suf)
    assert (q, keys) == (368, 1024)
    padded = len(suf) * max(suf) * (max(n["cached_tokens"]) + max(suf))
    assert (max(suf), max(n["cached_tokens"]) + max(suf)) == (16, 352)
    assert f"{q * keys / 1e3:.1f}k query-key pairs" in f
    assert f"the 31 padded rows held {padded / 1e3:.1f}k" in f
    assert (
        f"takes {attn(n) / attn(o):.1f} times as long for {q * keys / padded:.1f} times the pairs"
        in f
    )
    assert (
        f"The copies fell {copies(o) - copies(n):.1f} ms, not most of {copies(o):.1f}"
        in f
    )
    g1 = split("new", "hit", 1)["phases_ms"]["gather"]
    assert (
        f"took {n['phases_ms']['gather']:.1f} ms against {g1:.1f} ms for one at batch 1"
        in f
    )
    saved = o["admit_ms_median"] - n["admit_ms_median"]
    card = -admit_change("miss", 7) / 100 * o["admit_ms_median"]
    assert card < saved < card + 1.5
    assert (
        f"{-admit_change('miss', 7):.2f}% of the hit batch's old {o['admit_ms_median']:.1f} ms "
        f"is {card:.1f} ms, nearly all of the {saved:.1f} ms it saved in process"
    ) in f
    assert (
        f"The served shared-prefix TTFT moved {-pooled('headline_ps', 32)['ps_vs_pf']['ttft_p50_ms_diff']:.1f} ms"
        in f
    )
    ps = pooled("headline_ps", 32)["ps"]["ttft_p50_ms"]
    assert (
        f"`ps`'s runs there spread over {ps['max'] - ps['min']:.1f} ms "
        f"({ps['min']:.1f} to {ps['max']:.1f})" in f
    )
    assert saved < ps["max"] - ps["min"]


def test_the_card_reading_of_item_8():
    f = result()
    o, n = split("old", "miss", 7), split("new", "miss", 7)
    assert sorted(k["kernel"] for k in o["top_kernels"]) == sorted(
        k["kernel"] for k in n["top_kernels"]
    )
    assert len(n["top_kernels"]) == 12 and "the same 12 top kernels" in f
    assert o["kernels_per_admit"] == n["kernels_per_admit"] == 1422
    assert "1,422 kernels per admission in both runs" in f
    go = json.loads(ADMIT.read_text())["gpu_split"]
    gn = _j("admitprof_packed.json")["gpu_split"]
    assert (
        f"mean SM clock was {gn['sm_mhz_mean']:,.0f} MHz against {go['sm_mhz_mean']:,.0f} "
        f"({pct(gn['sm_mhz_mean'], go['sm_mhz_mean']):.1f}% higher), at most "
        f"{gn['temp_c_max']:.1f} C against {go['temp_c_max']:.1f}" in f
    )
    assert "That this is the card instance and not the change is an inference" in f


def test_the_run_paragraph():
    f = result()
    assert all(
        pooled(ps, c)[k]["gpu"]["throttle_seen"] == ["sw_power_cap"]
        and pooled(ps, c)[k]["gpu"]["runs_slowed"] == 6
        for ps, _, _, c in CELLS
        for k in ("vllm", "pf", "ps")
    )
    assert "in all 72 runs" in f
    parts = ["admitprof_packed", *SESSIONS]
    mins = sorted(_j(f"{p}.result.json")["minutes"] for p in parts)
    assert mins[0] == _j("admitprof_packed.result.json")["minutes"]
    lens = [b - a for a, b in zip(mins, mins[1:])]
    assert f"It took {mins[0]:.1f} minutes" in f
    assert f"took {min(lens):.1f} to {max(lens):.1f} minutes each" in f
    assert f"{_j('done.result.json')['minutes']:.1f} minutes for all parts" in f
    assert f"after {_j('setup.result.json')['minutes']:.1f} minutes of setup" in f
    first = _j("admitprof_packed.json")["environment"]["date"]
    assert first.endswith("+00:00")
    assert f"started at {first[11:16]} UTC on {first[:10]}" in f
    assert f"control's spawn record ({SPAWN[11:16]} UTC)" in f
    full_history()
    merged = git("show", "-s", "--format=%cI", FROZEN_AT).stdout.strip()
    m = datetime.datetime.fromisoformat(merged).astimezone(datetime.timezone.utc)
    assert f"(`{FROZEN_AT[:7]}`, {m:%H:%M} UTC)" in f
