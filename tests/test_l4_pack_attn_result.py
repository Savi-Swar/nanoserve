"""The per-prompt attention run's result (docs/l4_pack_attn.md#result): the
bundle is the pinned commit's, the prediction above it is the merged text,
and every verdict, table and figure is recomputed from results/l4_pack_attn
and, for item 1, results/l4_packed."""

from __future__ import annotations

import datetime
import json
import pathlib
import subprocess

import pytest

from bench import repro_summary as rs
from tests.test_readme_numbers import directed

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "l4_pack_attn.md"
RUN = ROOT / "results" / "l4_pack_attn"
LAST = ROOT / "results" / "l4_packed" / "summary.json"
FROZEN_AT = "a6faeceab373"  # the merge that published the prediction
HEAD_OF_PREDICTION = "59b8fcffd4ba"  # its last commit
PIN = "616af1c4e4d9"  # the commit the run measured
SPAWN = "2026-12-10T15:25:05+00:00"  # control's record of the spawn, not in the bundle
STEMS = (
    ("headline_pp", "headline_ps", "shared prefix"),
    ("short_pp", "short_ps", "short prompts"),
)
VIEWS = (
    ("vllm_first", "vLLM first"),
    ("nanoserve_first", "nanoserve first"),
    ("pooled", "pooled"),
)
SESSIONS = [f"{pp}_{o}" for pp, _, _ in STEMS for o in rs.ORDERS]
ARMS = ("d1", "pp1", "pp2", "d2")
PAIRS = (("d1", "pp1"), ("d2", "pp2"))
PATHS = (("miss", 1), ("miss", 7), ("miss", 31), ("hit", 1), ("hit", 7), ("hit", 31))
MISSED = (2, 4, 5, 8)


def _j(name: str):
    return json.loads((RUN / name).read_text())


def summ() -> dict:
    return rs.build(str(RUN))


def cell(pp: str, c: int, view: str) -> dict:
    return summ()[pp][str(c)][view]


def flat(text: str | None = None) -> str:
    return " ".join((DOC.read_text() if text is None else text).split())


def result() -> str:
    return flat(DOC.read_text().split("## Result", 1)[1])


def block(name: str) -> str:
    text = DOC.read_text()
    return text.split(f"<!-- {name}:start -->\n", 1)[1].split(
        f"<!-- {name}:end -->", 1
    )[0]


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)


def full_history():
    if git("rev-parse", "--is-shallow-repository").stdout.strip() != "false":
        pytest.skip("needs the full history")


def split(arm: str, path: str, B: int) -> dict:
    (r,) = [
        r
        for r in _j(f"admitprof_{arm}.json")["split"]
        if (r["path"], r["B"]) == (path, B)
    ]
    return r


def admit(arm: str, path: str, B: int) -> float:
    return split(arm, path, B)["admit_ms_median"]


def ratio(pair: tuple[str, str], path: str, B: int) -> float:
    d, p = pair
    return admit(p, path, B) / admit(d, path, B)


def kernels(r: dict, *names: str) -> float:
    """GPU ms of the named kernels among the profile's top 12."""
    return sum(
        k["gpu_ms"] for k in r["top_kernels"] if any(n in k["kernel"] for n in names)
    )


def rng(xs, f="{:+.1f}") -> str:
    lo, hi = min(xs), max(xs)
    return (
        f.format(lo)
        if f.format(lo) == f.format(hi)
        else f"{f.format(lo)} to {f.format(hi)}"
    )


def mm(x: dict) -> str:
    return f"{x['mean']:.1f} ({x['min']:.1f}–{x['max']:.1f})"


def yn(b: bool) -> str:
    return "yes" if b else "no"


def views(pp: str, c: int):
    return [cell(pp, c, v) for v, _ in VIEWS]


# --- the score ---------------------------------------------------------------

B5 = {
    ("short_pp", 32): (-45, -20, True),
    ("headline_pp", 32): (-60, -15, False),
    ("headline_pp", 8): (-15, 15, False),
    ("short_pp", 8): (-10, 10, False),
}


def items() -> dict[int, tuple[bool, str]]:
    """Each item of the prediction: whether it holds (in each order, pooled
    and in each pair) and the measured figures the score table shows."""
    last = json.loads(LAST.read_text())
    out = {}
    # 1
    v_tps, d_ttft = [], []
    for pp, ps, _ in STEMS:
        for c in (8, 32):
            lp = last[ps][str(c)]["pooled"]
            for x in views(pp, c):
                v_tps.append(100 * (x["vllm"]["mean"] / lp["vllm"]["mean"] - 1))
                d_ttft.append(
                    100
                    * (
                        x["d"]["ttft_p50_ms"]["mean"] / lp["pf"]["ttft_p50_ms"]["mean"]
                        - 1
                    )
                )
    out[1] = (
        all(abs(t) <= 2 for t in v_tps) and all(abs(t) <= 15 for t in d_ttft),
        f"vLLM tokens/s {rng(v_tps, '{:+.2f}%')}; `d` TTFT {rng(d_ttft, '{:+.1f}%')}",
    )
    # 2-4, in process
    h = [ratio(p, "hit", 31) for p in PAIRS]
    m = [ratio(p, "miss", 31) for p in PAIRS]
    out[2] = (
        all(0.74 <= x <= 0.90 for x in h + m),
        f"hit {h[0]:.3f}, {h[1]:.3f}; miss {m[0]:.3f}, {m[1]:.3f}",
    )
    a = [
        split(p, "hit", 31)["attention_ms"] / split(d, "hit", 31)["attention_ms"]
        for d, p in PAIRS
    ]
    g = [
        1 - split(p, "hit", 31)["gemm_ms"] / split(d, "hit", 31)["gemm_ms"]
        for d, p in PAIRS
    ]
    out[3] = (
        all(x <= 1.15 for x in a) and all(0.25 <= x <= 0.45 for x in g),
        f"attention {a[0]:.2f}×, {a[1]:.2f}×; GEMM {100 * g[0]:.1f}%, {100 * g[1]:.1f}% below",
    )
    un = {
        k: [ratio(p, *k) for p in PAIRS] for k in (("miss", 1), ("miss", 7), ("hit", 1))
    }
    h7 = [ratio(p, "hit", 7) for p in PAIRS]
    out[4] = (
        all(0.97 <= x <= 1.03 for v in un.values() for x in v)
        and all(0.98 <= x <= 1.08 for x in h7),
        "; ".join(f"{p} {b} {v[0]:.3f}, {v[1]:.3f}" for (p, b), v in un.items())
        + f"; hit 7 {h7[0]:.3f}, {h7[1]:.3f}",
    )
    # 5-8, served
    ok5, txt5, ok6, r6, t6 = True, [], True, [], []
    ok7, r7, t7 = True, {8: [], 32: []}, {}
    ok8, r8, t8 = True, [], {}
    for pp, _, name in STEMS:
        for c in (8, 32):
            lo, hi, need_apart = B5[(pp, c)]
            dts, aparts = [], []
            for x in views(pp, c):
                pd, dv, pv = x["pp_vs_d"], x["d_vs_vllm"], x["pp_vs_vllm"]
                dt, ap = pd["ttft_p50_ms_diff"], pd["latency_apart"]["ttft_p50_ms"]
                dts.append(dt)
                aparts.append(ap)
                ok5 &= lo <= dt <= hi and (ap or not need_apart)
                tp = pd["tpot_p50_ms_diff"] / x["d"]["tpot_p50_ms"]["mean"]
                ok6 &= 0.997 <= pd["ratio"] <= 1.008 and abs(tp) <= 0.005
                r6.append(pd["ratio"])
                t6.append(abs(100 * tp))
                rlo, rhi = (0.988, 0.999) if c == 8 else (1.000, 1.022)
                t = dv["ttft_p50_ms_diff"]
                tb = (
                    t < 0
                    if c == 8
                    else (-10 <= t <= 40 if pp == "short_pp" else 50 <= t <= 125)
                )
                ok7 &= rlo <= dv["ratio"] <= rhi and tb
                r7[c].append(dv["ratio"])
                t7.setdefault((name, c), []).append(t)
                if c == 32:
                    t_ = pv["ttft_p50_ms_diff"]
                    tb8 = t_ < 0 if pp == "short_pp" else 20 <= t_ <= 90
                    ok8 &= 1.002 <= pv["ratio"] <= 1.030 and tb8
                    r8.append(pv["ratio"])
                    t8.setdefault(name, []).append(t_)
            tag = " (apart in each)" if all(aparts) else ""
            txt5.append(f"{name} c{c} {rng(dts)}{tag}")
    out[5] = (ok5, "; ".join(txt5))
    out[6] = (ok6, f"`pp`/`d` {rng(r6, '{:.4f}')}; TPOT within {max(t6):.2f}%")
    out[7] = (
        ok7,
        f"c8 {rng(r7[8], '{:.4f}')}, c32 {rng(r7[32], '{:.4f}')}; TTFT c8 "
        f"{rng(t7[('shared prefix', 8)] + t7[('short prompts', 8)])}, short c32 "
        f"{rng(t7[('short prompts', 32)])}, shared c32 {rng(t7[('shared prefix', 32)])}",
    )
    out[8] = (
        ok8,
        f"TTFT short {rng(t8['short prompts'])}, shared {rng(t8['shared prefix'])}; "
        f"`pp`/vLLM {rng(r8, '{:.4f}')}",
    )
    # 9
    flags_ok = all(
        x["flags"]["d"]
        == {
            "prefill_first": True,
            "packed_prefill": False,
            "skip_idle_step": True,
            "packed_attn": "mask",
        }
        and x["flags"]["pp"]
        == {
            "prefill_first": True,
            "packed_prefill": True,
            "skip_idle_step": True,
            "packed_attn": "per_prompt",
        }
        for pp, _, _ in STEMS
        for c in (8, 32)
        for o in rs.ORDERS
        for x in [cell(pp, c, o)]
    )
    rc_ok = set(_j("done.result.json")["rc"].values()) == {0}
    out[9] = (
        flags_ok and rc_ok and end_by_minutes() <= 120,
        f"as given, rc 0, ended within {end_by_minutes():.0f} minutes",
    )
    return out


PREDICTED = {
    1: "vLLM tokens/s within 2%, `d` TTFT within 15% of the last session's `pf`",
    2: "batch 31 `pp`/`d`: hit 0.74–0.90, miss 0.74–0.90",
    3: "hit 31: `pp` attention ≤ 1.15× `d`; GEMM 25–45% below",
    4: "miss 1, miss 7, hit 1 within 0.97–1.03; hit 7 0.98–1.08",
    5: "TTFT `pp` − `d`: short c32 −45 to −20 (apart); shared c32 −60 to −15; shared c8 within 15; short c8 within 10",
    6: "`pp`/`d` tokens/s 0.997–1.008; TPOT within 0.5%",
    7: "`d`/vLLM c8 0.988–0.999, c32 1.000–1.022; TTFT below vLLM at c8; short c32 −10 to +40; shared c32 +50 to +125",
    8: "c32: TTFT short below vLLM, shared +20 to +90; `pp`/vLLM 1.002–1.030",
    9: "flags as given, every part rc 0, within 120 minutes",
}


def score_table() -> str:
    rows = ["| # | Predicted | Measured | Verdict |", "|---|---|---|---|"]
    for i, (ok, txt) in items().items():
        rows.append(f"| {i} | {PREDICTED[i]} | {txt} | {'hit' if ok else 'miss'} |")
    return "\n".join(rows) + "\n"


def ttft_table() -> str:
    rows = [
        "| Workload | Concurrency | Order | d | pp | pp − d | Apart | vLLM | d − vLLM | pp − vLLM |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for pp, _, name in STEMS:
        for c in (8, 32):
            for v, label in VIEWS:
                x = cell(pp, c, v)
                rows.append(
                    f"| {name} | {c} | {label} | {mm(x['d']['ttft_p50_ms'])} | {mm(x['pp']['ttft_p50_ms'])} "
                    f"| {x['pp_vs_d']['ttft_p50_ms_diff']:+.1f} | {yn(x['pp_vs_d']['latency_apart']['ttft_p50_ms'])} "
                    f"| {mm(x['vllm']['ttft_p50_ms'])} | {x['d_vs_vllm']['ttft_p50_ms_diff']:+.1f} "
                    f"| {x['pp_vs_vllm']['ttft_p50_ms_diff']:+.1f} |"
                )
    return "\n".join(rows) + "\n"


def tps_table() -> str:
    rows = [
        "| Workload | Concurrency | Order | d | pp | vLLM | pp/d | d/vLLM | d/vLLM apart | pp/vLLM | pp/vLLM apart | TPOT d | TPOT pp |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for pp, _, name in STEMS:
        for c in (8, 32):
            for v, label in VIEWS:
                x = cell(pp, c, v)
                rows.append(
                    f"| {name} | {c} | {label} | {mm(x['d'])} | {mm(x['pp'])} | {mm(x['vllm'])} "
                    f"| {x['pp_vs_d']['ratio']:.4f} | {x['d_vs_vllm']['ratio']:.4f} | {yn(x['d_vs_vllm']['apart'])} "
                    f"| {x['pp_vs_vllm']['ratio']:.4f} | {yn(x['pp_vs_vllm']['apart'])} "
                    f"| {x['d']['tpot_p50_ms']['mean']:.2f} | {x['pp']['tpot_p50_ms']['mean']:.2f} |"
                )
    return "\n".join(rows) + "\n"


def admit_table() -> str:
    rows = [
        "| Path | Batch | d1 | pp1 | pp2 | d2 | pp1/d1 | pp2/d2 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for path, B in PATHS:
        a = [admit(x, path, B) for x in ARMS]
        rows.append(
            f"| {path} | {B} | "
            + " | ".join(f"{x:.1f}" for x in a)
            + f" | {ratio(PAIRS[0], path, B):.3f} | {ratio(PAIRS[1], path, B):.3f} |"
        )
    return "\n".join(rows) + "\n"


def where(arm: str, path: str, B: int) -> dict:
    r = split(arm, path, B)
    return {
        "GEMM": r["gemm_ms"],
        "Attention": r["attention_ms"],
        "Copies": kernels(r, "direct_copy", "CatArrayBatchedCopy"),
        "Indexing": kernels(r, "index_elementwise", "vectorized_gather"),
        "Gather": r["phases_ms"].get("gather", 0.0),
        "Admission": r["admit_ms_median"],
    }


def split_table() -> str:
    cols = ("GEMM", "Attention", "Copies", "Indexing", "Gather", "Admission")
    rows = [
        "| Path | Batch | Pair | " + " | ".join(cols) + " |",
        "|---|---|---|" + "---|" * len(cols),
    ]
    for path, B in (("miss", 31), ("hit", 7), ("hit", 31)):
        for d, p in PAIRS:
            a, b = where(d, path, B), where(p, path, B)
            rows.append(
                f"| {path} | {B} | {d} → {p} | "
                + " | ".join(
                    "–"
                    if path == "miss" and k == "Gather"
                    else f"{a[k]:.1f} → {b[k]:.1f}"
                    for k in cols
                )
                + " |"
            )
    return "\n".join(rows) + "\n"


# --- the bundle and the freeze ------------------------------------------------


def test_the_bundle_is_the_pinned_commit_clean_and_complete():
    setup, done = _j("setup.result.json"), _j("done.result.json")
    assert setup["sha"].startswith(PIN) and setup["dirty"] == ""
    assert "NVIDIA L4" in setup["nvidia_smi"]
    assert done["rc"] == {f"admitprof_{a}": 0 for a in ARMS} | {
        s: 0 for s in SESSIONS
    } | {"summary": 0}
    for arm in ARMS:
        r = _j(f"admitprof_{arm}.result.json")
        on = arm.startswith("pp")
        assert r["rc"] == 0
        assert r["env"]["NANOSERVE_PACKED_PREFILL"] == ("1" if on else "0")
        assert r["env"]["NANOSERVE_PACKED_ATTN"] == ("per_prompt" if on else "mask")
        e = _j(f"admitprof_{arm}.json")["environment"]
        assert e["git"] == PIN[:7] and e["git_dirty"] is False
    for s in SESSIONS:
        d = _j(f"{s}.json")
        e = d["environment"]
        assert d["complete"] and e["git"] == PIN[:7] and e["git_dirty"] is False
        assert "NVIDIA L4" in e["gpu"]
        assert d["args"]["max_tokens"] == 128 and d["args"]["runs"] == 3
        for c in d["cells"]:
            assert len(c["runs"]) == 3
            assert all(
                r["errors"] == 0 and r["requests"] == {8: 32, 32: 64}[c["concurrency"]]
                for r in c["runs"]
            )
    # the summary in the bundle is the one this code builds from the files
    assert json.loads(json.dumps(summ())) == _j("summary.json")


def test_the_arms_alternate_in_the_order_the_prediction_says():
    dates = [_j(f"admitprof_{a}.json")["environment"]["date"] for a in ARMS]
    assert dates == sorted(dates)
    order = [_j(f"{s}.json")["args"]["servers"] for s in SESSIONS]
    for o in order:
        assert o[1] == "nanoserve_prefix_default"
    assert {tuple(o) for o in order} == {
        ("vllm", "nanoserve_prefix_default", "nanoserve_prefix_pp"),
        ("nanoserve_prefix_pp", "nanoserve_prefix_default", "vllm"),
    }


def test_the_run_came_after_the_prediction_was_merged():
    full_history()
    merged = datetime.datetime.fromisoformat(
        git("show", "-s", "--format=%cI", FROZEN_AT).stdout.strip()
    )
    dates = [_j(f"{s}.json")["environment"]["date"] for s in SESSIONS]
    dates += [_j(f"admitprof_{a}.json")["environment"]["date"] for a in ARMS]
    assert all(datetime.datetime.fromisoformat(d) > merged for d in dates)
    assert datetime.datetime.fromisoformat(SPAWN) > merged


def test_the_pinned_code_is_the_reviewed_code():
    full_history()
    assert (
        git("merge-base", "--is-ancestor", HEAD_OF_PREDICTION, FROZEN_AT).returncode
        == 0
    )
    files = git("diff", "--name-only", PIN, FROZEN_AT).stdout.split()
    assert files and all(
        f.startswith(("docs/", "tests/")) or f == "scripts/l4_pack_attn.py"
        for f in files
    ), files
    assert (
        f'REF = "{PIN}"' in git("show", f"{FROZEN_AT}:scripts/l4_pack_attn.py").stdout
    )


def test_the_prediction_is_the_merged_text():
    full_history()
    merged = git("show", f"{FROZEN_AT}:docs/l4_pack_attn.md").stdout
    assert merged and "## Result" not in merged
    assert DOC.read_text().startswith(merged)


# --- the score ---------------------------------------------------------------


def end_by_minutes() -> float:
    """An upper bound on the wrapper's wall time: from the spawn to the
    latest the parts' process can have ended. It started before its first
    part (dated to the minute) and ran done.minutes."""
    first = datetime.datetime.fromisoformat(
        _j("admitprof_d1.json")["environment"]["date"]
    )
    assert all(
        datetime.datetime.fromisoformat(_j(f"{s}.json")["environment"]["date"]) > first
        for s in SESSIONS
    )
    start = datetime.datetime.fromisoformat(SPAWN)
    end = first + datetime.timedelta(minutes=1 + _j("done.result.json")["minutes"])
    return (end - start).total_seconds() / 60


def test_the_score_table_is_recomputed():
    assert block("pa-score") == score_table()


def test_the_misses_are_the_ones_the_result_names():
    got = tuple(i for i, (ok, _) in items().items() if not ok)
    assert got == MISSED
    r = result()
    assert "Five of nine hit." in r
    assert "Items 2, 4 and 5 missed" in r


def test_the_tables_are_recomputed():
    assert block("pa-ttft") == ttft_table()
    assert block("pa-tps") == tps_table()
    assert block("pa-admit") == admit_table()
    assert block("pa-split") == split_table()


def test_three_misses_are_on_the_side_of_a_larger_saving():
    """Items 2, 4 and 5 missed below their bands: `pp` saved more than
    predicted. Item 2's miss path is inside its band."""
    for p in PAIRS:
        assert ratio(p, "hit", 31) < 0.74
        assert 0.74 <= ratio(p, "miss", 31) <= 0.90
        assert ratio(p, "hit", 7) < 0.98
    for x in views("headline_pp", 32):
        assert x["pp_vs_d"]["ttft_p50_ms_diff"] < -60
    # item 8 missed on shared prefix at 32 by being closer to vLLM than 20 ms
    t = [x["pp_vs_vllm"]["ttft_p50_ms_diff"] for x in views("headline_pp", 32)]
    assert min(t) < 20 and max(t) > 20
    r = result()
    assert "every miss is a larger saving than predicted" in r


def test_attention_per_prompt_fills_the_kernel_tiles():
    """The figures the result quotes for the hit batch of 31: the same
    attention kernel, about four times faster, and the copies the padded
    path makes per key/value head gone."""
    for d, p in PAIRS:
        a, b = split(d, "hit", 31), split(p, "hit", 31)
        fa, fb = kernels(a, "fmha"), kernels(b, "fmha")
        assert fa == pytest.approx(a["attention_ms"], abs=0.01)
        assert fb == pytest.approx(b["attention_ms"], abs=0.01)
        assert 3.9 <= fa / fb <= 4.1
        assert kernels(a, "direct_copy") > 20 and kernels(b, "direct_copy") < 3
    # tile arithmetic: 64-query tiles, 16 queries per head padded vs 7 x 16 folded
    padded = 31 * 28 * -(-16 // 64)
    folded = 31 * 4 * -(-(7 * 16) // 64)
    assert padded / folded == pytest.approx(3.5)
    r = result()
    assert "3.5 times fewer" in r
    for d, p in PAIRS:
        a, b = split(d, "hit", 31), split(p, "hit", 31)
        assert f"{a['attention_ms']:.1f} ms to {b['attention_ms']:.1f}" in r


def test_the_card_was_at_its_power_limit():
    g = summ()["gpu_census"]
    assert g["runs"] == 72 and g["slowed_by"] == ["sw_power_cap"]
    for s in SESSIONS:
        for c in _j(f"{s}.json")["cells"]:
            assert all(
                r["gpu_during"]["throttle_seen"] == ["sw_power_cap"] for r in c["runs"]
            )
    for a in ARMS:
        assert _j(f"admitprof_{a}.json")["gpu_split"]["throttle_seen"] == [
            "sw_power_cap"
        ]
    assert "in all 72 served runs" in result()


def test_the_figures_in_the_text_are_the_data():
    r = result()
    assert f"{_j('done.result.json')['minutes']} minutes" in r
    for d, p in PAIRS:
        assert f"{admit(d, 'hit', 31):.1f} to {admit(p, 'hit', 31):.1f} ms" in r
    gem = [
        split(d, "hit", 31)["gemm_ms"] - split(p, "hit", 31)["gemm_ms"]
        for d, p in PAIRS
    ]
    assert f"GEMM time fell {min(gem):.1f} to {max(gem):.1f} ms" in r
    sh = [x["pp_vs_d"]["ttft_p50_ms_diff"] for x in views("headline_pp", 32)]
    st = [x["pp_vs_d"]["ttft_p50_ms_diff"] for x in views("short_pp", 32)]
    assert f"fell {-max(sh):.1f} to {-min(sh):.1f} ms on shared prefix" in r
    assert f"and {-max(st):.1f} to {-min(st):.1f} ms on short prompts" in r


def test_the_decision_follows_the_written_rule():
    r = result()
    ok = items()
    assert ok[1][0]  # licenses the README rows
    assert not all(ok[i][0] for i in (2, 4, 5, 6))  # does not license packing
    assert "packing with attention per prompt stays opt-in" in r
    assert "the README's 7B L4 rows move to `d`'s figures" in r


def test_the_prose_figures_are_the_data():
    r = result()
    # throughput: pp within 0.73% of d, never apart
    rs_ = [x["pp_vs_d"] for pp, _, _ in STEMS for c in (8, 32) for x in views(pp, c)]
    assert max(abs(x["ratio"] - 1) for x in rs_) * 100 == pytest.approx(0.73, abs=0.005)
    assert not any(x["apart"] for x in rs_)
    assert "within 0.73% of `d`'s in every cell and order" in r
    # c32: both ahead of vLLM and apart, except pp on shared prefix nanoserve first and pooled
    for pp, _, _ in STEMS:
        for v, _ in VIEWS:
            x = cell(pp, 32, v)
            assert x["d_vs_vllm"]["ratio"] > 1 and x["d_vs_vllm"]["apart"]
            assert x["pp_vs_vllm"]["ratio"] > 1
            assert x["pp_vs_vllm"]["apart"] == (pp == "short_pp" or v == "vllm_first")
    # c8: both trail vLLM by 0.5% to 0.9%
    behind = [
        100 * (1 - x[k]["ratio"])
        for pp, _, _ in STEMS
        for x in views(pp, 8)
        for k in ("d_vs_vllm", "pp_vs_vllm")
    ]
    assert round(min(behind), 1) == 0.5 and round(max(behind), 1) == 0.9
    # in process
    for p in PAIRS:
        assert round(100 * (1 - ratio(p, "hit", 7))) == 5
    for d, p in PAIRS:
        a, b = where(d, "hit", 31), where(p, "hit", 31)
        assert round(a["Copies"] - b["Copies"]) == 26
        a7, b7 = where(d, "hit", 7), where(p, "hit", 7)
        assert round(a7["Attention"], 1) in (2.8, 2.9) and round(
            b7["Attention"], 1
        ) in (0.8, 0.9)
    gm = [where(d, "miss", 31)["GEMM"] - where(p, "miss", 31)["GEMM"] for d, p in PAIRS]
    am = [
        where(d, "miss", 31)["Attention"] - where(p, "miss", 31)["Attention"]
        for d, p in PAIRS
    ]
    assert (
        f"GEMM time fell {min(gm):.1f} to {max(gm):.1f} ms and attention {min(am):.1f} to {max(am):.1f} ms"
        in r
    )
    gap = max(
        abs(admit(a, path, 31) - admit(b, path, 31))
        for path in ("miss", "hit")
        for a, b in (("d1", "d2"), ("pp1", "pp2"))
    )
    assert f"agree within {gap:.1f} ms" in r
    # the shapes: suffixes of 2 to 16 tokens over prefixes of 320 and 336
    r31 = split("d1", "hit", 31)
    suf = [p - c for p, c in zip(r31["prompt_tokens"], r31["cached_tokens"])]
    assert (min(suf), max(suf)) == (2, 16) and set(r31["cached_tokens"]) == {320, 336}
    assert "suffixes of 2 to 16 tokens, prefixes of 320 and 336" in r
    # the estimate's figures
    assert "between the 252.7" in r and "the 271.8" in r
    assert all(ratio(p, "hit", 31) < 0.759 for p in PAIRS)


def test_the_top_12_cutoffs_are_quoted():
    cut = {
        a: min(k["gpu_ms"] for k in split(a, "hit", 31)["top_kernels"]) for a in ARMS
    }
    assert all(len(split(a, "hit", 31)["top_kernels"]) == 12 for a in ARMS)
    d = sorted(f"{cut[a]:.2f}" for a in ("d1", "d2"))
    p = sorted(f"{cut[a]:.2f}" for a in ("pp1", "pp2"))
    r = result()
    assert f"{d[0]} to {d[1]} ms in `d` and {p[0]} to {p[1]} ms in `pp`" in r


def test_the_readme_row_is_the_default_d():
    """By the rule, item 1 held, so the README's 7B L4 row quotes `d`, the
    engine's defaults, and the limit that said the default is not measured
    is gone."""
    text = (ROOT / "README.md").read_text()
    readme = " ".join(text.split())
    (row,) = [
        line for line in text.splitlines() if line.startswith("| 7B on one GPU vs vLLM")
    ]
    assert "the engine's defaults" in row and "docs/l4_pack_attn.md#result" in row
    c32 = {
        k: [cell(k, 32, v)["d_vs_vllm"] for v, _ in VIEWS]
        for k in ("short_pp", "headline_pp")
    }

    # our ratios to vLLM round down in README.md; our first token's lag up
    def down(v):
        return directed(v, "{:.2f}", "down")

    pooled = {k: down(c32[k][2]["ratio"]) for k in c32}
    assert pooled == {"short_pp": "1.00", "headline_pp": "1.01"}
    assert (
        f"**{pooled['short_pp']}x vLLM's tok/s on short prompts and "
        f"{pooled['headline_pp']}x on shared prefix**" in row
    )
    per_order = sorted(down(x["ratio"]) for k in c32 for x in c32[k][:2])
    assert all(x["apart"] for k in c32 for x in c32[k][:2])
    assert f"ranges apart in each order ({per_order[0]}x to {per_order[-1]}x)" in row
    c8 = [
        cell(k, 8, o)["d_vs_vllm"]
        for k in ("short_pp", "headline_pp")
        for o in rs.ORDERS
    ]
    assert {down(x["ratio"]) for x in c8} == {"0.99"} and all(x["apart"] for x in c8)
    assert (
        "at concurrency 8, 0.99x on both workloads, vLLM ahead with ranges apart in each order"
        in row
    )
    assert "0.99x at concurrency 8 with ranges apart in each order" in readme
    t8 = [
        cell(k, 8, "pooled")["d_vs_vllm"]["ttft_p50_ms_diff"]
        for k in ("short_pp", "headline_pp")
    ]
    assert all(t < 0 for t in t8)
    st = cell("short_pp", 32, "pooled")["d_vs_vllm"]["ttft_p50_ms_diff"]
    sh = cell("headline_pp", 32, "pooled")["d_vs_vllm"]["ttft_p50_ms_diff"]
    assert (
        f"by {directed(st, '{:.1f}', 'up')} ms on short prompts and "
        f"{directed(sh, '{:.1f}', 'up')} ms on shared prefix, pooled" in readme
    )
    assert "not measured on any device" not in readme
