"""The packed-prefill and idle-step run on the L4 (docs/l4_packed.md): the
wrapper, the commit it pins, and the figures the prediction quotes,
recomputed from the run files they come from."""

from __future__ import annotations

import importlib.util
import json
import math
import pathlib
import re
import statistics
import subprocess
import types

import pytest

from bench import repro_summary as rs

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "l4_packed.md"
LAST = ROOT / "results" / "l4_pf_serve"
ADMIT = ROOT / "results" / "l4_admit" / "admitprof.json"
WORK = (("headline_pf", "shared prefix"), ("short_pf", "short prompts"))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def flat(text: str | None = None) -> str:
    return " ".join((DOC.read_text() if text is None else text).split())


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)


def until_results(path: str) -> str:
    """The commit that first added the run's results, or HEAD while they
    are not committed."""
    added = git("log", "--diff-filter=A", "--format=%H", "--", path).stdout.split()
    return added[-1] if added else "HEAD"


def full_history():
    if git("rev-parse", "--is-shallow-repository").stdout.strip() != "false":
        pytest.skip("needs the full history")


def pooled(stem: str, c: int) -> dict:
    return json.loads((LAST / "summary.json").read_text())[stem][str(c)]["pooled"]


def tail(stem: str, c: int, server: str = rs.PF) -> float:
    """Median over the waves of the time from the wave's last first token to
    its last finished request, in ms (waves in send order)."""
    spans = []
    for o in rs.ORDERS:
        d = rs._load(str(LAST / f"{stem}_{o}.json"))
        for r in rs.runs_of(d, server, c):
            s = sorted(r["samples"], key=lambda x: x["t_send"])
            for i in range(len(s) // c):
                w = s[i * c : (i + 1) * c]
                spans.append(max(x["t_end"] for x in w) - max(x["t_first"] for x in w))
    return 1e3 * statistics.median(spans)


def split(path: str, B: int) -> dict:
    (r,) = [
        r
        for r in json.loads(ADMIT.read_text())["split"]
        if r["path"] == path and r["B"] == B
    ]
    return r


def rows(r: dict) -> tuple[int, int]:
    """(padded rows, real tokens) of one admission batch."""
    suf = [p - c for p, c in zip(r["prompt_tokens"], r["cached_tokens"])]
    return len(suf) * max(suf), sum(suf)


# --- the wrapper and the pin ------------------------------------------------


def test_wrapper_runs_setup_fetches_weights_then_the_parts(monkeypatch, tmp_path):
    w = _load("l4_packed")
    assert w.PARTS == "admitprof_packed,short_ps,headline_ps,summary"
    assert w.MODEL == "Qwen/Qwen2.5-7B-Instruct" and w._is_sha(w.REF)
    assert (
        w.OUT.endswith("l4_packed_out") and w.ENV["NANOSERVE_COMPARE_CAP_S"] == "2700"
    )
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    monkeypatch.setattr(w, "BASE", str(tmp_path))
    monkeypatch.setattr(w, "REPO", str(repo))
    w.ENV["NANOSERVE_SHA"] = ""
    calls = []
    monkeypatch.setattr(
        w, "run", lambda c, env=None, cwd=None: calls.append((c, env)) or 0
    )
    monkeypatch.setattr(
        w.subprocess, "run", lambda *a, **k: types.SimpleNamespace(stdout="b" * 40)
    )
    assert w.main() == 0
    assert ["git", "checkout", "-q", w.REF] in [c for c, _ in calls]
    i = [k for k, (c, _) in enumerate(calls) if "snapshot_download" in " ".join(c)]
    repro = [
        k for k, (c, _) in enumerate(calls) if c[-1].endswith("scripts/repro_t4.py")
    ]
    assert len(i) == 1 and repro[0] < i[0] < repro[1]
    assert [calls[k][1]["NANOSERVE_PARTS"] for k in repro] == ["setup", w.PARTS]
    f = flat()
    assert f"`{w.PARTS}`" in f and "`scripts/l4_packed.py`" in f
    assert f"(`{w.REF}`)" in f
    assert "l4_pf_serve" not in w.__doc__


def test_the_pin_has_both_flags_and_the_reviewed_code():
    full_history()
    w = _load("l4_packed")
    assert git("cat-file", "-e", f"{w.REF}^{{commit}}").returncode == 0
    assert git("merge-base", "--is-ancestor", w.REF, "HEAD").returncode == 0
    pe = git("show", f"{w.REF}:server/paged_exec.py").stdout
    assert "NANOSERVE_PACKED_PREFILL" in pe and "def _add_prefix_packed" in pe
    eng = git("show", f"{w.REF}:server/engine.py").stdout
    assert "NANOSERVE_SKIP_IDLE_STEP" in eng and "def _all_end_next" in eng
    cmp = git("show", f"{w.REF}:bench/compare.py").stdout
    assert '"nanoserve_prefix_ps"' in cmp and "+packed+skip_idle" in cmp
    repro = git("show", f"{w.REF}:scripts/repro_t4.py").stdout
    assert all(p in repro for p in ("admitprof_packed", "headline_ps", "short_ps"))
    # after the pin only the prediction, its tests and the wrapper change,
    # so the run executes the code the prediction describes
    # (up to the run's results: later engine changes are not the run's)
    files = git(
        "diff", "--name-only", w.REF, until_results("results/l4_packed")
    ).stdout.split()
    assert all(
        f.startswith(("docs/", "tests/", "results/l4_packed/"))
        or f == "scripts/l4_packed.py"
        for f in files
    ), files


# --- the figures the prediction quotes --------------------------------------


def table(marker: str) -> list[list[str]]:
    sec = (
        DOC.read_text()
        .split(f"<!-- {marker}:start -->")[1]
        .split(f"<!-- {marker}:end -->")[0]
    )
    lines = [x for x in sec.strip().splitlines() if x.startswith("|")][2:]
    return [[c.strip() for c in x.strip("|").split("|")] for x in lines]


def test_the_baseline_table_is_the_last_session_rule_on_pooled():
    def cell(x):
        return f"{x['mean']:.1f} ({x['min']:.1f}–{x['max']:.1f})"

    want = []
    for stem, name in WORK:
        for c in (8, 32):
            p = pooled(stem, c)
            on, vl = p["on"], p["vllm"]
            assert on["runs"] == vl["runs"] == 6
            want.append(
                [
                    name,
                    str(c),
                    cell(on["ttft_p50_ms"]),
                    cell(vl["ttft_p50_ms"]),
                    cell(on),
                    cell(vl),
                    f"{on['tpot_p50_ms']['mean']:.2f}",
                    f"{tail(stem, c):.1f}",
                ]
            )
    assert table("ps-baseline") == want


def test_the_why_quotes_its_sources():
    f = flat()
    gap = {
        stem: pooled(stem, 32)["on"]["ttft_p50_ms"]["mean"]
        - pooled(stem, 32)["vllm"]["ttft_p50_ms"]["mean"]
        for stem, _ in WORK
    }
    assert (
        f"by {gap['short_pf']:.1f} ms on short prompts and {gap['headline_pf']:.1f} ms on shared prefix"
        in f
    )
    miss, hit = split("miss", 31), split("hit", 31)
    assert f"Miss path (short prompts): {miss['admit_ms_median']:.1f} ms" in f
    assert f"runs {rows(miss)[0]} rows for {rows(miss)[1]} real tokens" in f
    assert f"GEMMs are {miss['gemm_ms']:.1f} ms of it" in f
    assert f"Hit path (shared prefix): {hit['admit_ms_median']:.1f} ms" in f
    assert f"{rows(hit)[0]} rows for {rows(hit)[1]} suffix tokens" in f
    assert f"GEMMs are {hit['gemm_ms']:.1f} ms" in f
    assert f"takes {hit['phases_ms']['gather']:.1f} ms" in f
    copies = sum(
        k["gpu_ms"]
        for k in hit["top_kernels"]
        if "direct_copy" in k["kernel"] or "CatArrayBatchedCopy" in k["kernel"]
    )
    assert f"two copy kernels another {copies:.1f} ms" in f
    # with the rule on the tail held 128 step-times
    for stem, _ in WORK:
        for c in (8, 32):
            assert (
                abs(tail(stem, c) / 128 - pooled(stem, c)["on"]["tpot_p50_ms"]["mean"])
                < 0.6
            )
    assert "Each wave's tail ran 128 step-times where 127 make tokens" in f


def test_the_savings_section_holds_its_arithmetic():
    f = flat()
    miss, hit, hit7 = split("miss", 31), split("hit", 31), split("hit", 7)
    (pm, tm), (ph, th) = rows(miss), rows(hit)
    tiles = [math.ceil(n / 128) for n in (pm, tm, ph, th)]
    assert tiles == [6, 5, 4, 3]
    assert f"{pm} rows take 6 tiles; {tm} take 5" in f
    assert f"{ph} rows take 4 tiles; {th} take 3" in f
    assert round(miss["gemm_ms"] / 6) == 35 and "about a sixth of 209.2 ms, 35 ms" in f
    assert round(hit["gemm_ms"] / 4) == 42 and "about 42 ms of GEMM" in f
    # the elementwise rest scales with rows
    assert round(miss["rest_ms"] * (1 - tm / pm)) == 8 and "save about 8 ms more" in f
    # the prompts cache two prefix lengths
    assert (
        sorted(set(hit["cached_tokens"])) == [320, 336]
        and "cache 320 or 336 tokens" in f
    )
    # batch 7: short prompts take the captured graph; the hit batch fits a tile
    assert "forward_graph" in split("miss", 7)["phases_ms"]
    assert "forward_eager" not in split("miss", 7)["phases_ms"]
    assert rows(hit7) == (112, 84) and "112 rows and 84 tokens both fit one tile" in f
    # the served second prefill: the wave less its first cluster
    firsts = {
        n for stem, _ in WORK for n in pooled(stem, 32)["on"]["first_cluster_sizes"]
    }
    assert (32 - max(firsts), 32 - min(firsts)) == (29, 31)
    assert "holds 29 to 31 requests" in f


def test_the_prediction_has_ten_items_and_holds_its_own_estimates():
    sec = DOC.read_text().split("## Prediction")[1].split("What the result decides")[0]
    assert re.findall(r"^(\d+)\. ", sec, flags=re.M) == [str(i) for i in range(1, 11)]
    f = flat(sec)
    ws = {(stem, c): pooled(stem, c) for stem, _ in WORK for c in (8, 32)}
    step = {k: tail(*k) / 128 for k in ws}
    wave = {(stem, c): c * 128 / ws[(stem, c)]["on"]["mean"] for stem, c in ws}
    # item 2: one step off the tail
    assert all(50 <= s <= 75 for s in step.values())
    assert "is 50 to 75 ms shorter than `pf`'s" in f
    # item 3: one step over 127 tokens
    for k in ws:
        assert 0.5 <= 100 * step[k] / 127 / ws[k]["on"]["tpot_p50_ms"]["mean"] <= 1.1
    assert "0.5% to 1.1% below `pf`'s" in f
    # item 4's ranges are the savings section's
    assert "lower by 25 to 70 ms" in f and "lower by 60 to 120 ms" in f
    # item 5: a step plus the admission saved, over a wave
    save = {
        ("short_pf", 8): (0, 0),
        ("headline_pf", 8): (0, 25),
        ("short_pf", 32): (25, 70),
        ("headline_pf", 32): (60, 120),
    }
    for k, (lo, hi) in save.items():
        g_lo = 1 + (step[k] + lo) / 1e3 / wave[k]
        g_hi = 1 + (step[k] + hi) / 1e3 / wave[k]
        band = (1.005, 1.013) if k[1] == 8 else (1.008, 1.025)
        assert band[0] <= g_lo and g_hi <= band[1], (k, g_lo, g_hi)
        # item 6: against this session's vLLM, on the last session's ratio
        r = ws[k]["on"]["mean"] / ws[k]["vllm"]["mean"]
        vb = (0.990, 1.002) if k[1] == 8 else (1.008, 1.035)
        assert vb[0] <= r * g_lo and r * g_hi <= vb[1], (k, r * g_lo, r * g_hi)
    assert "1.005 to 1.013 at concurrency 8 and 1.008 to 1.025 at 32" in f
    assert "0.990 to 1.002 at concurrency 8 and 1.008 to 1.035 at 32" in f
    # item 6, time to first token at 32
    ttft = {k: ws[k]["on"]["ttft_p50_ms"]["mean"] for k in ws}
    vl = {k: ws[k]["vllm"]["ttft_p50_ms"]["mean"] for k in ws}
    k = ("short_pf", 32)
    assert ttft[k] - 70 - vl[k] < 0 and ttft[k] - 25 - vl[k] <= 10
    k = ("headline_pf", 32)
    assert -40 <= ttft[k] - 120 - vl[k] and ttft[k] - 60 - vl[k] <= 40
    assert all(ttft[(s, 8)] < vl[(s, 8)] for s, _ in WORK)
    # item 7: the admission run's figures less the savings section's
    m, h, h7 = (
        split(p, b)["admit_ms_median"]
        for p, b in (("miss", 31), ("hit", 31), ("hit", 7))
    )
    assert 185 <= m - 60 and m - 30 <= 220 and "miss admission takes 185 to 220 ms" in f
    assert 150 <= h - 120 and h - 70 <= 205 and "hit admission 150 to 205 ms" in f
    assert 88 <= h7 - 15 and h7 - 2 <= 102 and "hit admission takes 88 to 102 ms" in f
    assert "within 115 minutes" in f


def test_the_default_is_capped_at_the_sizes_measured():
    f = flat()
    miss, hit = split("miss", 31), split("hit", 31)
    assert rows(miss)[1] == 515 and rows(hit)[1] == 368
    # the two distinct prefixes, gathered once each
    assert sum(set(hit["cached_tokens"])) == 656
    assert (
        "at most 515 packed tokens on a miss and 368 suffix tokens against 656 cached ones"
        in f
    )
    assert "falls back to the padded path" in f
    assert f"{31 * 512 / 1000:.1f}k by {31 * 512 / 1000:.1f}k mask" in f
