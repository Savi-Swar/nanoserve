"""The rule-on serving run on the L4 (docs/l4_pf_serve.md): the wrapper,
the commit it pins, and the figures the prediction quotes, recomputed from
the run files they come from."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import re
import subprocess
import types

import pytest

from bench import repro_summary as rs

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "l4_pf_serve.md"
LAST = ROOT / "results" / "l4_tc_serve"
ADMIT = ROOT / "results" / "l4_admit" / "admitprof.json"
WORK = (("headline_tc", "shared prefix"), ("short_tc", "short prompts"))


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
    """The commit before the one that first added the run's results, or
    HEAD while they are not committed."""
    added = git("log", "--diff-filter=A", "--format=%H", "--", path).stdout.split()
    return f"{added[-1]}^" if added else "HEAD"


def full_history():
    if git("rev-parse", "--is-shallow-repository").stdout.strip() != "false":
        pytest.skip("needs the full history")


def last(stem: str, c: int) -> dict:
    """The last session's nanoserve and vLLM sides, pooled over both orders."""
    ns, vl = [], []
    for o in rs.ORDERS:
        d = rs._load(str(LAST / f"{stem}_{o}.json"))
        ns += rs.runs_of(d, rs.NANOSERVE_PREFIX, c)
        vl += rs.runs_of(d, "vllm/cuda", c)
    return {"ns": rs._side(ns, c), "vl": rs._side(vl, c)}


def step_b1() -> float:
    return json.loads(ADMIT.read_text())["step_b1"]["step_ms_median"]


# --- the wrapper and the pin ------------------------------------------------


def test_wrapper_runs_setup_fetches_weights_then_the_parts(monkeypatch, tmp_path):
    w = _load("l4_pf_serve")
    assert w.PARTS == "short_pf,headline_pf,summary"
    assert w.MODEL == "Qwen/Qwen2.5-7B-Instruct" and w._is_sha(w.REF)
    assert (
        w.OUT.endswith("l4_pf_serve_out") and w.ENV["NANOSERVE_COMPARE_CAP_S"] == "2700"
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
    assert f"`{w.PARTS}`" in f and "`scripts/l4_pf_serve.py`" in f
    assert f"(`{w.REF}`)" in f


def test_the_pin_has_the_rule_on_server_and_the_reviewed_code():
    full_history()
    w = _load("l4_pf_serve")
    assert git("cat-file", "-e", f"{w.REF}^{{commit}}").returncode == 0
    assert git("merge-base", "--is-ancestor", w.REF, "HEAD").returncode == 0
    cmp = git("show", f"{w.REF}:bench/compare.py").stdout
    assert '"nanoserve_prefix_pf"' in cmp and "+prefill_first" in cmp
    assert (
        '"prefill_first": getattr(self.engine'
        in git("show", f"{w.REF}:server/service.py").stdout
    )
    assert "headline_pf" in git("show", f"{w.REF}:scripts/repro_t4.py").stdout
    # after the pin only the prediction, its tests and the wrapper change,
    # so the run executes the code the prediction describes; the run's own
    # files (results/l4_pf_serve/) are data, committed with the result
    # (up to the run's results: later engine changes are not the run's)
    files = git(
        "diff", "--name-only", w.REF, until_results("results/l4_pf_serve")
    ).stdout.split()
    assert all(
        f.startswith(("docs/", "tests/", "results/l4_pf_serve/"))
        or f == "scripts/l4_pf_serve.py"
        for f in files
    ), files


# --- the figures the prediction quotes --------------------------------------


def baseline_rows() -> list[list[str]]:
    sec = (
        DOC.read_text()
        .split("<!-- pf-baseline:start -->")[1]
        .split("<!-- pf-baseline:end -->")[0]
    )
    lines = [x for x in sec.strip().splitlines() if x.startswith("|")][2:]
    return [[c.strip() for c in x.strip("|").split("|")] for x in lines]


def test_the_baseline_table_is_the_last_session_pooled():
    def cell(x):
        return f"{x['mean']:.1f} ({x['min']:.1f}–{x['max']:.1f})"

    want = []
    for stem, name in WORK:
        for c in (8, 32):
            s = last(stem, c)
            n, v = s["ns"], s["vl"]
            assert n["runs"] == v["runs"] == 6
            want.append(
                [
                    name,
                    str(c),
                    cell(n),
                    cell(v),
                    f"{n['mean'] / v['mean']:.3f}",
                    cell(n["ttft_p50_ms"]),
                    cell(v["ttft_p50_ms"]),
                    f"{n['gap_ms_median']:.1f}",
                ]
            )
    assert baseline_rows() == want


def test_the_why_quotes_its_sources():
    f = flat()
    a = json.loads(ADMIT.read_text())
    S = {(s["workload"], s["c"], s["prefill_first"]): s for s in a["burst_summary"]}
    drops = [
        S[(wl, c, False)]["ttft_p50_ms_mean"] - S[(wl, c, True)]["ttft_p50_ms_mean"]
        for wl in ("short", "shared-prefix")
        for c in (8, 32)
    ]
    assert f"by {min(drops):.1f} to {max(drops):.1f} ms in every cell" in f
    assert f"one batch-1 decode step ({step_b1():.1f} ms)" in f
    # every wave of the last session came in two clusters
    ws = [last(stem, c)["ns"] for stem, _ in WORK for c in (8, 32)]
    assert sum(s["waves"] for s in ws) == 72 and all(
        s["waves_by_clusters"] == {"2": s["waves"]} for s in ws
    )
    assert "Every one of nanoserve's 72 waves there came in two clusters" in f
    # a wave is c requests of 128 tokens at the cell's tokens/s
    wave = [c * 128 / last(stem, c)["ns"]["mean"] for stem, _ in WORK for c in (8, 32)]
    assert f"one step of about {min(wave):.1f} to {max(wave):.1f} s per wave" in f
    assert all(step_b1() / 1e3 / t < 0.01 for t in wave) and "is under 1%" in f
    # the padding the admission run measured on both paths
    pads = []
    for r in a["split"]:
        if r["B"] == 31:
            suf = [p - c for p, c in zip(r["prompt_tokens"], r["cached_tokens"])]
            pads.append(100 * (1 - sum(suf) / (len(suf) * max(suf))))
    assert f"({min(pads):.0f} to {max(pads):.0f}% of the rows)" in f
    assert "(179.6 to 252.6 ms on shared prefix at concurrency 8)" in f
    assert f"{last('headline_tc', 8)['vl']['ttft_p50_ms']['min']:.1f}" == "179.6"


def test_the_prediction_has_eight_items_and_holds_its_own_estimates():
    sec = DOC.read_text().split("## Prediction")[1].split("What the result decides")[0]
    assert re.findall(r"^(\d+)\. ", sec, flags=re.M) == [str(i) for i in range(1, 9)]
    f, st = flat(sec), step_b1()
    assert "below rule off's" in f and "40 to 75 ms" in f
    assert (
        "(from the first cluster's first token to the second's, waves taken in send order)"
        in f
    )
    # item 3 and 2: about one batch-1 step
    assert 40 <= st <= 75
    # item 5: one step saved per wave
    for stem, _ in WORK:
        for c in (8, 32):
            g = 1 + st / 1e3 / (c * 128 / last(stem, c)["ns"]["mean"])
            assert 1.003 <= g <= 1.012
    assert "1.003 to 1.012" in f
    # item 6: the last session's rule-off TTFT minus one step against vLLM
    est = {
        (stem, c): last(stem, c)["ns"]["ttft_p50_ms"]["mean"] - st
        - last(stem, c)["vl"]["ttft_p50_ms"]["mean"]
        for stem, _ in WORK
        for c in (8, 32)
    }  # fmt: skip
    assert est[("headline_tc", 8)] < 0 and est[("short_tc", 8)] < 0
    assert abs(est[("short_tc", 32)]) <= 25 and 20 <= est[("headline_tc", 32)] <= 80
    assert "within 25 ms of vLLM's" in f and "above vLLM's by 20 to 80 ms" in f
    # item 7: the last session's ratio times the item 5 gain
    for stem, _ in WORK:
        for c, lo, hi in ((8, 0.990, 0.999), (32, 1.000, 1.025)):
            s = last(stem, c)
            g = 1 + st / 1e3 / (c * 128 / s["ns"]["mean"])
            assert lo <= g * s["ns"]["mean"] / s["vl"]["mean"] <= hi
    assert "0.990 to 0.999 at concurrency 8 and 1.000 to 1.025 at 32" in f
    assert "within 110 minutes" in f
