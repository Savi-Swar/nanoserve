"""docs/gemv_c1.md's outcome against the scored session
(results/gemv_c1/summary.json)."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest

from bench import gemv_c1_summary as gc

ROOT = Path(__file__).resolve().parent.parent
DOC = ROOT / "docs" / "gemv_c1.md"
SUMMARY = ROOT / "results" / "gemv_c1" / "summary.json"
ORDERS = ("vllm_first", "nanoserve_first")


def _s():
    return json.loads(SUMMARY.read_text())


def _outcome():
    return DOC.read_text().split("## 2026-12-18: the outcome")[1]


def _flat():
    return " ".join(_outcome().split())


def test_the_prediction_and_the_addendum_are_unchanged():
    doc = DOC.read_bytes()
    # 4d670a2's doc: the prediction (0c67b79, 6,114 bytes) and the addendum
    assert hashlib.sha256(doc[:8593]).hexdigest()[:16] == "3979b35544ab52f5"
    assert doc[8593:].startswith(b"\n## 2026-12-18: the outcome\n")


def test_the_summary_is_the_scorer_on_the_committed_session():
    got = gc.summarize(str(ROOT / "results/gemv_c1/session"), "f8235aa4dc04")
    assert json.loads(json.dumps(got)) == _s()
    assert _s()["row"] == {"row": "met", "why": None}


def test_the_outcome_table_hit_column():
    s = _s()
    seen = []
    for line in _outcome().splitlines():
        if line.startswith("| ") and line[2:4].strip().isdigit():
            k = line[2:4].strip()
            hit = line.rstrip(" |").rsplit("| ", 1)[1]
            assert hit.startswith("yes") == s["items"][k]["hit"], line
            seen.append(k)
    assert seen == [str(i) for i in range(1, 10)]
    assert "Nine of nine." in _outcome()


def _row(k):
    line = next(x for x in _outcome().splitlines() if x.startswith(f"| {k} |"))
    return [c.strip() for c in line.strip("|").split("|")]


@pytest.mark.parametrize(
    "k, key, c, fmt",
    [("4", "gemv_over_default", 1, "{:.3f}"), ("5", "gemv_over_vllm", 1, "{:.3f}"),
     ("8", "gemv_over_default", 8, "{:.3f}"), ("9", "gemv_over_vllm", 1, "{:.3f}")],
)  # fmt: skip
def test_the_ratio_cells(k, key, c, fmt):
    cells = _s()["session"]["cells"][str(c)]
    assert _row(k)[2:4] == [fmt.format(cells[o][key]) for o in ORDERS]


def test_the_tpot_cells_and_the_gate():
    cells = _s()["session"]["cells"]["1"]
    want = [f"−{-cells[o]['tpot_delta_ms']:.2f}" for o in ORDERS]
    assert _row("6")[2:4] == want == ["−1.07", "−1.08"]
    assert _row("7")[2] == ", ".join(f"{a}/{b}" for a, b in _s()["items"]["7"]["got"])


def test_the_figures_in_the_prose():
    s, d = _s(), _flat()
    c1, c8 = s["session"]["cells"]["1"], s["session"]["cells"]["8"]
    for o in ORDERS:
        assert f"{c1[o]['gemv']['mean']:.1f}" == "72.5"
        assert f"{c1[o]['vllm']['mean']:.1f}" == "68.7"
        assert f"{c1[o]['default']['mean']:.1f}" == "67.2"
        assert f"{c1[o]['default_over_vllm']:.3f}" == "0.979"
        assert c1[o]["gemv_vllm_apart"]
    assert "serves 72.5 tokens per second in both orders against vLLM's 68.7" in d
    assert "the engine's defaults serve 67.2, 0.979 times vLLM's" in d
    v = [x for g in s["items"]["3"]["got"]["vllm_vs_reference"].values() for x in g]
    assert (f"{min(v):.3f}", f"{max(v):.3f}") == ("0.995", "0.999")
    mhz = s["items"]["3"]["got"]["c1_mhz"]
    assert (f"{min(mhz):,.0f}", f"{max(mhz):,.0f}") == ("1,184", "1,296")
    assert f"{c8['vllm_first']['gemv_over_vllm']:.3f}" == "0.977"
    assert f"{c8['nanoserve_first']['gemv_over_vllm']:.3f}" == "0.976"
    g = s["reported"]["gate_tok_s"]
    got = [f"{g[b]['off']:.1f} to {g[b]['gemv']:.1f}" for b in ("1", "2", "4", "8")]
    assert got == ["67.4 to 72.5", "133.6 to 141.5", "261.1 to 262.1", "493.7 to 494.7"]
    for x in got:
        assert x in d
    assert [round(x, 1) for x in s["reported"]["c1_ttft_delta_ms"]] == [-0.9, -0.9]
    assert [t["same"] for t in s["reported"]["c1_text"]] == [7, 7]
    dg = c1["vllm_first"]["gemv"]["decode_gemm"]
    assert (dg["gemv_modules"], dg["gemv_table_entries"]) == (197, 13)
    assert "reached 197 modules" in d and "with 13 kernel cells" in d


def test_the_addendum_band_is_missed_and_the_saving():
    s = _s()
    got = s["items"]["5"]["got"]
    assert all(x < 1.08 for x in got) and all(x >= 1.02 for x in got)
    saved = [-x for x in s["items"]["6"]["got"]]
    assert [f"{x:.2f}" for x in saved] == ["1.07", "1.08"]
    assert f"{sum(saved) / 2 / 2.277:.2f}" == "0.47"
    assert "the session saved 1.07 and 1.08 ms, 0.47 of the unscaled figure" in _flat()


def test_power_and_clocks():
    runs = []
    for o in ORDERS:
        d = json.loads(
            (ROOT / f"results/gemv_c1/session/short_gemv_{o}.json").read_text()
        )
        runs += [r["gpu_during"] for c in d["cells"] for r in c["runs"]]
    assert len(runs) == 36 and all(r["throttle_seen"] == ["sw_power_cap"] for r in runs)
    p = [r["power_w_mean"] for r in runs]
    assert (f"{min(p):.1f}", f"{max(p):.1f}") == ("66.4", "69.2")
    c1 = _s()["session"]["cells"]["1"]
    g = [f"{c1[o]['gemv']['gpu']['sm_mhz_mean_loaded']:,.0f}" for o in ORDERS]
    dflt = [f"{c1[o]['default']['gpu']['sm_mhz_mean_loaded']:,.0f}" for o in ORDERS]
    assert g == ["1,291", "1,296"] and dflt == ["1,210", "1,203"]
    assert re.search(r"in all 36 runs, a mean of 66\.4 to 69\.2 W per run", _flat())
