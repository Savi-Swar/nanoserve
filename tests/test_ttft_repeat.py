"""The first-token repeat's scorer and its pre-registration
(docs/ttft_repeat.md)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bench import ttft_repeat_summary as tr
from bench.gprefill_default_summary import ARMS
from tests.test_gprefill_default2 import REF, _baseline, _session

ROOT = Path(__file__).resolve().parent.parent


def _clock(d, mhz):
    """Give every run of every arm a card sample at mhz(c, order, arm)."""
    for o in ("vllm_first", "nanoserve_first"):
        p = d / f"short_gp_{o}.json"
        x = json.loads(p.read_text())
        for cell in x["cells"]:
            arm = next(n for n, s in ARMS.items() if s == cell["server"])
            m = mhz(cell["concurrency"], o, arm)
            for r in cell["runs"]:
                r["gpu_during"] = {"n": 2, "sm_mhz_min": m, "sm_mhz_mean": m,
                                   "sm_mhz_max": m, "temp_c_max": 40.0,
                                   "power_w_mean": 60.0, "throttle_seen": []}  # fmt: skip
        p.write_text(json.dumps(x))
    return d


def _run(tmp_path, over=None, mhz=lambda c, o, n: 1150.0, ratio=1.0, **kw):
    d = _clock(_session(tmp_path, over, **kw), mhz)
    return tr.summarize(str(d), REF, _baseline(tmp_path, ratio))


def _ttft(ratio_by_order):
    def over(c, o, n, v):
        if c == 1 and n == "default":
            return (26.5 * ratio_by_order[o], *v[1:])
        return v

    return over


def test_a_good_card_and_a_ratio_under_1_10_meet_the_row(tmp_path):
    s = _run(tmp_path, _ttft({"vllm_first": 1.0, "nanoserve_first": 1.05}))
    assert s["row"] == {"row": "met", "why": None}
    assert s["items"]["3"]["hit"] and s["items"]["4"]["hit"]
    assert (
        s["items"]["6"]["got"] == pytest.approx([66.6 / 68.2] * 2)
        and s["items"]["6"]["hit"]
    )
    assert s["items"]["7"]["hit"]  # 0.977 of vLLM at concurrency 1: parity not met


def test_a_ratio_over_1_10_in_one_order_misses_the_row(tmp_path):
    s = _run(tmp_path, _ttft({"vllm_first": 1.0, "nanoserve_first": 1.12}))
    assert s["row"]["row"] == "missed" and not s["items"]["4"]["hit"]


def test_exactly_1_10_meets_it(tmp_path):
    s = _run(tmp_path, _ttft({"vllm_first": 1.10, "nanoserve_first": 1.10}))
    assert s["row"]["row"] == "met"


@pytest.mark.parametrize("arm", ["vllm", "default", "eager"])
@pytest.mark.parametrize("order", ["vllm_first", "nanoserve_first"])
def test_one_slow_clock_at_concurrency_1_voids_it(tmp_path, arm, order):
    s = _run(
        tmp_path, mhz=lambda c, o, n: 999.0 if (c, o, n) == (1, order, arm) else 1150.0
    )
    assert s["row"] == {"row": "void", "why": "the card check"}
    assert not s["items"]["3"]["hit"]


def test_a_slow_clock_at_concurrency_8_does_not(tmp_path):
    s = _run(tmp_path, mhz=lambda c, o, n: 700.0 if c == 8 else 1000.0)
    assert s["row"]["row"] == "met"


@pytest.mark.parametrize("ratio", [0.95, 1.05])
def test_vllm_away_from_its_reference_voids_it(tmp_path, ratio):
    s = _run(tmp_path, ratio=ratio)
    assert s["row"] == {"row": "void", "why": "the card check"}


def test_no_reference_or_no_clock_voids_it(tmp_path):
    d = _session(tmp_path)
    assert tr.summarize(str(d), REF, _baseline(tmp_path))["row"]["row"] == "void"
    d2 = _clock(_session(tmp_path / "b"), lambda c, o, n: 1150.0)
    assert tr.summarize(str(d2), REF, None)["row"]["row"] == "void"


def test_a_failed_gate_or_run_voids_it_first(tmp_path):
    s = _run(tmp_path, gate_rc=1)
    assert s["row"] == {"row": "void", "why": "the run or the gate"}
    s = _run(tmp_path / "b", setup={"dirty": " M x"})
    assert s["row"] == {"row": "void", "why": "the run or the gate"}


@pytest.mark.parametrize(
    "r, hit4, hit5", [(0.91, False, True), (0.85, False, False), (0.95, True, True)]
)
def test_the_bands(tmp_path, r, hit4, hit5):
    s = _run(tmp_path, _ttft({"vllm_first": r, "nanoserve_first": r}))
    # eager's first token is 39.5 ms in the fixture
    assert s["items"]["5"]["got"] == pytest.approx([26.5 * r - 39.5] * 2)
    assert (s["items"]["4"]["hit"], s["items"]["5"]["hit"]) == (hit4, hit5)
    assert s["row"]["row"] == "met"


def test_the_hot_session_would_have_been_void():
    s = tr.summarize(str(ROOT / "results/gprefill_default/session"), "8852c74a0920")
    assert s["row"] == {"row": "void", "why": "the card check"}
    assert max(s["items"]["3"]["got"]["c1_mhz"]) < 600


def test_the_doc_quotes_the_scorer():
    d = " ".join((ROOT / "docs" / "ttft_repeat.md").read_text().split())
    assert f"at least {tr.CARD_CLOCK_MIN_MHZ:,.0f} MHz" in d
    lo, hi = tr.PRED_VLLM_VS_1214
    assert round(1 - lo, 2) == round(hi - 1, 2) == 0.04 and "within 4%" in d
    assert "0.92 to 1.08" in d and tr.PRED_TTFT_C1_OVER_VLLM == (0.92, 1.08)
    assert "−16 to −10 ms" in d and tr.PRED_TTFT_DELTA_C1_MS == (-16.0, -10.0)
    assert "0.95 to 1.00" in d and tr.PRED_C8_OVER_VLLM == (0.95, 1.00)
    assert "at most 1.10 times" in d and tr.TARGET_TTFT == 1.10
    assert "--ref 8852c74a0920" in d
    ref = json.loads((ROOT / "results/fused_default/summary.json").read_text())
    c1 = (ref.get("session") or ref)["cells"]["1"]
    mhz = [v["gpu"]["sm_mhz_mean_loaded"] for x in c1.values() for v in x.values()
           if isinstance(v, dict) and "gpu" in v]  # fmt: skip
    assert (f"{min(mhz):,.0f}", f"{max(mhz):,.0f}") == (
        "1,115",
        "1,173",
    ) and "1,115 to 1,173 MHz" in d


def test_the_wrapper_is_the_hot_sessions():
    from tests.test_gprefill_default import _wrapper

    w = _wrapper()
    assert w.REF == "8852c74a0920" and w.PARTS == "gp_gate2,short_gp"
