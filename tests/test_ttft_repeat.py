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


def _clock(d, mhz, sample=None):
    """Give every run of every arm a card sample at mhz(c, order, arm), or
    sample(c, order, arm) as the whole gpu_during block when given."""
    for o in ("vllm_first", "nanoserve_first"):
        p = d / f"short_gp_{o}.json"
        x = json.loads(p.read_text())
        for cell in x["cells"]:
            arm = next(n for n, s in ARMS.items() if s == cell["server"])
            m = None if sample else mhz(cell["concurrency"], o, arm)
            for r in cell["runs"]:
                if sample:
                    r["gpu_during"] = sample(cell["concurrency"], o, arm)
                    continue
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


# --- the verifier's read of f15635b: the card check and "in each order" --------


def _base(tmp_path, ratio):
    """A reference whose vLLM mean is the session's over ratio(c, order)."""
    from tests.test_gprefill_default2 import BASE, SCALE

    cells = {
        str(c): {o: {"vllm": {"mean": BASE["vllm"][1] * SCALE[c] * 1.001 / ratio(c, o)}}
                 for o in ("vllm_first", "nanoserve_first")}
        for c in (1, 8, 32)
    }  # fmt: skip
    p = tmp_path / "base.json"
    p.write_text(json.dumps({"session": {"cells": cells}}))
    return str(p)


@pytest.mark.parametrize("cell", [(1, "vllm_first"), (8, "vllm_first"), (32, "vllm_first"),
                                  (8, "nanoserve_first"), (32, "nanoserve_first")])  # fmt: skip
def test_vllm_off_its_band_in_one_cell_and_order_voids_it(tmp_path, cell):
    d = _clock(_session(tmp_path), lambda c, o, n: 1150.0)
    ok = tr.summarize(str(d), REF, _base(tmp_path, lambda c, o: 1.0))
    assert ok["row"]["row"] == "met"
    s = tr.summarize(
        str(d), REF, _base(tmp_path, lambda c, o: 0.95 if (c, o) == cell else 1.0)
    )
    assert s["row"] == {"row": "void", "why": "the card check"}


def test_each_order_is_read_against_its_own_reference(tmp_path):
    d = _clock(_session(tmp_path), lambda c, o, n: 1150.0)
    # the second order's reference is 6% faster than the first's: the session
    # is in band against the first and out of it against the second
    s = tr.summarize(
        str(d), REF, _base(tmp_path, lambda c, o: 1.0 if o == "vllm_first" else 0.94)
    )
    assert s["row"] == {"row": "void", "why": "the card check"}
    got = s["items"]["3"]["got"]["vllm_vs_reference"]
    assert all(
        v[0] == pytest.approx(1.0) and v[1] == pytest.approx(0.94) for v in got.values()
    )


def test_the_check_reads_the_loaded_clock_not_the_plain_mean(tmp_path):
    # an idle first sample of 300 MHz and three of 1,100: the plain mean is
    # 900, the loaded mean (lowest sample left out) 1,100
    def sample(c, o, n):
        return {"n": 4, "sm_mhz_min": 300.0, "sm_mhz_mean": 900.0, "sm_mhz_max": 1100.0,
                "temp_c_max": 40.0, "power_w_mean": 60.0, "throttle_seen": []}  # fmt: skip

    d = _clock(_session(tmp_path), None, sample)
    s = tr.summarize(str(d), REF, _baseline(tmp_path))
    assert s["items"]["3"]["got"]["c1_mhz"] == [pytest.approx(1100.0)] * 6
    assert s["row"]["row"] == "met"


def _one_order(c0, n0, f):
    def over(c, o, n, v):
        return f(v) if (c, o, n) == (c0, "nanoserve_first", n0) else v

    return over


def test_item_5_needs_each_order(tmp_path):
    # eager's first token at 1 is 39.5 ms: 44 ms in one order puts that
    # order's delta at -17.5, outside -16 to -10
    s = _run(tmp_path, _one_order(1, "eager", lambda v: (44.0, *v[1:])))
    assert s["items"]["5"]["got"][0] == pytest.approx(26.0 - 39.5)
    assert s["items"]["5"]["got"][1] == pytest.approx(26.0 - 44.0)
    assert not s["items"]["5"]["hit"]


def test_item_6_needs_each_order(tmp_path):
    # the default at 8 at 0.93 of vLLM in one order only
    s = _run(tmp_path, _one_order(8, "default", lambda v: (v[0], 68.2 * 0.93, *v[2:])))
    assert s["items"]["6"]["got"][0] == pytest.approx(66.6 / 68.2)
    assert s["items"]["6"]["got"][1] == pytest.approx(0.93)
    assert not s["items"]["6"]["hit"]


def test_items_1_and_2_read_the_run_and_the_gate(tmp_path):
    good = _run(tmp_path)
    assert good["items"]["1"]["hit"] and good["items"]["2"]["hit"]
    bad_run = _run(tmp_path / "b", setup={"dirty": " M x"})
    assert not bad_run["items"]["1"]["hit"] and bad_run["items"]["2"]["hit"]
    bad_gate = _run(tmp_path / "c", gate_rc=1)
    assert bad_gate["items"]["1"]["hit"] and not bad_gate["items"]["2"]["hit"]


# --- 2026-12-16: the outcome ----------------------------------------------------

PREDICTION_BYTES = 3735
PUSHED = "f15635b12df5c56d349028efd3428e2ef78e082b"
RSESSION = ROOT / "results" / "ttft_repeat" / "session"
RSUMMARY = ROOT / "results" / "ttft_repeat" / "summary.json"


def _outcome() -> str:
    import subprocess

    raw = (ROOT / "docs" / "ttft_repeat.md").read_bytes()
    pushed = subprocess.run(
        ["git", "show", f"{PUSHED}:docs/ttft_repeat.md"], cwd=ROOT, capture_output=True
    ).stdout
    assert len(pushed) == PREDICTION_BYTES and raw[:PREDICTION_BYTES] == pushed
    return " ".join(raw[PREDICTION_BYTES:].decode().split())


def test_the_summary_is_the_scorer_on_the_session():
    setup = json.loads((RSESSION / "setup.result.json").read_text())
    assert setup["sha"].startswith("8852c74a0920") and not setup["dirty"]
    done = json.loads((RSESSION / "done.result.json").read_text())
    assert set(done["rc"].values()) == {0} and len(done["rc"]) == 3
    got = json.loads(json.dumps(tr.summarize(str(RSESSION), "8852c74a0920")))
    assert got == json.loads(RSUMMARY.read_text())
    assert all(v["hit"] for v in got["items"].values()) and len(got["items"]) == 7
    assert got["row"] == {"row": "met", "why": None}


def test_the_outcome_states_what_the_files_show():
    s = json.loads(RSUMMARY.read_text())
    c, d = s["session"]["cells"], _outcome()
    O = ("vllm_first", "nanoserve_first")
    assert d.startswith("## 2026-12-16: the outcome") and "pushed at 14:41:52Z" in d
    assert "fc-01M9ZMTZ709RVTD88BTVB13WDQ" in d and "Seven of seven." in d
    card = s["items"]["3"]["got"]
    vs = [v for g in card["vllm_vs_reference"].values() for v in g]
    assert f"{min(vs):.3f} to {max(vs):.3f} of its reference" in d
    assert f"{min(card['c1_mhz']):,.0f} to {max(card['c1_mhz']):,.0f} MHz" in d
    temps = [
        c[k][o][a]["gpu"]["temp_c_max"]
        for k in c
        for o in O
        for a in ("vllm", "default", "eager")
    ]
    assert f"at {min(temps):.0f} to {max(temps):.0f} °C" in d
    one = {o: c["1"][o] for o in O}
    for k in ("default", "vllm", "eager"):
        a, b = (f"{one[o][k]['ttft_p50_ms']:.1f}" for o in O)
        assert f"{a} and {b}" in d, k
    r = [one[o]["ttft_default_over_vllm"] for o in O]
    assert (
        f"{r[0]:.3f} and {r[1]:.3f} times, under the roadmap's 1.10" in d
        and max(r) <= 1.10
    )
    r8 = [
        c["8"][o]["default"]["ttft_p50_ms"] / c["8"][o]["vllm"]["ttft_p50_ms"]
        for o in O
    ]
    assert f"{r8[0]:.2f} and {r8[1]:.2f} times vLLM's" in d
    table = (
        (ROOT / "docs" / "ttft_repeat.md")
        .read_text()
        .split("## 2026-12-16: the outcome")[1]
    )
    seen = []
    for line in table.splitlines():
        if line.startswith("| ") and line[2:4].strip().isdigit():
            k = line[2:4].strip()
            assert (
                line.rstrip(" |").rsplit("| ", 1)[1].startswith("yes")
                == s["items"][k]["hit"]
            )
            seen.append(k)
    assert seen == [str(i) for i in range(1, 8)]
    t = [c[k][o]["default_eager_text"]["same"] for k in ("1", "8", "32") for o in O]
    assert t == [7, 7, 27, 25, 23, 23] and "25 and 27 of 32 at 8, 23 of 32 at 32" in d


def test_the_readme_calls_the_row_met():
    readme = " ".join((ROOT / "README.md").read_text().split())
    assert (
        "which meets the roadmap's 1.10** ([repeat](docs/ttft_repeat.md#2026-12-16-the-outcome))"
        in readme
    )
    assert (
        "is met in each order" in readme
        and "The prediction hit seven of seven." in readme
    )
