"""The skinny-GEMM table at concurrency 1: the comparison server, the
harness parts, the wrapper, the scorer and the pre-registration
(docs/gemv_c1.md)."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest

from bench import gemv_c1_summary as gc
from tests.test_gprefill_default import _repro

ROOT = Path(__file__).resolve().parent.parent
REF = "abc123def456"
TABLE = "NANOSERVE_GEMV_TABLE"

# --- the comparison server ----------------------------------------------------


def _specs():
    from bench import compare

    a = compare.parse_args(
        ["--servers", "nanoserve_default", "nanoserve_default_gemv",
         "--engine", "paged_fused_graph_compiled", "--workload", "short"]
    )  # fmt: skip
    return (
        compare,
        compare.server_spec("nanoserve_default", a, 1),
        compare.server_spec("nanoserve_default_gemv", a, 1),
    )


def test_the_table_server_is_the_default_with_the_t4_table():
    compare, d, g = _specs()
    assert TABLE not in d.env and g.env[TABLE] == compare.GEMV_TABLE_T4
    assert g.name == d.name + "+gemv" == gc.ARMS["gemv"]
    assert d.name == gc.ARMS["default"]
    assert g.cmd == d.cmd
    assert {k: v for k, v in g.env.items() if k != TABLE} == {
        k: v for k, v in d.env.items() if k != TABLE
    }
    t = json.loads(Path(compare.GEMV_TABLE_T4).read_text())
    assert t["device"] == "Tesla T4" and t["model"] == "Qwen/Qwen2.5-1.5B-Instruct"
    # the cells the prediction leans on: the lm_head and q at batch 1
    use = {(e["M"], e["shape"]) for e in t["entries"] if e["use"]}
    assert {(1, "lm_head"), (1, "q"), (1, "o"), (1, "gate"), (1, "up")} <= use


# --- the server's info --------------------------------------------------------


def test_the_server_reports_what_decode_gemm_applied():
    from server.service import _decode_gemm

    class H:
        def report(self):
            return {"gemv_modules": 3}

    class E:
        decode_gemm = H()

    assert _decode_gemm(E()) == {"gemv_modules": 3}
    assert _decode_gemm(object()) is None


# --- the repro parts and the wrapper ------------------------------------------


def test_the_parts_run_the_gate_then_three_servers_in_two_orders(tmp_path):
    res = _repro("gemv_gate,short_gemv", tmp_path)
    ((name, cmd),) = res["profiles"]
    assert name == "gemv_gate"
    assert "-m bench.gemv_check " in cmd
    for part in ("--engine paged_fused_graph_compiled", "--batch 1 2 4 8",
                 "--variants off gemv", "--gemv-table results/gemv_dispatch_t4.json",
                 "--max-tokens 128", "--runs 3"):  # fmt: skip
        assert part in cmd
    assert cmd.endswith("/gemv_gate.json )")
    short = "--workload short --concurrency 1 8 --runs 3"
    engine = "paged_fused_graph_compiled"
    assert res["compares"] == [
        ["short_gemv_vllm_first", "vllm nanoserve_default nanoserve_default_gemv", engine, short],
        ["short_gemv_nanoserve_first", "nanoserve_default_gemv nanoserve_default vllm", engine, short],
    ]  # fmt: skip


def _wrapper():
    spec = importlib.util.spec_from_file_location(
        "t4_gemv_c1", ROOT / "scripts" / "t4_gemv_c1.py"
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_the_wrapper_unsets_every_switch_and_runs_the_parts():
    w = _wrapper()
    assert w.PARTS == "gemv_gate,short_gemv"
    assert set(w.UNSET) == set(gc.VARS)
    assert w.MODEL == "Qwen/Qwen2.5-1.5B-Instruct"
    assert w.ENV["NANOSERVE_COMPARE_CAP_S"] == "1800"


def test_the_wrapper_pins_the_measured_commit():
    # the commit before the one that sets REF: the code the session runs
    assert _wrapper().REF == "f8235aa4dc04"


# --- the scorer ---------------------------------------------------------------

# (ttft ms, tokens/s at concurrency 1, tpot ms) per arm
BASE = {"vllm": (27.0, 68.9, 14.36), "default": (26.4, 67.5, 14.68),
        "gemv": (26.0, 73.0, 13.55)}  # fmt: skip
SCALE = {1: 1, 8: 7.4}
ON = {"merged_groups": 0, "gemv_modules": 169, "gemv_table_entries": 22, "notes": []}
OFF = {"merged_groups": 0, "gemv_modules": 0, "gemv_table_entries": 0, "notes": []}


def _gate(rows=None, rc=0, exact=None):
    out = []
    for B in gc.GATE_BATCHES:
        e = (exact or {}).get(B, B)
        out.append({
            "engine": "paged_fused_graph_compiled", "batch": B, "runs": 3,
            "variants": {
                "off": {"tok_s": {"mean": 60.0 * B, "runs": [60.0 * B] * 3},
                        "decode_gemm": OFF, "vs_off": None},
                "gemv": {"tok_s": {"mean": 64.0 * B, "runs": [64.0 * B] * 3},
                         "decode_gemm": ON,
                         "vs_off": {"rows": B, "rows_token_exact": e,
                                    "first_divergence": None if e == B else 40}},
            },
        })  # fmt: skip
    return {"gpu": "Tesla T4", "results": rows if rows is not None else out}, rc


def _session(tmp_path, over=None, *, gate=None, setup=None, env=None, info=None,
             errors=0, mhz=1150.0):  # fmt: skip
    """A session directory. over(c, order, arm, (ttft, tok/s, tpot)) returns
    that arm's cell figures."""
    d = tmp_path / "s"
    d.mkdir(parents=True)
    su = {
        "sha": REF + "7890",
        "dirty": "",
        "rc_checkout": 0,
        "rc_sync": 0,
        "rc_vllm": 0,
    }
    (d / "setup.result.json").write_text(json.dumps(su | (setup or {})))
    g, rc = gate or _gate()
    (d / "gemv_gate.json").write_text(json.dumps(g))
    (d / "gemv_gate.result.json").write_text(json.dumps({"rc": rc}))
    for o in gc.ORDERS:
        out = []
        for c in gc.CONCURRENCY:
            for n, server in gc.ARMS.items():
                t, s, p = BASE[n]
                if c == 8 and n == "gemv":  # the table has no batch-8 cells
                    s = BASE["default"][1] * 1.005
                if over:
                    t, s, p = over(c, o, n, (t, s, p))
                i = {"fused_attn": None, "graph_prefill": None, "decode_gemm": None}
                if n != "vllm":
                    i = {"fused_attn": "1", "graph_prefill": [[1, 24]],
                         "decode_gemm": ON if n == "gemv" else OFF}  # fmt: skip
                if info:
                    i = i | (info(c, o, n) or {})
                m = mhz(c, o, n) if callable(mhz) else mhz
                runs = [
                    {"tokens_per_s": s * SCALE[c] * (1 + k * 0.001),
                     "ttft_p50_ms": t, "tpot_p50_ms": p,
                     "errors": errors if (n, k) == ("gemv", 0) else 0,
                     "gpu_during": {"n": 2, "sm_mhz_min": m, "sm_mhz_mean": m,
                                    "sm_mhz_max": m, "temp_c_max": 40.0,
                                    "power_w_mean": 60.0, "throttle_seen": []},
                     "samples": [{"prompt_id": j, "text_sha": f"t{j}"} for j in range(8)]}
                    for k in range(3)
                ]  # fmt: skip
                out.append({"server": server, "concurrency": c, "runs": runs,
                            "server_info": i})  # fmt: skip
        e = {"git": REF[:7], "git_dirty": False, "vllm": "0.34.0", "gpu": "Tesla T4",
             "nanoserve_env": (env or {}).get(o, {})}  # fmt: skip
        (d / f"short_gemv_{o}.json").write_text(
            json.dumps({"cells": out, "environment": e, "complete": True})
        )
        (d / f"short_gemv_{o}.result.json").write_text(json.dumps({"rc": 0}))
    return d


def _base(tmp_path, ratio=1.0):
    cells = {
        str(c): {o: {"vllm": {"mean": BASE["vllm"][1] * SCALE[c] * 1.001 / ratio}}
                 for o in gc.ORDERS}
        for c in gc.CONCURRENCY
    }  # fmt: skip
    p = tmp_path / "base.json"
    p.write_text(json.dumps({"session": {"cells": cells}}))
    return str(p)


def _score(tmp_path, *a, ratio=1.0, ref=REF, **kw):
    d = _session(tmp_path, *a, **kw)
    return gc.summarize(str(d), ref, _base(tmp_path, ratio))


def _c1(n0, tps_by_order):
    def over(c, o, n, v):
        if c == 1 and n == n0:
            return (v[0], tps_by_order[o], v[2])
        return v

    return over


def test_a_session_that_hits_every_item(tmp_path):
    s = _score(tmp_path)
    assert {k: v["hit"] for k, v in s["items"].items()} == {
        str(i): True for i in range(1, 10)
    }
    assert s["row"] == {"row": "met", "why": None}
    assert s["items"]["4"]["got"] == pytest.approx([73.0 / 67.5] * 2)
    assert s["items"]["6"]["got"] == pytest.approx([13.55 - 14.68] * 2)
    assert s["items"]["7"]["got"] == [[1, 1], [2, 2], [4, 4], [8, 8]]
    assert s["reported"]["c1_default_over_vllm"] == pytest.approx([67.5 / 68.9] * 2)
    assert s["reported"]["gate_tok_s"]["1"] == {"off": 60.0, "gemv": 64.0}


def test_exactly_vllm_meets_the_row_and_just_under_misses_it(tmp_path):
    s = _score(tmp_path, _c1("gemv", {"vllm_first": 68.9, "nanoserve_first": 68.9}))
    assert s["row"]["row"] == "met"
    s = _score(
        tmp_path / "b",
        _c1("gemv", {"vllm_first": 68.9, "nanoserve_first": 68.8}),
    )
    assert s["row"] == {"row": "missed", "why": None} and not s["items"]["9"]["hit"]


def test_the_row_is_the_table_s_not_the_default_s(tmp_path):
    # the default at vLLM's speed and the table under it: missed
    over = _c1("default", {"vllm_first": 70.0, "nanoserve_first": 70.0})
    s = _score(tmp_path, lambda c, o, n, v: (
        (v[0], 68.0, v[2]) if (c, n) == (1, "gemv") else over(c, o, n, v)))  # fmt: skip
    assert s["row"]["row"] == "missed"


@pytest.mark.parametrize(
    "band_item, n, value",
    [("4", "gemv", 67.5 * 1.03), ("4", "gemv", 67.5 * 1.13),
     ("5", "vllm", 73.0 / 1.11)],
)  # fmt: skip
def test_the_c1_bands(tmp_path, band_item, n, value):
    s = _score(tmp_path, _c1(n, {"vllm_first": value, "nanoserve_first": 73.0 if n == "gemv" else 68.9}))  # fmt: skip
    assert not s["items"][band_item]["hit"]


def test_the_c8_band(tmp_path):
    def over(c, o, n, v):
        return (v[0], 67.5 * 1.03, v[2]) if (c, n) == (8, "gemv") else v

    s = _score(tmp_path, over)
    assert not s["items"]["8"]["hit"] and s["items"]["1"]["hit"]


def test_a_flip_in_the_gate_misses_item_7_and_decides_nothing_else(tmp_path):
    s = _score(tmp_path, gate=_gate(exact={4: 3}))
    assert not s["items"]["7"]["hit"] and s["items"]["2"]["hit"]
    assert s["row"]["row"] == "met"


@pytest.mark.parametrize(
    "gate",
    [_gate(rc=1), _gate(rows=[]),
     ({"gpu": "NVIDIA L4", "results": _gate()[0]["results"]}, 0)],
)  # fmt: skip
def test_a_failed_gate_voids_the_row(tmp_path, gate):
    s = _score(tmp_path, gate=gate)
    assert s["row"] == {"row": "void", "why": "the run or the gate"}


def test_a_gate_whose_table_did_not_load_fails(tmp_path):
    g, rc = _gate()
    g["results"][0]["variants"]["gemv"]["decode_gemm"] = OFF
    assert not _score(tmp_path, gate=(g, rc))["items"]["2"]["hit"]


@pytest.mark.parametrize(
    "kw",
    [{"env": {"vllm_first": {TABLE: "/t.json"}}},
     {"env": {"nanoserve_first": {"NANOSERVE_MERGE_PROJ": "1"}}},
     {"info": lambda c, o, n: {"decode_gemm": OFF} if n == "gemv" else None},
     {"info": lambda c, o, n: {"decode_gemm": ON} if n == "default" else None},
     {"info": lambda c, o, n: {"fused_attn": "0"} if n == "gemv" else None},
     {"errors": 1}, {"setup": {"dirty": "M x"}}, {"setup": {"rc_vllm": 1}}],
)  # fmt: skip
def test_what_voids_the_run(tmp_path, kw):
    s = _score(tmp_path, **kw)
    assert not s["items"]["1"]["hit"] and s["row"]["row"] == "void"


def test_another_commit_voids_the_run(tmp_path):
    assert not _score(tmp_path, ref="fff000fff000")["items"]["1"]["hit"]


@pytest.mark.parametrize("arm", list(gc.ARMS))
def test_one_slow_clock_at_concurrency_1_voids_the_row(tmp_path, arm):
    s = _score(tmp_path, mhz=lambda c, o, n: 999.0 if (c, n) == (1, arm) else 1150.0)
    assert s["row"] == {"row": "void", "why": "the card check"}


@pytest.mark.parametrize("ratio", [0.95, 1.05])
def test_vllm_off_its_reference_voids_the_row(tmp_path, ratio):
    s = _score(tmp_path, ratio=ratio)
    assert s["row"] == {"row": "void", "why": "the card check"}


def test_the_reference_is_the_12_16_session():
    base = gc.reference(str(ROOT / gc.REFERENCE))
    assert base["1"]["vllm_first"] == pytest.approx(68.9, abs=0.05)
    assert set(base) >= {"1", "8"} and set(base["1"]) == set(gc.ORDERS)


# --- the pre-registration -----------------------------------------------------

DOC = ROOT / "docs" / "gemv_c1.md"


def _prediction():
    return " ".join(DOC.read_text().split("## 20")[0].split())


@pytest.mark.parametrize(
    "band",
    [gc.PRED_C1_GEMV_OVER_DEFAULT, gc.PRED_C1_GEMV_OVER_VLLM,
     gc.PRED_C8_GEMV_OVER_DEFAULT, gc.PRED_VLLM_VS_REF],
)  # fmt: skip
def test_the_doc_states_each_band(band):
    assert f"{band[0]:.2f} to {band[1]:.2f}" in _prediction()


def test_the_doc_states_the_tpot_band_and_the_rules():
    d = _prediction()
    lo, hi = gc.PRED_C1_TPOT_DELTA_MS
    assert f"−{-lo:.1f} to −{-hi:.1f} ms" in d
    assert "at least 1,000 MHz" in d and gc.CARD_CLOCK_MIN_MHZ == 1000.0
    assert "at least vLLM's in each order" in d
    items = DOC.read_text().split("## Prediction")[1].split("## The row")[0]
    assert re.findall(r"^(\d)\. ", items, re.M) == [str(i) for i in range(1, 10)]
