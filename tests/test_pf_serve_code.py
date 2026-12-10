"""The code the rule-on serving run uses (docs/l4_pf_serve.md): the
rule-on nanoserve server in bench.compare, the rule in /info, the repro
parts that run it, and their summary."""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys

import pytest

from bench import compare
from bench import repro_summary as rs

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _args(*a):
    return compare.parse_args(["--servers", "vllm", *a])


def test_the_rule_on_server_is_nanoserve_prefix_plus_the_flag():
    args = _args("--engine", "paged_fused_graph_compiled", "--workload", "short")
    off = compare.server_spec("nanoserve_prefix", args, 8)
    on = compare.server_spec("nanoserve_prefix_pf", args, 8)
    assert on.cmd == off.cmd and "--prefix-cache" in on.cmd
    assert off.name == rs.NANOSERVE_PREFIX and on.name == rs.PF
    # every nanoserve server sets each engine flag, so an exported one
    # cannot leak into a server that should have it off
    rest = {
        "NANOSERVE_PACKED_PREFILL": "0",
        "NANOSERVE_SKIP_IDLE_STEP": "0",
        "NANOSERVE_PACKED_ATTN": "mask",
    }
    assert off.env == {"NANOSERVE_PREFILL_FIRST": "0"} | rest
    assert on.env == {"NANOSERVE_PREFILL_FIRST": "1"} | rest
    assert (
        compare.nanoserve_spec(args, 8).env == {"NANOSERVE_PREFILL_FIRST": "0"} | rest
    )
    assert compare.server_choice("nanoserve_prefix_pf") == "nanoserve_prefix_pf"


def test_the_spec_env_reaches_the_server_process(monkeypatch, tmp_path):
    monkeypatch.setenv("NANOSERVE_PREFILL_FIRST", "1")
    spec = compare.ServerSpec(
        "x",
        [
            sys.executable,
            "-c",
            "import os; print(os.environ['NANOSERVE_PREFILL_FIRST'])",
        ],
        0,
        env={"NANOSERVE_PREFILL_FIRST": "0"},
    )
    srv = compare.Server(spec, str(tmp_path / "log" / "x.log"))
    monkeypatch.setattr(compare.Server, "wait_ready", lambda self: None)
    monkeypatch.setattr(compare.Server, "fetch_info", lambda self: None)
    with srv:
        srv.proc.wait(30)
    srv._log.close()
    assert (tmp_path / "log" / "x.log").read_text().strip() == "0"


@pytest.mark.parametrize("flag", [False, True])
def test_info_reports_the_rule(flag):
    from server.service import InferenceService
    from tests.tiny import tiny_runner

    s = InferenceService(tiny_runner(), engine="paged", max_batch=2, num_blocks=32)
    try:
        s.engine.prefill_first = flag
        assert s.info()["prefill_first"] is flag
    finally:
        s.stop()


def test_repro_runs_three_servers_in_two_orders(tmp_path):
    code = f"""
import importlib.util, json
s = importlib.util.spec_from_file_location('r', {str(ROOT / "scripts" / "repro_t4.py")!r})
m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
compares = []
m.shutil.which = lambda name: "/usr/bin/" + name
m.sh = lambda cmd, *a, **k: 0
m.compare = lambda *a: compares.append(list(a)) or 0
m.cleanup = lambda: None
assert m.main() == 0
print(json.dumps(compares))
"""
    env = {
        "NANOSERVE_PARTS": "short_pf,headline_pf",
        "NANOSERVE_OUT": str(tmp_path / "out"),
        "NANOSERVE_MODEL": "Qwen/Qwen2.5-7B-Instruct",
        "PATH": "/usr/bin:/bin",
    }
    got = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert got.returncode == 0, got.stderr
    tc = {"NANOSERVE_GRAPH_PREFILL": "1", "NANOSERVE_FUSED_ATTN": "3"}
    assert json.loads(got.stdout.strip().splitlines()[-1]) == [
        [f"{part}_{o}", servers, "paged_fused_graph_compiled", extra, tc]
        for part, extra in (
            ("headline_pf", "--workload shared-prefix --concurrency 8 32 --runs 3"),
            ("short_pf", "--workload short --concurrency 8 32 --runs 3"),
        )
        for o, servers in (
            ("vllm_first", "vllm nanoserve_prefix nanoserve_prefix_pf"),
            ("nanoserve_first", "nanoserve_prefix_pf nanoserve_prefix vllm"),
        )
    ]


# --- the summary on synthetic run files -----------------------------------


def _run(tps: float, ttft: float, tpot: float, c: int, gap_s: float, lone: int) -> dict:
    """One run of two waves: `lone` requests' first tokens at 0.08 s after
    the wave's first send, the rest at 0.08 + gap_s."""
    samples = []
    for w in range(2):
        t0 = 10.0 * w
        for i in range(c):
            first = t0 + 0.08 + (0 if i < lone else gap_s) + 0.001 * (i % 3)
            samples.append(
                {
                    "t_send": t0 + 0.002 * i,
                    "t_first": first,
                    "prompt_id": i,
                    "text_sha": "a",
                }
            )
    return {
        "tokens_per_s": tps,
        "ttft_p50_ms": ttft,
        "tpot_p50_ms": tpot,
        "samples": samples,
    }


def _file(path, order_bias: float):
    cells = []
    for srv, info, tps, ttft, gap in (
        ("vllm/cuda", None, 136.0, 200.0, 0.0),
        (rs.NANOSERVE_PREFIX, False, 134.0, 230.0, 0.14),
        (rs.PF, True, 135.0, 175.0, 0.085),
    ):
        for c in (8, 32):
            runs = [
                _run(
                    tps + order_bias + 0.1 * k, ttft + k, 58.0, c, gap, 1 if gap else c
                )
                for k in range(3)
            ]
            cells.append(
                {
                    "server": srv,
                    "concurrency": c,
                    "server_info": {"prefill_first": info} if info is not None else {},
                    "runs": runs,
                }
            )
    path.write_text(json.dumps({"cells": cells}))


def test_the_summary_pools_the_orders_and_compares_the_arms(tmp_path):
    _file(tmp_path / "short_pf_vllm_first.json", 0.0)
    _file(tmp_path / "short_pf_nanoserve_first.json", 0.2)
    s = rs.build(str(tmp_path))
    assert "headline_pf" not in s and "short_pf_vllm_first c8" not in s["missing"]
    c8 = s["short_pf"]["8"]
    o = c8["vllm_first"]
    assert o["prefill_first"] == {"vllm": None, "off": False, "on": True}
    p = c8["pooled"]
    assert p["on"]["runs"] == p["off"]["runs"] == p["vllm"]["runs"] == 6
    assert p["on_vs_off"]["ttft_p50_ms_diff"] == pytest.approx(-55.0)
    assert p["on_vs_off"]["latency_apart"]["ttft_p50_ms"] is True
    assert p["on_vs_off"]["ratio"] == pytest.approx(135.2 / 134.2)
    assert p["on_vs_vllm"]["ttft_p50_ms_diff"] == pytest.approx(-25.0)
    # the waves: two clusters, the second 140 ms (off) or 85 ms (on) later
    assert p["off"]["waves"] == 12 and p["off"]["waves_by_clusters"] == {"2": 12}
    assert p["off"]["first_cluster_sizes"] == [1]
    assert p["off"]["gap_ms_median"] == pytest.approx(140.0, abs=1.5)
    assert p["on"]["gap_ms_median"] == pytest.approx(85.0, abs=1.5)
    assert (
        p["vllm"]["waves_by_clusters"] == {"1": 12}
        and p["vllm"]["gap_ms_median"] is None
    )
    assert s["short_pf"]["32"]["pooled"]["off"]["waves"] == 12


def test_a_missing_order_is_listed_and_not_pooled(tmp_path):
    _file(tmp_path / "short_pf_vllm_first.json", 0.0)
    s = rs.build(str(tmp_path))
    assert "short_pf_nanoserve_first c8" in s["missing"]
    assert "pooled" not in s["short_pf"]["8"] and "vllm_first" in s["short_pf"]["8"]


def test_clusters_split_at_the_gap():
    assert rs.clusters([0.0, 0.007, 0.0149, 0.03]) == [[0.0, 0.007, 0.0149], [0.03]]
    assert rs.clusters([]) == []


def test_earlier_summaries_are_unchanged():
    # the committed sessions have no pf parts: their summaries are as built
    for run in ("l4_tc_serve",):
        out = ROOT / "results" / run
        built = rs.build(str(out))
        committed = json.loads((out / "summary.json").read_text())
        assert json.loads(json.dumps(built)) == committed
        assert not any(k.endswith("_pf") for k in built)


def test_waves_are_send_order_and_the_gap_runs_start_to_start():
    # item 2 of docs/l4_pf_serve.md is scored on this definition. Wave 0's
    # first cluster holds two requests, and the later sender gets its token
    # first; wave 1's first send comes before wave 0's second cluster, so a
    # wave taken in first-token order would mix the two.
    c = 4
    sends = [0.000, 0.002, 0.004, 0.006, 0.150, 0.152, 0.154, 0.156]
    firsts = [0.083, 0.080, 0.170, 0.172, 0.160, 0.300, 0.301, 0.302]
    run = {
        "samples": [
            {"t_send": s, "t_first": f, "prompt_id": i}
            for i, (s, f) in enumerate(zip(sends, firsts))
        ]
    }
    ws = rs.waves([run], c)
    assert [w["sizes"] for w in ws] == [[2, 2], [1, 3]]
    # from the first cluster's start (0.080), not its end (0.083)
    assert ws[0]["gap_ms"] == pytest.approx(90.0)
    assert ws[1]["gap_ms"] == pytest.approx(140.0)
