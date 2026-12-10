"""The bench code the packed-prefill run uses (docs/l4_packed.md): the
rule-on server with packed prefill and the idle-step skip, the flags in
/info, the repro parts, and their summary."""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys

import pytest

from bench import compare
from bench import repro_summary as rs
from tests.test_pf_serve_code import _run

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_the_ps_server_is_the_rule_on_server_plus_both_flags():
    args = compare.parse_args(
        [
            "--servers",
            "vllm",
            "--engine",
            "paged_fused_graph_compiled",
            "--workload",
            "short",
        ]
    )
    pf = compare.server_spec("nanoserve_prefix_pf", args, 32)
    ps = compare.server_spec("nanoserve_prefix_ps", args, 32)
    assert ps.cmd == pf.cmd and ps.name == rs.PS and pf.name == rs.PF
    assert ps.env == {
        "NANOSERVE_PREFILL_FIRST": "1",
        "NANOSERVE_PACKED_PREFILL": "1",
        "NANOSERVE_SKIP_IDLE_STEP": "1",
        "NANOSERVE_PACKED_ATTN": "mask",
    }
    assert (
        pf.env["NANOSERVE_PACKED_PREFILL"] == pf.env["NANOSERVE_SKIP_IDLE_STEP"] == "0"
    )


def test_the_default_server_runs_the_engine_defaults():
    """nanoserve_prefix_default sets each flag to the engine's own default,
    so a session with it measures the configuration as shipped: the rule and
    the skip on, packing off."""
    import server.engine as eng
    import server.paged_exec as pe

    args = compare.parse_args(
        [
            "--servers",
            "vllm",
            "--engine",
            "paged_fused_graph_compiled",
            "--workload",
            "short",
        ]
    )
    pf = compare.server_spec("nanoserve_prefix_pf", args, 32)
    d = compare.server_spec("nanoserve_prefix_default", args, 32)
    assert d.cmd == pf.cmd and d.name == rs.PF + "+skip_idle"
    assert d.env == {
        "NANOSERVE_PREFILL_FIRST": "1",
        "NANOSERVE_PACKED_PREFILL": "0",
        "NANOSERVE_SKIP_IDLE_STEP": "1",
        "NANOSERVE_PACKED_ATTN": "mask",
    }
    import server.packed_attention as pa

    defaults = {
        "NANOSERVE_PREFILL_FIRST": eng.PREFILL_FIRST,
        "NANOSERVE_PACKED_PREFILL": pe.packed_prefill_enabled(),
        "NANOSERVE_SKIP_IDLE_STEP": eng.SKIP_IDLE_STEP,
    }
    if any(k in os.environ for k in [*defaults, "NANOSERVE_PACKED_ATTN"]):
        pytest.skip("a flag is set in this environment")
    want = {k: "1" if v else "0" for k, v in defaults.items()}
    assert want | {"NANOSERVE_PACKED_ATTN": pa.packed_attn_mode()} == d.env


@pytest.mark.parametrize("on", [False, True])
def test_info_reports_both_flags(on):
    from server.service import InferenceService
    from tests.tiny import tiny_runner

    s = InferenceService(tiny_runner(), engine="paged", max_batch=2, num_blocks=32)
    try:
        s.engine.skip_idle_step = on
        s.engine.state.packed_prefill = on
        info = s.info()
        assert info["packed_prefill"] is on and info["skip_idle_step"] is on
    finally:
        s.stop()


def test_repro_runs_the_packed_parts(tmp_path):
    code = f"""
import importlib.util, json
s = importlib.util.spec_from_file_location('r', {str(ROOT / "scripts" / "repro_t4.py")!r})
m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
compares, profiles = [], []
m.shutil.which = lambda name: "/usr/bin/" + name
m.sh = lambda cmd, *a, **k: 0
m.compare = lambda *a: compares.append(list(a)) or 0
m.profile = lambda *a: profiles.append(list(a)) or 0
m.cleanup = lambda: None
assert m.main() == 0
print(json.dumps({{"compares": compares, "profiles": profiles}}))
"""
    env = {
        "NANOSERVE_PARTS": "admitprof_packed,short_ps,headline_ps",
        "NANOSERVE_OUT": str(tmp_path / "out"),
        "NANOSERVE_MODEL": "Qwen/Qwen2.5-7B-Instruct",
        "PATH": "/usr/bin:/bin",
    }
    got = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert got.returncode == 0, got.stderr
    res = json.loads(got.stdout.strip().splitlines()[-1])
    tc = {"NANOSERVE_GRAPH_PREFILL": "1", "NANOSERVE_FUSED_ATTN": "3"}
    ((name, cmd, env_p),) = res["profiles"]
    assert name == "admitprof_packed" and "-m bench.admitprof" in cmd
    assert (
        "--engine paged_fused_graph_compiled" in cmd and "admitprof_packed.json" in cmd
    )
    assert env_p == tc | {"NANOSERVE_PACKED_PREFILL": "1"}
    assert res["compares"] == [
        [f"{part}_{o}", servers, "paged_fused_graph_compiled", extra, tc]
        for part, extra in (
            ("headline_ps", "--workload shared-prefix --concurrency 8 32 --runs 3"),
            ("short_ps", "--workload short --concurrency 8 32 --runs 3"),
        )
        for o, servers in (
            ("vllm_first", "vllm nanoserve_prefix_pf nanoserve_prefix_ps"),
            ("nanoserve_first", "nanoserve_prefix_ps nanoserve_prefix_pf vllm"),
        )
    ]


def _file(path, bias: float):
    flags = {"vllm/cuda": None, rs.PF: (True, False, False), rs.PS: (True, True, True)}
    cells = []
    for srv, tps, ttft, gap in (
        ("vllm/cuda", 136.0, 200.0, 0.0),
        (rs.PF, 134.0, 180.0, 0.14),
        (rs.PS, 135.5, 120.0, 0.08),
    ):
        for c in (8, 32):
            f = flags[srv]
            info = {} if f is None else dict(zip(rs.PS_INFO, f))
            cells.append(
                {
                    "server": srv,
                    "concurrency": c,
                    "server_info": info,
                    "runs": [
                        _run(
                            tps + bias + 0.1 * k,
                            ttft + k,
                            58.0,
                            c,
                            gap,
                            1 if gap else c,
                        )
                        for k in range(3)
                    ],
                }
            )
    path.write_text(json.dumps({"cells": cells}))


def test_the_summary_compares_packed_against_the_rule(tmp_path):
    _file(tmp_path / "headline_ps_vllm_first.json", 0.0)
    _file(tmp_path / "headline_ps_nanoserve_first.json", 0.2)
    s = rs.build(str(tmp_path))
    assert "short_ps" not in s and "headline_pf" not in s
    c32 = s["headline_ps"]["32"]
    assert c32["vllm_first"]["flags"] == {
        "vllm": {"prefill_first": None, "packed_prefill": None, "skip_idle_step": None},
        "pf": {"prefill_first": True, "packed_prefill": False, "skip_idle_step": False},
        "ps": {"prefill_first": True, "packed_prefill": True, "skip_idle_step": True},
    }
    p = c32["pooled"]
    assert set(p) == {"vllm", "pf", "ps", "ps_vs_pf", "ps_vs_vllm", "pf_vs_vllm"}
    assert p["ps_vs_pf"]["ttft_p50_ms_diff"] == pytest.approx(-60.0)
    assert p["ps_vs_vllm"]["ttft_p50_ms_diff"] == pytest.approx(-80.0)
    assert p["ps"]["gap_ms_median"] == pytest.approx(80.0, abs=1.5)
    assert p["pf"]["runs"] == 6


def test_the_committed_pf_summary_still_builds_the_same():
    out = ROOT / "results" / "l4_pf_serve"
    assert json.loads(json.dumps(rs.build(str(out)))) == json.loads(
        (out / "summary.json").read_text()
    )
