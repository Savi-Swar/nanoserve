"""The bench code the attention-per-prompt run uses (docs/l4_pack_attn.md):
the per-prompt server next to the shipped default, the mode in /info, the
in-process ABBA and served parts, and their summary."""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys

import pytest

from bench import compare
from bench import repro_summary as rs
from tests.test_pf_serve_code import _run

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _args():
    return compare.parse_args(
        [
            "--servers",
            "vllm",
            "--engine",
            "paged_fused_graph_compiled",
            "--workload",
            "short",
        ]
    )


def test_the_pp_server_is_the_default_plus_packing_per_prompt():
    a = _args()
    d = compare.server_spec("nanoserve_prefix_default", a, 32)
    pp = compare.server_spec("nanoserve_prefix_pp", a, 32)
    ps = compare.server_spec("nanoserve_prefix_ps", a, 32)
    assert pp.cmd == d.cmd == ps.cmd
    assert d.name == rs.DEFAULT and pp.name == rs.PP
    assert pp.name not in (ps.name, d.name)
    assert pp.env == {
        "NANOSERVE_PREFILL_FIRST": "1",
        "NANOSERVE_PACKED_PREFILL": "1",
        "NANOSERVE_SKIP_IDLE_STEP": "1",
        "NANOSERVE_PACKED_ATTN": "per_prompt",
    }
    assert d.env == pp.env | {
        "NANOSERVE_PACKED_PREFILL": "0",
        "NANOSERVE_PACKED_ATTN": "mask",
    }
    assert "nanoserve_prefix_pp" in compare.SERVERS


@pytest.mark.parametrize("mode", ["mask", "per_prompt"])
def test_info_reports_the_mode(mode):
    from server.service import InferenceService
    from tests.tiny import tiny_runner

    s = InferenceService(tiny_runner(), engine="paged", max_batch=2, num_blocks=32)
    try:
        s.engine.state.packed_attn = mode
        assert s.info()["packed_attn"] == mode
    finally:
        s.stop()


def test_repro_runs_the_abba_profiles_and_the_pp_sessions(tmp_path):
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
        "NANOSERVE_PARTS": "admitprof_abba,short_pp,headline_pp",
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
    base = tc | {"NANOSERVE_PACKED_PREFILL": "0", "NANOSERVE_PACKED_ATTN": "mask"}
    pp = tc | {"NANOSERVE_PACKED_PREFILL": "1", "NANOSERVE_PACKED_ATTN": "per_prompt"}
    # ABBA: each arm runs first in one pair
    assert [(n, e) for n, _, e in res["profiles"]] == [
        ("admitprof_d1", base),
        ("admitprof_pp1", pp),
        ("admitprof_pp2", pp),
        ("admitprof_d2", base),
    ]
    for n, cmd, _ in res["profiles"]:
        assert "-m bench.admitprof" in cmd and f"/{n}.json" in cmd
        assert "--engine paged_fused_graph_compiled" in cmd
    assert res["compares"] == [
        [f"{part}_{o}", servers, "paged_fused_graph_compiled", extra, tc]
        for part, extra in (
            ("headline_pp", "--workload shared-prefix --concurrency 8 32 --runs 3"),
            ("short_pp", "--workload short --concurrency 8 32 --runs 3"),
        )
        for o, servers in (
            ("vllm_first", "vllm nanoserve_prefix_default nanoserve_prefix_pp"),
            ("nanoserve_first", "nanoserve_prefix_pp nanoserve_prefix_default vllm"),
        )
    ]


def _file(path, bias: float):
    flags = {
        "vllm/cuda": None,
        rs.DEFAULT: (True, False, True, "mask"),
        rs.PP: (True, True, True, "per_prompt"),
    }
    cells = []
    for srv, tps, ttft, gap in (
        ("vllm/cuda", 136.0, 200.0, 0.0),
        (rs.DEFAULT, 134.0, 180.0, 0.14),
        (rs.PP, 135.5, 150.0, 0.08),
    ):
        for c in (8, 32):
            f = flags[srv]
            info = {} if f is None else dict(zip(rs.PP_INFO, f))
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


def test_the_summary_compares_per_prompt_against_the_default(tmp_path):
    _file(tmp_path / "short_pp_vllm_first.json", 0.0)
    _file(tmp_path / "short_pp_nanoserve_first.json", 0.2)
    s = rs.build(str(tmp_path))
    assert "headline_pp" not in s and "short_ps" not in s
    c8 = s["short_pp"]["8"]
    assert set(c8) == {"vllm_first", "nanoserve_first", "pooled"}
    assert c8["nanoserve_first"]["flags"]["pp"] == {
        "prefill_first": True,
        "packed_prefill": True,
        "skip_idle_step": True,
        "packed_attn": "per_prompt",
    }
    for o in ("vllm_first", "nanoserve_first", "pooled"):
        assert c8[o]["pp_vs_d"]["ttft_p50_ms_diff"] == pytest.approx(-30.0)
    assert set(c8["pooled"]) == {
        "vllm",
        "d",
        "pp",
        "pp_vs_d",
        "pp_vs_vllm",
        "d_vs_vllm",
    }
    assert c8["pooled"]["d"]["runs"] == 6


@pytest.mark.parametrize("run", ["l4_pf_serve", "l4_packed"])
def test_the_committed_summaries_still_build_the_same(run):
    out = ROOT / "results" / run
    assert json.loads(json.dumps(rs.build(str(out)))) == json.loads(
        (out / "summary.json").read_text()
    )
