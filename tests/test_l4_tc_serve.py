"""The tensor-core serving re-measure (docs/l4_tc_serve.md): the wrapper,
the repro parts it runs, and the prediction's figures quoted from the runs
they come from."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import subprocess
import sys
import types

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "l4_tc_serve.md"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _j(path):
    return json.loads((ROOT / path).read_text())


def flat() -> str:
    return " ".join(DOC.read_text().split())


def test_wrapper_runs_setup_fetches_weights_then_the_parts(monkeypatch, tmp_path):
    w = _load("l4_tc_serve")
    assert w.PARTS == "cuda,stepprof,short_tc,headline_tc,summary"
    assert w.ENV["NANOSERVE_STEPPROF_FLAGS"] == "1 3"
    assert w.ENV["NANOSERVE_CUDA_TESTS"] == "tests/test_fused_rope_attention.py"
    assert w.MODEL == "Qwen/Qwen2.5-7B-Instruct" and w._is_sha(w.REF)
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
    assert f"`{w.PARTS}`" in DOC.read_text()


def test_wrapper_ref_is_a_commit_in_this_history():
    w = _load("l4_tc_serve")

    def git(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)

    if git("rev-parse", "--is-shallow-repository").stdout.strip() != "false":
        pytest.skip("needs the full history")
    assert git("cat-file", "-e", f"{w.REF}^{{commit}}").returncode == 0
    assert git("merge-base", "--is-ancestor", w.REF, "HEAD").returncode == 0


def test_repro_runs_the_tensor_core_parts(tmp_path):
    code = f"""
import importlib.util, json
s = importlib.util.spec_from_file_location('r', {str(ROOT / "scripts" / "repro_t4.py")!r})
m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
shells, compares = [], []
m.shutil.which = lambda name: "/usr/bin/" + name
m.sh = lambda cmd, *a, **k: shells.append([cmd, k.get("env")]) or 0
m.compare = lambda *a: compares.append(list(a)) or 0
m.cleanup = lambda: None
m.judge_junit = lambda path, rc: {{"rc": rc}}
assert m.main() == 0
print(json.dumps({{"shells": shells, "compares": compares}}))
"""
    w = _load("l4_tc_serve")
    env = {
        **{k: v for k, v in w.ENV.items() if k != "NANOSERVE_SHA"},
        "NANOSERVE_PARTS": "stepprof,short_tc,headline_tc",
        "NANOSERVE_OUT": str(tmp_path / "out"),
        "PATH": "/usr/bin:/bin",
    }
    got = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert got.returncode == 0, got.stderr
    res = json.loads(got.stdout.strip().splitlines()[-1])
    prof = [(c, e) for c, e in res["shells"] if "bench.stepprof" in c]
    assert [e["NANOSERVE_FUSED_ATTN"] for _, e in prof] == ["1", "3"]
    assert all("--batches 8 32 --ctx 80 396" in c for c, _ in prof)
    assert ["stepprof_f1.json" in prof[0][0], "stepprof_f3.json" in prof[1][0]] == [
        True,
        True,
    ]
    tc = {"NANOSERVE_GRAPH_PREFILL": "1", "NANOSERVE_FUSED_ATTN": "3"}
    want = [
        [f"{part}_{o}", servers, "paged_fused_graph_compiled", extra, tc]
        for part, extra in (
            # in the order repro_t4 runs its parts, not the order PARTS lists
            ("headline_tc", "--workload shared-prefix --concurrency 8 32 --runs 3"),
            ("short_tc", "--workload short --concurrency 8 32 --runs 3"),
        )
        for o, servers in (
            ("vllm_first", "vllm nanoserve_prefix"),
            ("nanoserve_first", "nanoserve_prefix vllm"),
        )
    ]
    assert res["compares"] == want


def test_the_prediction_quotes_its_sources():
    f = flat()
    step = {
        (r["B"], r["ctx_tokens"]): r
        for r in _j("results/l4_7b_gap/stepprof_f1.json")["results"]
    }
    for ctx in (80, 396):
        assert f"{step[(32, ctx)]['step_ms_mean']:.2f} ms" in f
    attn = {
        ctx: sum(
            t["gpu_ms_per_step"] for t in step[(32, ctx)]["top_kernels"]
            if "_fused_rope_kv_attn_kernel" in t["kernel"]
        )
        for ctx in (80, 396)
    }  # fmt: skip
    assert (
        f"against {attn[396]:.2f} with flag 1" in f and f"against {attn[80]:.2f}." in f
    )
    s = _j("results/one_gpu_7b/summary.json")
    r = {
        k: [s[k]["32"][o]["ratio"] for o in ("vllm_first", "nanoserve_first")]
        for k in ("headline_fused", "short_fused")
    }
    assert "0.921 and 0.922" in f and [round(x, 3) for x in r["headline_fused"]] == [
        0.921,
        0.922,
    ]
    assert "0.970 and 0.967" in f and [round(x, 3) for x in r["short_fused"]] == [
        0.970,
        0.967,
    ]
    tp = {k: s[k]["32"]["vllm_first"] for k in ("headline_fused", "short_fused")}
    h, sh = tp["headline_fused"], tp["short_fused"]
    assert (
        f"{h['nanoserve_prefix']['tpot_p50_ms']['mean']:.1f} ms against vLLM's "
        f"{h['vllm']['tpot_p50_ms']['mean']:.1f} on shared prefix and "
        f"{sh['nanoserve_prefix']['tpot_p50_ms']['mean']:.1f} against "
        f"{sh['vllm']['tpot_p50_ms']['mean']:.1f} on short prompts" in f
    )
    sw = {
        (r["shared"], r["ctx"], r["B"]): r["ms_per_step"]
        for r in _j("results/l4_attn_sweep/attn_sweep.json")["rows"]
    }
    ratios = {
        c: m["tc_L32_w4_s1"]["mean"] / m["fused_s1"]["mean"] for c, m in sw.items()
    }
    assert (
        f"took {min(ratios.values()):.3f} to {max(ratios.values()):.3f} of the per-head kernel's time"
        in f
    )
    assert f"cuts the new kernel's time to {ratios[(320, 396, 32)]:.3f} of the old" in f


def test_the_served_configuration_is_the_sweeps_pick():
    from server.kernels import fused_rope_attention as fra

    assert (fra.TC_BLOCK_L, fra.TC_WARPS) == (32, 4)
    assert "`tc_L32_w4` at split count 1" in flat()
    sweep = (ROOT / "docs" / "l4_attn_sweep.md").read_text()
    assert "headline workload's batch: `tc_L32_w4`" in " ".join(sweep.split())
