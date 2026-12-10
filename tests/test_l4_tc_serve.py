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
    assert (
        f"sharing 320 tokens, the new kernel takes {ratios[(320, 396, 32)]:.3f} of the old"
        in f
    )


ORDERS = ("vllm_first", "nanoserve_first")


def _model():
    """The Prediction section's model, from the three run files it names."""
    step = {
        (r["B"], r["ctx_tokens"]): r
        for r in _j("results/l4_7b_gap/stepprof_f1.json")["results"]
    }
    attn = {
        k: sum(
            t["gpu_ms_per_step"]
            for t in r["top_kernels"]
            if "_fused_rope_kv_attn_kernel" in t["kernel"]
        )
        for k, r in step.items()
    }
    sw = {
        (r["shared"], r["ctx"], r["B"]): r["ms_per_step"]
        for r in _j("results/l4_attn_sweep/attn_sweep.json")["rows"]
    }

    def mean(c, k):
        return sw[c][k]["mean"]

    def saved(B, ctx, shared):
        a = attn[(B, ctx)]
        if shared:
            a *= mean((320, ctx, B), "fused_s1") / mean((0, ctx, B), "fused_s1")
        c = (320 if shared else 0, ctx, B)
        return a * (1 - mean(c, "tc_L32_w4_s1") / mean(c, "fused_s1"))

    # decode tokens after the first: the comparison's max_tokens less one
    n_after = (
        _j("results/one_gpu_7b/headline_fused_vllm_first.json")["environment"][
            "max_tokens"
        ]
        - 1
    )

    def T(side, tpot):
        return side["ttft_p50_ms"]["mean"] / 1000 + n_after * tpot / 1000

    s = _j("results/one_gpu_7b/summary.json")
    out = {}
    for k, ctx, shared in (("headline_fused", 396, True), ("short_fused", 80, False)):
        for c in ("8", "32"):
            sv = saved(int(c), ctx, shared)
            cells = []
            for o in ORDERS:
                x = s[k][c][o]
                n, v = x["nanoserve_prefix"], x["vllm"]
                tn, tv = n["tpot_p50_ms"]["mean"], v["tpot_p50_ms"]["mean"]
                cells.append(
                    {
                        "measured": x["ratio"],
                        "model_old": T(v, tv) / T(n, tn),
                        "model_new": T(v, tv) / T(n, tn - sv),
                        "overlap": x["same_text"]["overlap"],
                    }
                )
            out[(k, c)] = {"saved": sv, "cells": cells}
    return out


def test_the_written_model_gives_the_predicted_numbers():
    f, m = flat(), _model()
    n_after = (
        _j("results/one_gpu_7b/headline_fused_vllm_first.json")["environment"][
            "max_tokens"
        ]
        - 1
    )
    assert f"vLLM's (TTFT + {n_after} TPOT) over nanoserve's" in f
    saved = {k: f"{v['saved']:.2f}" for k, v in m.items()}
    assert (
        f"{saved[('headline_fused', '32')]} for shared prefix and "
        f"{saved[('short_fused', '32')]} for short prompts at concurrency 32; "
        f"{saved[('headline_fused', '8')]} and {saved[('short_fused', '8')]} at concurrency 8"
    ) in f
    cells = [c for v in m.values() for c in v["cells"]]
    gap = max(abs(c["model_old"] - c["measured"]) for c in cells)
    lo = min(c["model_old"] for c in cells)
    hi = max(c["model_old"] for c in cells)
    mlo = min(c["measured"] for c in cells)
    mhi = max(c["measured"] for c in cells)
    assert (
        f"within {gap:.3f} ({lo:.3f} to {hi:.3f} against the measured {mlo:.3f} to {mhi:.3f})"
        in f
    )

    def pair(k, c, key):
        a, b = (x[key] for x in m[(k, c)]["cells"])
        return f"{a:.3f} and {b:.3f}"

    intervals = {
        ("headline_fused", "32"): (0.96, 1.03),
        ("short_fused", "32"): (0.98, 1.04),
        ("headline_fused", "8"): (0.96, 1.00),
        ("short_fused", "8"): (0.97, 1.01),
    }
    for (k, c), (a, b) in intervals.items():
        assert pair(k, c, "model_new") in f, (k, c)
        assert all(a <= x["model_new"] <= b for x in m[(k, c)]["cells"]), (k, c)
    assert (
        f"0.995 and 0.998 by the model (vLLM first, nanoserve first; interval 0.96 to 1.03 in both), against {pair('headline_fused', '32', 'measured')}"
        in f
    )
    assert (
        f"1.006 and 1.004 by the model (interval 0.98 to 1.04 in both), against {pair('short_fused', '32', 'measured')}"
        in f
    )
    assert (
        f"{pair('headline_fused', '8', 'model_new')} on shared prefix (interval 0.96 to 1.00), against "
        f"{pair('headline_fused', '8', 'measured')}, and {pair('short_fused', '8', 'model_new')} on short "
        f"prompts (interval 0.97 to 1.01), against {pair('short_fused', '8', 'measured')}"
    ) in f
    ov = [
        x["overlap"]
        for k in ("headline_fused", "short_fused")
        for x in m[(k, "32")]["cells"]
    ]
    assert (
        f"with the per-head kernel it was {min(ov)} to {max(ov)} at concurrency 32" in f
    )


def test_the_served_configuration_is_the_sweeps_pick():
    from server.kernels import fused_rope_attention as fra

    assert (fra.TC_BLOCK_L, fra.TC_WARPS) == (32, 4)
    assert "`tc_L32_w4` at split count 1" in flat()
    sweep = (ROOT / "docs" / "l4_attn_sweep.md").read_text()
    assert "headline workload's batch: `tc_L32_w4`" in " ".join(sweep.split())
