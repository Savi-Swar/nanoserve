"""The TTFT profile session's wrapper (scripts/t4_ttft_profile.py): it runs
the code at its pin, and only the profile."""

from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location(
        "t4_ttft_profile", ROOT / "scripts" / "t4_ttft_profile.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)


def test_the_pin_is_an_ancestor_with_the_profile_code():
    w = _load()
    assert len(w.REF) == 12
    assert git("merge-base", "--is-ancestor", w.REF, "HEAD").returncode == 0
    for f in ("bench/ttft_spans.py", "scripts/repro_t4.py", "server/service.py"):
        assert git("cat-file", "-e", f"{w.REF}:{f}").returncode == 0, f
    repro = git("show", f"{w.REF}:scripts/repro_t4.py").stdout
    assert 'if "ttft_prof" in PARTS:' in repro
    assert '"nproc_cmd": out("nproc"),' in repro


def test_the_code_the_session_runs_is_the_code_at_the_pin():
    """Nothing the session runs changed after the pin (until a later
    session's wrapper pins something newer)."""
    w = _load()
    ran = ("bench/", "server/", "scripts/repro_t4.py", "scripts/vllm_stepprof.py")
    assert git("diff", "--quiet", w.REF, "HEAD", "--", *ran).returncode == 0


def test_the_wrapper_runs_setup_then_the_profile_only():
    w = _load()
    assert w.PARTS == "ttft_prof"
    assert w.MODEL == "Qwen/Qwen2.5-1.5B-Instruct"
    src = (ROOT / "scripts" / "t4_ttft_profile.py").read_text()
    assert 'full.pop("NANOSERVE_FUSED_ATTN", None)' in src
    assert '{"NANOSERVE_PARTS": "setup"}' in src


def test_the_doc_names_the_arms_the_bench_runs():
    from bench import ttft_spans as ts

    spec = importlib.util.spec_from_file_location(
        "repro_t4", ROOT / "scripts" / "repro_t4.py"
    )
    repro = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(repro)
    doc = (ROOT / "docs" / "ttft_profile.md").read_text()
    assert "It scores nothing." in doc
    assert sorted(repro.TTFT_ARMS.split()) == sorted(ts.ARMS)
    assert "NANOSERVE_GRAPH_PREFILL=1" in doc


def _repro():
    spec = importlib.util.spec_from_file_location(
        "repro_t4", ROOT / "scripts" / "repro_t4.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_part_runs_both_orders_then_the_step_profiles():
    r = _repro()
    steps = r.ttft_prof_steps()
    names = [s[0] for s in steps]
    assert names == [
        "ttft_spans_a", "ttft_spans_b", None,
        "stepprof_b1_f0_a", "stepprof_b1_f1_a", "stepprof_b1_f1_b", "stepprof_b1_f0_b",
        "vllm_b1_cache_on", "vllm_b1_cache_off",
        "admitprof_b1", "admitprof_b1_gprefill",
    ]  # fmt: skip
    by = {s[0]: s for s in steps}
    arms = r.TTFT_ARMS.split()

    def arms_of(cmd):
        return cmd.split("--arms ")[1].split(" --")[0].split()

    assert arms_of(by["ttft_spans_a"][1]) == arms
    assert arms_of(by["ttft_spans_b"][1]) == arms[::-1]
    for o in "ab":
        cmd = by[f"ttft_spans_{o}"][1]
        assert f"--engine {r.COMPILED} " in cmd and f"--model {r.MODEL} " in cmd
        assert f"--out-dir {r.OUT}/ttft_spans_{o}" in cmd
        assert f"--vllm-python {r.VLLM}/bin/python" in cmd
        assert by[f"ttft_spans_{o}"][3] == 2700
    assert "ttft_spans_a" in by[None][1] and "ttft_spans_b" in by[None][1]
    flags = [
        by[n][2]["NANOSERVE_FUSED_ATTN"] for n in names if n and "stepprof_b1" in n
    ]
    assert flags == ["0", "1", "1", "0"]
    for n in names:
        if n and n.startswith("stepprof_b1"):
            assert f"--engines {r.COMPILED} --batches 1 8 --ctx 80" in by[n][1]
    assert "--no-prefix-caching" not in by["vllm_b1_cache_on"][1]
    assert by["vllm_b1_cache_off"][1].endswith(
        f"--no-prefix-caching --out {r.OUT}/vllm_b1_cache_off.json"
    )
    assert by["admitprof_b1"][2] == {}
    assert by["admitprof_b1_gprefill"][2] == {"NANOSERVE_GRAPH_PREFILL": "1"}
    for n in ("admitprof_b1", "admitprof_b1_gprefill"):
        assert "--batches 1 " in by[n][1] and f"--engine {r.COMPILED} " in by[n][1]


def test_vllms_first_token_is_the_short_generates_median_and_its_kernels():
    spec = importlib.util.spec_from_file_location(
        "vllm_stepprof", ROOT / "scripts" / "vllm_stepprof.py"
    )
    v = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v)
    ks = {"gemm": (3000.0, 10), "attn": (1000.0, 4), "rms": (500.0, 20)}
    f = v.first_token_fields([0.030, 0.020, 0.025], ks, 2)
    assert f["first_token_ms"] == 25.0
    assert (f["first_token_ms_min"], f["first_token_ms_max"]) == (20.0, 30.0)
    assert f["first_token_gpu_busy_ms"] == 4.5
    assert f["first_token_kernel_calls"] == 34
    assert [k["kernel"] for k in f["first_token_top_kernels"]] == ["gemm", "attn"]
    src = (ROOT / "scripts" / "vllm_stepprof.py").read_text()
    assert "**first_token_fields(short, ks, args.rows)," in src
