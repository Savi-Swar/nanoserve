"""scripts/one_gpu_7b.py and what it relies on: the 7B attention shape in the
fused kernel's cases, the repro script's model and part switches, and
bench.compare's ready timeout taken from the environment."""

from __future__ import annotations

import importlib.util
import pathlib
import subprocess
import sys

import pytest

from bench import compare
from bench.fused_attn_bench import CASES

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_7b_attention_shape_is_a_kernel_case():
    # Qwen2.5-7B: 28 query heads over 4 KV heads, head dim 128
    assert any(h == 28 and hkv == 4 and d == 128 for _, h, hkv, d, _ in CASES)


def test_wrapper_runs_the_7b_parts_with_the_fused_tests():
    w = _load("one_gpu_7b")
    assert w.MODEL == "Qwen/Qwen2.5-7B-Instruct"
    assert w.ENV["NANOSERVE_MODEL"] == w.MODEL
    assert w.ENV["NANOSERVE_CUDA_TESTS"] == "tests/test_fused_rope_attention.py"
    assert (ROOT / w.ENV["NANOSERVE_CUDA_TESTS"]).exists()
    assert float(w.ENV["NANOSERVE_READY_TIMEOUT"]) > 600
    # the bundle lands where a GPU runner collects *.tar.gz
    assert w.OUT.startswith("/content/")
    assert w._is_sha("578a77b") and not w._is_sha("claude/7b-one-gpu")
    assert w._is_sha(w.REF)  # the run is pinned to a commit, not a branch


DOC = (ROOT / "docs" / "one_gpu_7b.md").read_text()


def test_wrapper_main_checks_out_ref_then_runs_setup_and_the_doc_parts(
    monkeypatch, tmp_path
):
    w = _load("one_gpu_7b")
    repo = tmp_path / "nanoserve-7b"
    (repo / ".git").mkdir(parents=True)
    monkeypatch.setattr(w, "BASE", str(tmp_path))
    monkeypatch.setattr(w, "REPO", str(repo))
    monkeypatch.delenv("NANOSERVE_SHA", raising=False)
    w.ENV["NANOSERVE_SHA"] = ""
    calls = []

    def run(cmd, env=None, cwd=None):
        calls.append((cmd, env or {}, cwd))
        return 0

    class Done:
        stdout = "f" * 40 + "\n"

    monkeypatch.setattr(w, "run", run)
    monkeypatch.setattr(w.subprocess, "run", lambda *a, **k: Done())
    assert w.main() == 0
    cmds = [c for c, _, _ in calls]
    assert ["git", "checkout", "-q", w.REF] in cmds
    repro = [(c, e) for c, e, _ in calls if c[-1].endswith("scripts/repro_t4.py")]
    assert [e["NANOSERVE_PARTS"] for _, e in repro] == [
        "setup",
        "cuda,short_fused,headline_fused,summary",
    ]
    # the parts the prediction names are the parts the run runs
    assert "`setup,cuda,short_fused,headline_fused,summary`" in DOC
    for _, e in repro:
        assert e["NANOSERVE_SHA"] == "f" * 40
        assert e["NANOSERVE_MODEL"] == "Qwen/Qwen2.5-7B-Instruct"
        assert e["NANOSERVE_CUDA_TESTS"] == "tests/test_fused_rope_attention.py"
    # the weights are fetched between the two, through the checkout's venv
    i = cmds.index(repro[0][0])
    assert "snapshot_download" in cmds[i + 1][-1]
    assert cmds[i + 1][0].endswith(".venv/bin/python")


def test_repro_main_runs_short_fused_and_headline_fused_as_the_doc_says(tmp_path):
    """repro_t4.main() with the GPU, the shell and bench.compare stubbed: the
    exact compare sessions the 7B run makes, and the cuda command."""
    code = f"""
import importlib.util, json, sys
s = importlib.util.spec_from_file_location('r', {str(ROOT / "scripts" / "repro_t4.py")!r})
m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
calls, shells = [], []
m.shutil.which = lambda name: "/usr/bin/" + name
m.sh = lambda cmd, *a, **k: shells.append(cmd) or 0
m.compare = lambda *a: calls.append(a) or 0
# with nvidia-smi faked, cleanup()'s pkill would match real servers here
m.cleanup = lambda: None
assert m.main() == 0
print(json.dumps({{"calls": calls, "shells": shells}}))
"""
    env = {
        "NANOSERVE_MODEL": "Qwen/Qwen2.5-7B-Instruct",
        "NANOSERVE_CUDA_TESTS": "tests/test_fused_rope_attention.py",
        "NANOSERVE_PARTS": "cuda,short_fused,headline_fused,summary",
        "NANOSERVE_OUT": str(tmp_path / "out"),
        "PATH": "/usr/bin:/bin",
    }
    got = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert got.returncode == 0, got.stderr
    import json

    res = json.loads(got.stdout.strip().splitlines()[-1])
    fused = {"NANOSERVE_GRAPH_PREFILL": "1", "NANOSERVE_FUSED_ATTN": "1"}
    short = "--workload short --concurrency 8 32 --runs 3"
    shared = "--workload shared-prefix --concurrency 8 32 --runs 3"
    eng = "paged_fused_graph_compiled"
    assert [tuple(c) for c in res["calls"]] == [
        ("headline_fused_vllm_first", "vllm nanoserve_prefix", eng, shared, fused),
        ("headline_fused_nanoserve_first", "nanoserve_prefix vllm", eng, shared, fused),
        ("short_fused_vllm_first", "vllm nanoserve_prefix", eng, short, fused),
        ("short_fused_nanoserve_first", "nanoserve_prefix vllm", eng, short, fused),
    ]
    cuda = [c for c in res["shells"] if " -m pytest " in c]
    assert len(cuda) == 1 and " tests/test_fused_rope_attention.py " in cuda[0]
    assert "test_lora_delta" not in cuda[0]
    assert any("bench.repro_summary" in c for c in res["shells"])


def test_repro_takes_the_model_tests_and_short_fused_from_the_environment():
    code = (
        "import importlib.util, sys; "
        f"s = importlib.util.spec_from_file_location('r', {str(ROOT / 'scripts' / 'repro_t4.py')!r}); "
        "m = importlib.util.module_from_spec(s); s.loader.exec_module(m); "
        "print(m.MODEL, m.CUDA_TESTS, m.CAP_S['compare'], ','.join(m.PARTS))"
    )
    env = {
        "NANOSERVE_MODEL": "Qwen/Qwen2.5-7B-Instruct",
        "NANOSERVE_CUDA_TESTS": "tests/test_fused_rope_attention.py",
        "NANOSERVE_COMPARE_CAP_S": "3000",
        "NANOSERVE_PARTS": "short_fused,summary",
        "PATH": "/usr/bin:/bin",
    }
    got = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert got.returncode == 0, got.stderr
    assert got.stdout.split() == [
        "Qwen/Qwen2.5-7B-Instruct",
        "tests/test_fused_rope_attention.py",
        "3000",
        "short_fused,summary",
    ]
    src = (ROOT / "scripts" / "repro_t4.py").read_text()
    assert '"short_fused" in PARTS' in src
    assert 'f"short_fused_{order}"' in src


class _Alive:
    returncode = None

    def poll(self):
        return None


def test_ready_timeout_comes_from_the_environment(monkeypatch):
    monkeypatch.setenv("NANOSERVE_READY_TIMEOUT", "0.3")
    # if the variable were ignored the 600 s default would apply; a clock
    # that moves 0.1 s per call keeps that case from waiting it out
    t = iter(range(10**6))
    monkeypatch.setattr(compare.time, "perf_counter", lambda: next(t) * 0.1)
    monkeypatch.setattr(compare.time, "sleep", lambda s: None)
    spec = compare.ServerSpec(name="probe", cmd=["true"], port=9)  # nothing listens
    srv = compare.Server(spec, "/dev/null")
    srv.proc = _Alive()
    with pytest.raises(RuntimeError, match=r"did not become ready in 0\.3s"):
        srv.wait_ready()


def test_ref_is_a_commit_in_this_history():
    """A mistyped pin would only fail on the GPU host, after setup."""
    w = _load("one_gpu_7b")

    def git(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)

    if git("rev-parse", "--is-shallow-repository").stdout.strip() != "false":
        pytest.skip("needs the full history (CI checks out one commit)")
    assert git("cat-file", "-e", f"{w.REF}^{{commit}}").returncode == 0
    assert git("merge-base", "--is-ancestor", w.REF, "HEAD").returncode == 0
