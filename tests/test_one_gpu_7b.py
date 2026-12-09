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
    spec = compare.ServerSpec(name="probe", cmd=["true"], port=9)  # nothing listens
    srv = compare.Server(spec, "/dev/null")
    srv.proc = _Alive()
    with pytest.raises(RuntimeError, match=r"did not become ready in 0\.3s"):
        srv.wait_ready()
