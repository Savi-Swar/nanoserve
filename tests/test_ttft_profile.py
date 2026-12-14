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
