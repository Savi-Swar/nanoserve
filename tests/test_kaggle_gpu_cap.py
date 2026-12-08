"""scripts/kaggle_vllm_compare.py's GPU cap: at the deadline it kills the
other processes in its group (bench.compare and its servers), skips later
commands, and leaves the kernel's main process alive to copy results out."""

import os
import subprocess
import sys
import textwrap

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

pytestmark = pytest.mark.skipif(
    not os.path.isdir("/proc"), reason="the cap walks /proc (Linux, as on Kaggle)"
)


def test_cap_kills_the_group_but_not_main():
    code = textwrap.dedent(
        f"""
        import importlib.util, subprocess, sys, time
        spec = importlib.util.spec_from_file_location(
            "k", {os.path.join(ROOT, "scripts", "kaggle_vllm_compare.py")!r}
        )
        k = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(k)
        k.gpu_cap(0.5 / 60)  # half a second
        child = subprocess.Popen(["sleep", "30"])
        t = time.time()
        rc = child.wait(timeout=10)
        assert rc != 0, rc  # killed, not finished
        assert time.time() - t < 5
        assert k._CAPPED
        assert k.sh("echo should-not-run") == 1
        print("main alive")
        """
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=30
    )
    assert out.returncode == 0, out.stderr
    assert "main alive" in out.stdout
    assert "should-not-run" not in out.stdout.replace("$ echo should-not-run", "")
