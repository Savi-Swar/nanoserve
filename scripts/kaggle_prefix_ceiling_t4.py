"""Kaggle GPU kernel (one T4, internet on): how much of the shared-prefix
decode step is attention over the prefix, the most a cascade (shared-prefix)
attention kernel could save (docs/prefix_ceiling_t4.md, "The prediction";
scored by bench/prefix_ceiling_summary.py).

Clones nanoserve at SHA and runs its scripts/repro_t4.py with

    NANOSERVE_PARTS = PARTS (below), in that order, each under repro_t4's
    own caps:
      setup       the checkout at SHA, uv sync, vLLM 0.34.0 in its own venv
                  (not served here; setup installs it for every session)
      cuda        tests/test_fused_rope_attention.py on the GPU (a skip
                  fails the part)
      attn_sweep  bench.fused_attn_bench micro at the 1.5B attention shape:
                  contexts 80 and 396, batch 8 and 32, rows unshared and
                  sharing a 320-token prefix, split 1, 2, 4
      stepprof    bench.stepprof on the compiled engine, batch 8 and 32,
                  contexts 80 and 396, the default per-head kernel
                  (NANOSERVE_FUSED_ATTN=1)

Every file lands in OUT (repro_t4 writes its own tar.gz next to it). The
session stops itself at SESSION_S. Either way vLLM's venv, which setup
builds under /kaggle/working, is removed: Kaggle would save it as output.
__SHA__ is replaced at push time:

    NANOSERVE_SHA=<commit> python scripts/kaggle_prefix_ceiling_t4.py
"""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time

SHA = os.environ.get("NANOSERVE_SHA", "__SHA__")
SRC = "/tmp/nanoserve-src"
OUT = "/kaggle/working/out"
PARTS = "setup,cuda,attn_sweep,stepprof"
# the environment repro_t4 runs with: the fused kernel's GPU tests, and the
# step profile on the default per-head kernel alone
ENV = {
    "NANOSERVE_PARTS": PARTS,
    "NANOSERVE_OUT": OUT,
    "NANOSERVE_REPO": "/tmp/nanoserve-repro",
    "NANOSERVE_CUDA_TESTS": "tests/test_fused_rope_attention.py",
    "NANOSERVE_STEPPROF_FLAGS": "1",
}
SESSION_S = 5400
# where repro_t4's setup builds vLLM's venv on Kaggle (its BASE/venv-vllm)
VLLM_VENV = "/kaggle/working/venv-vllm"
T0 = time.time()


def remove_venv() -> None:
    shutil.rmtree(VLLM_VENV, ignore_errors=True)


def hard_stop(proc=None) -> None:
    """SESSION_S reached: end repro_t4 and everything it started, drop the
    venv, and exit 124."""
    print(f"\nSESSION_S {SESSION_S} reached: stopping", flush=True)
    if proc is not None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass
    remove_venv()
    os._exit(124)


def run_env(sha: str) -> dict:
    """The environment repro_t4 runs under: this process's, minus any
    NANOSERVE_ or UV_ variable it did not set, plus ENV and the SHA."""
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("NANOSERVE_", "UV_")) and k not in ("VIRTUAL_ENV",)
    }
    return {**env, **ENV, "NANOSERVE_SHA": sha}


def main() -> int:
    if not re.fullmatch(r"[0-9a-f]{40}", SHA):
        raise SystemExit(f"SHA must be a full 40-hex commit, got {SHA!r}")
    os.makedirs(OUT, exist_ok=True)
    rc = subprocess.call(
        f"rm -rf {SRC} && git clone -q https://github.com/Savi-Swar/nanoserve.git {SRC}"
        f" && git -C {SRC} checkout -q {SHA}",
        shell=True,
    )
    if rc:
        raise SystemExit(f"clone or checkout failed: rc {rc}")
    # its own session, so the stop can end every process it started
    proc = subprocess.Popen(
        [sys.executable, f"{SRC}/scripts/repro_t4.py"],
        env=run_env(SHA),
        cwd="/tmp",
        start_new_session=True,
    )
    stop = threading.Timer(max(SESSION_S - (time.time() - T0), 0), hard_stop, [proc])
    stop.daemon = True
    stop.start()
    try:
        rc = proc.wait()
    finally:
        stop.cancel()
        remove_venv()
    print(f"\nrepro_t4 rc={rc} in {(time.time() - T0) / 60:.1f} min", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
