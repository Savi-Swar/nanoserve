"""Kaggle GPU kernel (one T4, internet on): the tensor-core grouped attention
kernel (NANOSERVE_FUSED_ATTN=3) on the T4 shared-prefix row against vLLM
(docs/tc_t4.md, "The prediction"; scored by bench/tc_t4_summary.py).

Clones nanoserve at SHA and runs its scripts/repro_t4.py with

    NANOSERVE_PARTS = PARTS (below), in that order, each under repro_t4's
    own caps:
      setup          the checkout at SHA, uv sync, vLLM 0.34.0 in its own venv
      cuda           tests/test_fused_rope_attention.py on the GPU (a skip
                     fails the part)
      attn_correct   bench.fused_attn_bench correct, every sweep variant,
                     the tensor-core ones included, against the torch
                     reference and the unfused path, plus graph replay
      attn_sweep     bench.fused_attn_bench micro at the 1.5B attention
                     shape: contexts 80 and 396, batch 8 and 32, rows
                     unshared and sharing a 320-token prefix, split 1, 2, 4
      stepprof       bench.stepprof on the compiled engine, batch 8 and 32,
                     contexts 80 and 396, NANOSERVE_FUSED_ATTN 1 then 3
      headline_tcab  shared-prefix, concurrency 8 and 32, 3 runs: vLLM,
                     nanoserve_prefix (per-head kernel) and
                     nanoserve_prefix_tc (tensor-core kernel), vLLM first,
                     then the reverse order

Every file lands in OUT (repro_t4 writes its own tar.gz next to it). The
session stops itself at SESSION_S. __SHA__ is replaced at push time:

    NANOSERVE_SHA=<commit> python scripts/kaggle_tc_t4.py
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import threading
import time

SHA = os.environ.get("NANOSERVE_SHA", "__SHA__")
SRC = "/tmp/nanoserve-src"
OUT = "/kaggle/working/out"
PARTS = "setup,cuda,attn_correct,attn_sweep,stepprof,headline_tcab"
# the environment repro_t4 runs with: the fused kernel's GPU tests, the two
# kernels the step profile compares, and room for three servers per compare
ENV = {
    "NANOSERVE_PARTS": PARTS,
    "NANOSERVE_OUT": OUT,
    "NANOSERVE_REPO": "/tmp/nanoserve-repro",
    "NANOSERVE_CUDA_TESTS": "tests/test_fused_rope_attention.py",
    "NANOSERVE_STEPPROF_FLAGS": "1 3",
    "NANOSERVE_COMPARE_CAP_S": "2400",
}
SESSION_S = 9000
T0 = time.time()


def hard_stop() -> None:
    print(f"\nSESSION_S {SESSION_S} reached: stopping", flush=True)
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
    stop = threading.Timer(SESSION_S, hard_stop)
    stop.daemon = True
    stop.start()
    rc = subprocess.call(
        f"rm -rf {SRC} && git clone -q https://github.com/Savi-Swar/nanoserve.git {SRC}"
        f" && git -C {SRC} checkout -q {SHA}",
        shell=True,
    )
    if rc:
        raise SystemExit(f"clone or checkout failed: rc {rc}")
    rc = subprocess.call(
        [sys.executable, f"{SRC}/scripts/repro_t4.py"], env=run_env(SHA), cwd="/tmp"
    )
    print(f"\nrepro_t4 rc={rc} in {(time.time() - T0) / 60:.1f} min", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
