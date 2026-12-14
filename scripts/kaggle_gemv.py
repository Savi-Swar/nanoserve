"""Kaggle kernel: decode GEMMs on one T4, before and after, in one session.

Pushed as a GPU + internet script kernel (saviturswarup1/nanoserve-gemv),
the same way as scripts/kaggle_vllm_compare.py: clone this repo at a pinned
commit (__SHA__ is replaced at push time), uv sync, then:

1. tests/test_skinny_gemm.py on CUDA: the Triton kernel against torch at
   the model's shapes, every M, split-K on and off, inside a CUDA graph.
2. bench.gemv_bench: kernel vs torch per (projection shape, M), interleaved
   repeats, the bandwidth floor and a measured copy bandwidth; writes the
   dispatch table the "on" variants read.
3. bench.stepprof on paged_fused_graph at batch 8 and 32 with the variants
   off / merge / merge_gemv interleaved per repeat: step ms, GPU busy and
   GEMM ms and calls per step.
4. bench.gemv_check: served greedy tokens and tok/s through the real
   engine per variant (off as the reference), interleaved; plus the
   compiled graph engine's tokens per variant at batch 8.

Everything lands in /kaggle/working/out for `kaggle kernels output`.
NANOSERVE_BENCH=0 NANOSERVE_BATCHES="1 2 4" NANOSERVE_LABEL=t4_gemv_small
reruns 3 and 4 at other batches against the committed dispatch table.

    NANOSERVE_SHA=<commit> python scripts/kaggle_gemv.py
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

# This session's results were measured before the fused attention launch
# became the paged fused engines' default on CUDA (docs/fused_default.md).
# A rerun keeps it off, as those results ran, unless the caller sets the
# variable.
os.environ.setdefault("NANOSERVE_FUSED_ATTN", "0")

SHA = os.environ.get("NANOSERVE_SHA", "__SHA__")
MODEL = os.environ.get("NANOSERVE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
REPEATS = os.environ.get("NANOSERVE_REPEATS", "3")
BATCHES = os.environ.get("NANOSERVE_BATCHES", "8 32")
# "0": skip the microbench and use the committed T4 dispatch table (a
# stepprof-only session, e.g. the small batches after the main run)
BENCH = os.environ.get("NANOSERVE_BENCH", "1") != "0"
LABEL = os.environ.get("NANOSERVE_LABEL", "t4_gemv")
REPO = "/tmp/nanoserve"
OUT = "/kaggle/working/out"
TABLE = "results/gemv_dispatch_t4.json"


def sh(cmd: str, cwd: str | None = None, check: bool = True, log: str | None = None):
    print(f"\n$ {cmd}", flush=True)
    if log:
        # keep the log and still fail on the command's own exit code
        cmd = f"set -o pipefail; ({cmd}) 2>&1 | tee {log}"
    return subprocess.run(
        cmd, shell=True, cwd=cwd, check=check, executable="/bin/bash"
    ).returncode


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    for k in sorted(os.environ):
        if k.startswith("UV_") or k in ("VIRTUAL_ENV", "PIP_TARGET"):
            print(f"unset {k}={os.environ.pop(k)}", flush=True)
    sh("nvidia-smi", log=f"{OUT}/nvidia_smi.txt")
    sh(
        f"rm -rf {REPO} && git clone -q https://github.com/Savi-Swar/nanoserve.git {REPO}"
    )
    sh(f"git checkout -q {SHA} && git log --oneline -1", cwd=REPO)
    sh(f"{sys.executable} -m pip install -q uv")
    sh("uv sync -q --python 3.12", cwd=REPO)
    sh(
        ".venv/bin/python -c 'import torch, triton; print(torch.__version__, "
        "triton.__version__, torch.cuda.get_device_name(0))'",
        cwd=REPO,
    )
    py = ".venv/bin/python"
    rc = 0
    rc |= sh(
        f"{py} -m pytest -q tests/test_skinny_gemm.py tests/test_decode_gemm.py",
        cwd=REPO,
        check=False,
        log=f"{OUT}/pytest_cuda.txt",
    )
    if BENCH:
        rc |= sh(
            f"{py} -m bench.gemv_bench --model {MODEL} --label t4 --repeats 7",
            cwd=REPO,
            check=False,
            log=f"{OUT}/gemv_bench.txt",
        )
    if os.path.exists(f"{REPO}/{TABLE}"):
        rc |= sh(
            f"{py} -m bench.stepprof --device cuda --model {MODEL} "
            f"--engines paged_fused_graph --batches {BATCHES} --steps 20 "
            f"--variants off merge merge_gemv --repeats {REPEATS} "
            f"--gemv-table {TABLE} --label {LABEL}",
            cwd=REPO,
            check=False,
            log=f"{OUT}/stepprof.txt",
        )
        if BENCH:
            rc |= sh(
                f"{py} -m bench.gemv_check --model {MODEL} --batch {BATCHES} "
                f"--runs {REPEATS} --gemv-table {TABLE} --compiled-batch 8 "
                "--label t4",
                cwd=REPO,
                check=False,
                log=f"{OUT}/gemv_check.txt",
            )
        else:  # served tokens at the small batches, no compiled engine
            rc |= sh(
                f"{py} -m bench.gemv_check --model {MODEL} --batch {BATCHES} "
                f"--runs {REPEATS} --gemv-table {TABLE} --label {LABEL}",
                cwd=REPO,
                check=False,
                log=f"{OUT}/gemv_check.txt",
            )
    for name in (
        "gemv_bench_t4.json",
        "gemv_dispatch_t4.json",
        f"stepprof_{LABEL}.json",
        "gemv_check_t4.json",
        f"gemv_check_{LABEL}.json",
    ):
        if os.path.exists(f"{REPO}/results/{name}"):
            shutil.copy(f"{REPO}/results/{name}", OUT)
    print(f"\nexit {rc}", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
