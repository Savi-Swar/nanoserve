"""Kaggle CPU kernel: bench/hostprof.py on a Kaggle host, no GPU quota.

The served spec_graph step on the T4 carries about 5 ms of serving cost per
step at concurrency 1 (results/step_breakdown_t4.json). bench.hostprof times
the host side of that step with the GPU forward replaced by a fixed wait. A
Mac is a different CPU from the T4 machines, so this runs it on a Kaggle
CPU host instead. Pushed as a CPU + internet script kernel; __SHA__ is
replaced at push time.

    NANOSERVE_SHA=<commit> python scripts/kaggle_hostprof.py
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

SHA = os.environ.get("NANOSERVE_SHA", "__SHA__")
LABEL = os.environ.get("NANOSERVE_LABEL", "kaggle_cpu")
REPO = "/tmp/nanoserve"
OUT = "/kaggle/working/out"


def sh(cmd: str, cwd: str | None = None, check: bool = True, log: str | None = None):
    print(f"\n$ {cmd}", flush=True)
    if log:
        cmd = f"set -o pipefail; ({cmd}) 2>&1 | tee {log}"
    return subprocess.run(
        cmd, shell=True, cwd=cwd, check=check, executable="/bin/bash"
    ).returncode


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    for k in sorted(os.environ):
        if k.startswith("UV_") or k in ("VIRTUAL_ENV", "PIP_TARGET"):
            print(f"unset {k}={os.environ.pop(k)}", flush=True)
    sh("nproc && lscpu | head -20 && free -g", log=f"{OUT}/cpu.txt")
    sh(
        f"rm -rf {REPO} && git clone -q https://github.com/Savi-Swar/nanoserve.git {REPO}"
    )
    sh(f"git checkout -q {SHA} && git log --oneline -1", cwd=REPO)
    sh(f"{sys.executable} -m pip install -q uv")
    sh("uv sync -q --python 3.12", cwd=REPO)
    rc = sh(
        f".venv/bin/python -m bench.hostprof --label {LABEL} --runs 3 "
        f"--logdir {OUT}/logs",
        cwd=REPO,
        check=False,
        log=f"{OUT}/hostprof.txt",
    )
    name = f"hostprof_{LABEL}.json"
    if os.path.exists(f"{REPO}/results/{name}"):
        shutil.copy(f"{REPO}/results/{name}", OUT)
    print(f"\nexit {rc}", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
