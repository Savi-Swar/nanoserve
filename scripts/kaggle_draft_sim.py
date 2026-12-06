"""Kaggle kernel: greedy reference outputs for the grounded-edit prompts,
then every prompt-lookup policy in bench/draft_sim.py replayed against them.

Pushed as a GPU + internet script kernel (saviturswarup1/nanoserve-draftsim),
the same way as scripts/kaggle_specprof.py: clone at a pinned commit
(__SHA__ is replaced at push time), uv sync, generate with the compiled
graphed engine (32 rows, 256 tokens), replay. --expect-steps is the served
spec_graph verify steps per run on the same prompts
(results/beat_graph_t4_vllm_first.json: 10790 forwards over 5 runs), so a
replay that does not reproduce the engine fails the kernel.

    NANOSERVE_SHA=<commit> python scripts/kaggle_draft_sim.py
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

SHA = os.environ.get("NANOSERVE_SHA", "__SHA__")
MODEL = os.environ.get("NANOSERVE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
EXPECT = os.environ.get("NANOSERVE_EXPECT_STEPS", "2158")
LABEL = os.environ.get("NANOSERVE_LABEL", "t4")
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
    sh("nvidia-smi", log=f"{OUT}/nvidia_smi.txt")
    sh(
        f"rm -rf {REPO} && git clone -q https://github.com/Savi-Swar/nanoserve.git {REPO}"
    )
    sh(f"git checkout -q {SHA} && git log --oneline -1", cwd=REPO)
    sh(f"{sys.executable} -m pip install -q uv")
    sh("uv sync -q --python 3.12", cwd=REPO)
    rc = sh(
        f".venv/bin/python -m bench.draft_sim --generate --device cuda "
        f"--model {MODEL} --label {LABEL} --expect-steps {EXPECT}",
        cwd=REPO,
        check=False,
        log=f"{OUT}/draft_sim.txt",
    )
    for name in (f"grounded_edit_ref_{LABEL}.json", f"draft_sim_{LABEL}.json"):
        if os.path.exists(f"{REPO}/results/{name}"):
            shutil.copy(f"{REPO}/results/{name}", OUT)
    print(f"\nexit {rc}", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
