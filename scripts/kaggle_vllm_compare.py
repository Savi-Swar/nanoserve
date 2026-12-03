"""Kaggle kernel: nanoserve against vLLM on one T4, same client, same model.

Pushed as a GPU + internet script kernel (see HANDOFF.md section 1). It
clones this repo at a pinned commit, builds two venvs (nanoserve from
uv.lock; vLLM on its own, since it pins its own torch and transformers),
and runs bench.compare with vLLM as the reference at concurrency 1 and 8.
Everything it produces lands in /kaggle/working/out for `kaggle kernels
output` to pull.

    NANOSERVE_SHA=<commit> python scripts/kaggle_vllm_compare.py
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

SHA = os.environ.get("NANOSERVE_SHA", "__SHA__")
MODEL = os.environ.get("NANOSERVE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
ENGINE = os.environ.get("NANOSERVE_ENGINE", "paged_fused_graph")
RUNS = os.environ.get("NANOSERVE_RUNS", "5")
# the repo and both venvs live outside /kaggle/working, so the kernel output
# (everything under /kaggle/working) is only the results
REPO = "/tmp/nanoserve"
OUT = "/kaggle/working/out"
VLLM_VENV = "/tmp/venv-vllm"


def sh(cmd: str, cwd: str | None = None, check: bool = True) -> int:
    print(f"\n$ {cmd}", flush=True)
    return subprocess.run(cmd, shell=True, cwd=cwd, check=check).returncode


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    # the image's uv settings send installs to the system interpreter; log
    # them and clear them so each venv gets its own packages
    for k in sorted(os.environ):
        if k.startswith("UV_") or k in ("VIRTUAL_ENV", "PIP_TARGET"):
            print(f"unset {k}={os.environ.pop(k)}", flush=True)
    sh("nvidia-smi")
    sh(
        f"rm -rf {REPO} && git clone -q https://github.com/Savi-Swar/nanoserve.git {REPO}"
    )
    sh(f"git checkout -q {SHA} && git log --oneline -1", cwd=REPO)
    sh(f"{sys.executable} -m pip install -q uv")
    sh(f"uv venv -q --python 3.12 {VLLM_VENV}")
    # --python, not VIRTUAL_ENV: the Kaggle image points uv at the system
    # interpreter, and the first run installed vLLM there
    sh(f"uv pip install -q --python {VLLM_VENV}/bin/python vllm")
    sh(
        f"{VLLM_VENV}/bin/python -c 'import vllm, torch; print(vllm.__version__, torch.__version__)'"
    )
    sh("uv sync -q --python 3.12", cwd=REPO)
    sh(".venv/bin/python -c 'import sys; print(sys.prefix)'", cwd=REPO)
    sh(
        ".venv/bin/python -c 'import torch; print(torch.__version__, "
        "torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))'",
        cwd=REPO,
    )
    rc = sh(
        ".venv/bin/python -m bench.compare --servers vllm nanoserve "
        f"--vllm-python {VLLM_VENV}/bin/python --engine {ENGINE} --device cuda "
        f"--model {MODEL} --concurrency 1 8 --runs {RUNS} --wait-quiet 60 "
        "--max-swap-gb 0 --out results/compare_t4.json --md results/compare_t4.md",
        cwd=REPO,
        check=False,
    )
    for f in ("results/compare_t4.json", "results/compare_t4.md"):
        if os.path.exists(f"{REPO}/{f}"):
            shutil.copy(f"{REPO}/{f}", OUT)
    logs = f"{REPO}/results/compare_logs"
    if os.path.isdir(logs):
        shutil.copytree(logs, f"{OUT}/compare_logs", dirs_exist_ok=True)
    print(f"\nbench.compare exit {rc}", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
