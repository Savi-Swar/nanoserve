"""Kaggle kernel: the fused rotary + KV write + paged attention launch on a T4.

Pushed as a GPU + internet script kernel (saviturswarup1/nanoserve-attn),
modelled on scripts/kaggle_vllm_compare.py: clones this repo at a pinned
commit, builds the venv from uv.lock, then in one session:

1. the fused kernel's GPU tests (tests/test_fused_rope_attention.py, which
   skip on the Mac) and bench.fused_attn_bench correct: bit-exact against
   the unfused Triton path, close to the pure-torch reference, CUDA-graph
   replay after the inputs change;
2. bench.fused_attn_bench micro at the step-profile context (128 tokens,
   batch 8 and 32): the attention block per step, unfused vs fused vs
   attention alone, each in a CUDA graph, interleaved repeats;
3. the long-context sweep: context 512, 2048, 8192 at batch 1 and 8, split
   counts 1 to 32 for every variant (unfused, fused, fused GQA-grouped,
   attention alone);
4. bench.stepprof for paged_fused_graph and paged_fused_graph_compiled at
   batch 8 and 32 with NANOSERVE_FUSED_ATTN 0, 1 and 2, twice each,
   alternating (0, 1, 2, 0, 1, 2) so drift hits all of them;
5. bench.fused_attn_bench serve: both graph engines, flag 0 vs 1 vs 2, the
   same greedy requests through the engine loop, token exactness and tok/s.

Everything lands in /kaggle/working/out for `kaggle kernels output`.

    NANOSERVE_SHA=<commit> python scripts/kaggle_attn.py
"""

from __future__ import annotations

import glob
import os
import shutil
import subprocess
import sys

SHA = os.environ.get("NANOSERVE_SHA", "__SHA__")
MODEL = os.environ.get("NANOSERVE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
PHASES = os.environ.get(
    "NANOSERVE_PHASES", "test,correct,micro,longctx,stepprof,serve"
).split(",")
REPO = "/tmp/nanoserve"
OUT = "/kaggle/working/out"
PY = ".venv/bin/python"


def sh(cmd: str, cwd: str | None = REPO, check: bool = False) -> int:
    print(f"\n$ {cmd}", flush=True)
    rc = subprocess.run(cmd, shell=True, cwd=cwd, check=check).returncode
    print(f"[exit {rc}]", flush=True)
    return rc


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    for k in sorted(os.environ):
        if k.startswith("UV_") or k in ("VIRTUAL_ENV", "PIP_TARGET"):
            print(f"unset {k}={os.environ.pop(k)}", flush=True)
    sh("nvidia-smi", cwd=None)
    sh(
        f"rm -rf {REPO} && git clone -q https://github.com/Savi-Swar/nanoserve.git {REPO}",
        cwd=None,
        check=True,
    )
    sh(f"git checkout -q {SHA} && git log --oneline -1", check=True)
    sh(f"{sys.executable} -m pip install -q uv", cwd=None, check=True)
    sh("uv sync -q --python 3.12", check=True)
    sh(
        f"{PY} -c 'import torch, triton; print(torch.__version__, triton.__version__, "
        "torch.cuda.get_device_name(0))'"
    )
    rc = 0
    if "test" in PHASES:
        rc |= sh(
            f"{PY} -m pytest -q tests/test_fused_rope_attention.py "
            f"tests/test_kernel_equivalence.py > {OUT}/pytest.txt 2>&1; r=$?; "
            f"cat {OUT}/pytest.txt; exit $r"
        )
    if "correct" in PHASES:
        rc |= sh(f"{PY} -m bench.fused_attn_bench correct")
    if "micro" in PHASES:
        rc |= sh(
            f"{PY} -m bench.fused_attn_bench micro --ctx 128 --batches 8 32 "
            "--repeats 9 --label t4_short"
        )
    if "longctx" in PHASES:
        rc |= sh(
            f"{PY} -m bench.fused_attn_bench micro --ctx 512 2048 8192 --batches 1 8 "
            "--splits 1 2 4 8 16 32 --repeats 7 --label t4_longctx"
        )
    if "stepprof" in PHASES:
        for rep in (1, 2):
            for flag in (0, 1, 2):
                rc |= sh(
                    f"NANOSERVE_FUSED_ATTN={flag} {PY} -m bench.stepprof --device cuda "
                    f"--model {MODEL} --engines paged_fused_graph "
                    "paged_fused_graph_compiled --batches 8 32 --steps 20 --rows 200 "
                    f"--label t4_attn_f{flag}_r{rep}"
                )
    if "serve" in PHASES:
        rc |= sh(
            f"{PY} -m bench.fused_attn_bench serve --model {MODEL} --batch 32 "
            "--max-tokens 128 --runs 3 --label t4"
        )
    for f in glob.glob(f"{REPO}/results/fused_attn_*.json") + glob.glob(
        f"{REPO}/results/stepprof_t4_attn_*.json"
    ):
        shutil.copy(f, OUT)
    print(f"\nexit {rc}", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
