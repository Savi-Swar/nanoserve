"""Kaggle kernel: where a speculative verify step goes, on one T4.

The beat-vLLM screen (results/beat_screen_t4_*.md) left spec_cont at 36-46%
of vLLM with n-gram speculation and about 49 ms of wall time per verify step
at concurrency 1, with the split of that step unmeasured. This session
measures it.

Pushed as a GPU + internet script kernel (saviturswarup1/nanoserve-specprof),
the same way as scripts/kaggle_gemv.py: clone this repo at a pinned commit
(__SHA__ is replaced at push time), uv sync, then:

1. The speculative engines' equivalence tests (the step was split into
   helpers so it can be timed; output must not change). These load their
   models on the CPU, as in CI, with RUN_SLOW=1 for the real 0.5B one.
2. bench.spec_check: the grounded-edit prompts through the compiled graphed
   engine (reference), spec_cont and spec_graph; every row token-exact, and
   how many spec_graph steps replayed a captured graph.
3. bench.stepprof on the grounded-edit passages (one per row), batch 1 and
   4, three interleaved repeats, for
   - spec_cont: lookup, gather, build, forward, commit (scatter inside),
     other; GPU busy, GEMM ms and the top kernels per step;
   - spec_graph: the same drafts verified as extra rows of the compiled,
     graphed decode step (server/spec_graph.py);
   - paged: the same Hugging Face forward with one token per row, no drafts;
   - paged_fused_graph_compiled: the engine vLLM is compared against.

Everything lands in /kaggle/working/out for `kaggle kernels output`.

    NANOSERVE_SHA=<commit> python scripts/kaggle_specprof.py
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

SHA = os.environ.get("NANOSERVE_SHA", "__SHA__")
MODEL = os.environ.get("NANOSERVE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
REPEATS = os.environ.get("NANOSERVE_REPEATS", "3")
BATCHES = os.environ.get("NANOSERVE_BATCHES", "1 4")
ENGINES = os.environ.get(
    "NANOSERVE_ENGINES", "spec_cont spec_graph paged paged_fused_graph_compiled"
)
LABEL = os.environ.get("NANOSERVE_LABEL", "t4_spec")
REPO = "/tmp/nanoserve"
OUT = "/kaggle/working/out"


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
    py = ".venv/bin/python"
    rc = 0
    rc |= sh(
        f"RUN_SLOW=1 {py} -m pytest -q -k 'spec' "
        "tests/test_equivalence.py tests/test_engines_tiny.py tests/test_stepprof.py "
        "tests/test_spec_graph.py",
        cwd=REPO,
        check=False,
        log=f"{OUT}/pytest_spec.txt",
    )
    rc |= sh(
        f"{py} -m bench.spec_check --device cuda --model {MODEL} "
        f"--batch {BATCHES} --max-tokens 128 --label {LABEL}",
        cwd=REPO,
        check=False,
        log=f"{OUT}/spec_check.txt",
    )
    rc |= sh(
        f"{py} -m bench.stepprof --device cuda --model {MODEL} "
        f"--engines {ENGINES} --batches {BATCHES} --steps 20 "
        f"--prompt grounded-edit --repeats {REPEATS} --label {LABEL}",
        cwd=REPO,
        check=False,
        log=f"{OUT}/stepprof.txt",
    )
    for name in (f"stepprof_{LABEL}.json", f"spec_check_{LABEL}.json"):
        if os.path.exists(f"{REPO}/results/{name}"):
            shutil.copy(f"{REPO}/results/{name}", OUT)
    print(f"\nexit {rc}", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
