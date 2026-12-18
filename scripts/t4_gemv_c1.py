"""The T4 skinny-GEMM table served at concurrency 1 against vLLM
(docs/gemv_c1.md): the roadmap's 100%-of-vLLM row at concurrency 1.

    python3 scripts/t4_gemv_c1.py                 # at REF below
    NANOSERVE_SHA=<commit> python3 scripts/t4_gemv_c1.py
    NANOSERVE_GEMV_MODE=gate python3 scripts/t4_gemv_c1.py

Self-contained like scripts/t4_gprefill_default.py, so it can be uploaded
as text to a GPU host and run from any directory: it clones the repo at a
pinned commit into /content and runs scripts/repro_t4.py from that clone:

  1. setup: the checkout, uv sync, vLLM 0.34.0 in its own venv, versions
  2. gemv_gate: bench.gemv_check on paged_fused_graph_compiled at batch 1,
     2, 4 and 8, 128 tokens, 3 runs: the table against it off, token for
     token, and the engine's tokens/s with each
  3. short_gemv: vLLM, nanoserve_default and nanoserve_default_gemv on short
     prompts, concurrency 1 and 8, 3 runs, two orders

NANOSERVE_GEMV_MODE=gate stops after step 2.

This script sets none of NANOSERVE_GRAPH_PREFILL, NANOSERVE_FUSED_ATTN,
NANOSERVE_MERGE_PROJ or NANOSERVE_GEMV_TABLE: the engine's defaults are
what it measures, and bench.compare gives the table to the one server
that takes it.

Needs an NVIDIA T4 (16 GB), 4 CPU cores, 16 GB of host memory and network.
About 50 minutes; the gate alone about 15. Each compare session is capped at
30 minutes; the bundle is rewritten after every part. No secrets.

Output: /content/t4_gemv_c1_out and its .tar.gz (t4_gemv_gate_out in gate
mode).
"""

import os
import subprocess
import sys

REPO_URL = "https://github.com/Savi-Swar/nanoserve.git"
# the commit the run measures; NANOSERVE_SHA overrides it
# (the commit after it sets this line and adds the prediction's tests)
REF = "f8235aa4dc04"
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
BASE = "/content"
MODE = os.environ.get("NANOSERVE_GEMV_MODE", "session")
PARTS = {"gate": "gemv_gate", "session": "gemv_gate,short_gemv"}[MODE]
STEM = {"gate": "t4_gemv_gate", "session": "t4_gemv_c1"}[MODE]
REPO = os.path.join(BASE, "nanoserve-gemv-c1")
OUT = os.path.join(BASE, STEM + "_out")

ENV = {
    "NANOSERVE_MODEL": MODEL,
    "NANOSERVE_REPO": REPO,
    "NANOSERVE_OUT": OUT,
    "NANOSERVE_SHA": os.environ.get("NANOSERVE_SHA", ""),
    # six server starts per compare session, four of them a compile
    "NANOSERVE_COMPARE_CAP_S": "1800",
}
# the engines' defaults are the thing measured: nothing here may set them
UNSET = (
    "NANOSERVE_GRAPH_PREFILL",
    "NANOSERVE_FUSED_ATTN",
    "NANOSERVE_MERGE_PROJ",
    "NANOSERVE_GEMV_TABLE",
)


def run(cmd, env=None, cwd=BASE):
    print("\n$ " + " ".join(cmd), flush=True)
    full = dict(os.environ, **(env or {}))
    for k in UNSET:
        full.pop(k, None)
    return subprocess.run(cmd, cwd=cwd, env=full).returncode


def main():
    os.makedirs(BASE, exist_ok=True)
    if not os.path.isdir(os.path.join(REPO, ".git")):
        if run(["git", "clone", "-q", REPO_URL, REPO]):
            return 1
    want = ENV["NANOSERVE_SHA"] or REF
    if run(["git", "fetch", "-q", "origin"], cwd=REPO) or run(
        ["git", "checkout", "-q", want], cwd=REPO
    ):
        return 1
    sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True
    ).stdout.strip()
    env = ENV | {"NANOSERVE_SHA": sha}
    script = os.path.join(REPO, "scripts", "repro_t4.py")
    if run([sys.executable, "-u", script], env | {"NANOSERVE_PARTS": "setup"}):
        return 1
    return run([sys.executable, "-u", script], env | {"NANOSERVE_PARTS": PARTS})


if __name__ == "__main__":
    sys.exit(main())
