"""The captured prefill as the graphed engines' default, on short prompts
against vLLM on a T4 (docs/gprefill_default_2.md; the first prediction,
docs/gprefill_default.md, failed its gate).

    python3 scripts/t4_gprefill_default.py                 # at REF below
    NANOSERVE_SHA=<commit> python3 scripts/t4_gprefill_default.py
    NANOSERVE_GP_MODE=gate python3 scripts/t4_gprefill_default.py

Self-contained like scripts/t4_fused_default.py, so it can be uploaded as
text to a GPU host and run from any directory: it clones the repo at a
pinned commit into /content and runs scripts/repro_t4.py from that clone:

  1. setup: the checkout, uv sync, vLLM 0.34.0 in its own venv, versions
  2. gp_gate2: bench.gprefill_diag --gate, paged_fused_graph and
     paged_fused_graph_compiled at max batch 1, 8 and 32, 128 tokens: as
     they start (the captured prefill) against the same padded prefill run
     eagerly, token for token; flips against eager reported
  3. short_gp: vLLM, nanoserve_default and nanoserve_default_eager on short
     prompts, concurrency 1, 8 and 32, 3 runs, two orders

NANOSERVE_GP_MODE=gate stops after step 2: the check the pull request that
changes the default runs on its own head before it merges.
NANOSERVE_GP_MODE=diag runs setup and bench.gprefill_diag only (the
diagnostic after the first gate failed; about 6 minutes).

This script sets neither NANOSERVE_GRAPH_PREFILL nor NANOSERVE_FUSED_ATTN:
the engine's defaults are what it measures.

Needs an NVIDIA T4 (16 GB), 4 CPU cores, 16 GB of host memory and network.
About 70 minutes; the gate alone about 6. Each compare session is capped at
40 minutes; the bundle is rewritten after every part. No secrets.

Output: /content/t4_gprefill_default_out and its .tar.gz
(t4_gprefill_gate_out in gate mode).
"""

import os
import subprocess
import sys

REPO_URL = "https://github.com/Savi-Swar/nanoserve.git"
# the commit the run measures; NANOSERVE_SHA overrides it
# (the commit after it sets this line and adds the prediction's tests)
REF = "8852c74a0920"
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
BASE = "/content"
MODE = os.environ.get("NANOSERVE_GP_MODE", "session")
# the gate docs/gprefill_default_2.md pre-registers (gp_gate, the first
# one, failed: docs/gprefill_default.md)
GATE = "gp_gate2"
PARTS = {"gate": GATE, "diag": "gp_diag", "session": GATE + ",short_gp"}[MODE]
STEM = {
    "gate": "t4_gprefill_gate",
    "diag": "t4_gprefill_diag",
    "session": "t4_gprefill_default",
}[MODE]
REPO = os.path.join(BASE, "nanoserve-gprefill-default")
OUT = os.path.join(BASE, STEM + "_out")

ENV = {
    "NANOSERVE_MODEL": MODEL,
    "NANOSERVE_REPO": REPO,
    "NANOSERVE_OUT": OUT,
    "NANOSERVE_SHA": os.environ.get("NANOSERVE_SHA", ""),
    # nine server starts per compare session, six of them a compile
    "NANOSERVE_COMPARE_CAP_S": "2400",
}
# the engines' defaults are the thing measured: nothing here may set them
UNSET = ("NANOSERVE_GRAPH_PREFILL", "NANOSERVE_FUSED_ATTN")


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
