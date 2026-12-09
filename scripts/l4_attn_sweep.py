"""Attention kernel candidates on an L4 at the 7B shape (docs/l4_attn_sweep.md).

    python3 scripts/l4_attn_sweep.py                  # at REF below
    NANOSERVE_SHA=<commit> python3 scripts/l4_attn_sweep.py

Self-contained like scripts/l4_7b_profile.py, so it can be uploaded as text
to a GPU host and run from any directory: it clones the repo at a pinned
commit into /content and runs scripts/repro_t4.py from that clone twice:

  1. setup: the checkout, uv sync, vLLM 0.34.0 in its own venv, versions
  2. attn_correct (every candidate against the torch reference, split 1
     and 4, plus a CUDA graph replay check of the tensor-core ones), then
     attn_sweep (the attention block alone at the 7B shape, the candidates
     next to the served kernels, split 1, 2 and 4)

No model weights. Needs an NVIDIA GPU (written for an L4), 4 CPU cores and
network. About 15 minutes on an L4; each part is capped at 20 minutes and
the bundle is rewritten after every part. No secrets.

Output: /content/l4_attn_sweep_out and /content/l4_attn_sweep_out.tar.gz.
"""

from __future__ import annotations

import os
import subprocess
import sys

REPO_URL = "https://github.com/Savi-Swar/nanoserve.git"
# the commit the run measures; NANOSERVE_SHA overrides it
# (the PR head adds this line, the prediction doc and tests to it)
REF = "0371622f2b28"
BASE = "/content"
REPO = os.path.join(BASE, "nanoserve-attn-sweep")
OUT = os.path.join(BASE, "l4_attn_sweep_out")
PARTS = "attn_correct,attn_sweep"

ENV = {
    "NANOSERVE_ATTN_SHAPE": "7b",
    "NANOSERVE_REPO": REPO,
    "NANOSERVE_OUT": OUT,
    "NANOSERVE_SHA": os.environ.get("NANOSERVE_SHA", ""),
}


def run(cmd: list[str], env: dict | None = None, cwd: str = BASE) -> int:
    print("\n$ " + " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=cwd, env=dict(os.environ, **(env or {}))).returncode


def main() -> int:
    os.makedirs(BASE, exist_ok=True)
    if not os.path.isdir(os.path.join(REPO, ".git")):
        if run(["git", "clone", "-q", REPO_URL, REPO]):
            return 1
    want = ENV["NANOSERVE_SHA"] or REF
    if run(["git", "fetch", "-q", "origin"], cwd=REPO) or run(
        ["git", "checkout", "-q", "--detach", f"origin/{want}"]
        if not _is_sha(want)
        else ["git", "checkout", "-q", want],
        cwd=REPO,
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


def _is_sha(ref: str) -> bool:
    return len(ref) >= 7 and all(c in "0123456789abcdef" for c in ref)


if __name__ == "__main__":
    sys.exit(main())
