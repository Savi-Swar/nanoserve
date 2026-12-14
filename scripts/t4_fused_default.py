"""The fused attention launch as the engine's default, on short prompts
against vLLM on a T4 (docs/fused_default.md).

    python3 scripts/t4_fused_default.py                 # at REF below
    NANOSERVE_SHA=<commit> python3 scripts/t4_fused_default.py
    NANOSERVE_FD_MODE=gate python3 scripts/t4_fused_default.py

Self-contained like scripts/l4_pack_attn.py, so it can be uploaded as text to
a GPU host and run from any directory: it clones the repo at a pinned commit
into /content and runs scripts/repro_t4.py from that clone:

  1. setup: the checkout, uv sync, vLLM 0.34.0 in its own venv, versions
  2. cuda: tests/test_fused_rope_attention.py on the card (the kernel against
     its reference; a skip fails the part)
  3. fused_gate: bench.fused_attn_bench gate, the paged fused engines as they
     start with NANOSERVE_FUSED_ATTN unset against the same engines with the
     launch off, max batch 1, 8 and 32, token for token
  4. short_fd: vLLM, nanoserve_default and nanoserve_default_unfused on short
     prompts, concurrency 1, 8 and 32, 3 runs, two orders

NANOSERVE_FD_MODE=gate stops after step 3: the check the pull request that
changes the default ran on its own head before it merged.

This script sets no NANOSERVE_FUSED_ATTN: the default is what it measures.

Needs an NVIDIA T4 (16 GB), 4 CPU cores, 16 GB of host memory and network.
About 70 minutes; the gate alone about 15. Each compare session is capped at
40 minutes; the bundle is rewritten after every part. No secrets.

Output: /content/t4_fused_default_out and /content/t4_fused_default_out.tar.gz
(t4_fused_gate_out in gate mode).
"""

import os
import subprocess
import sys

REPO_URL = "https://github.com/Savi-Swar/nanoserve.git"
# the commit the run measures; NANOSERVE_SHA overrides it
# (the PR head adds this line, the prediction doc and tests to it)
REF = "d5e5d8a2d8f7"
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
BASE = "/content"
MODE = os.environ.get("NANOSERVE_FD_MODE", "session")
GATE = "cuda,fused_gate"
PARTS = {"gate": GATE, "session": GATE + ",short_fd"}[MODE]
STEM = {"gate": "t4_fused_gate", "session": "t4_fused_default"}[MODE]
REPO = os.path.join(BASE, "nanoserve-fused-default")
OUT = os.path.join(BASE, STEM + "_out")

ENV = {
    "NANOSERVE_MODEL": MODEL,
    "NANOSERVE_REPO": REPO,
    "NANOSERVE_OUT": OUT,
    "NANOSERVE_SHA": os.environ.get("NANOSERVE_SHA", ""),
    "NANOSERVE_CUDA_TESTS": "tests/test_fused_rope_attention.py",
    # nine server starts per compare session, six of them a compile
    "NANOSERVE_COMPARE_CAP_S": "2400",
}


def run(cmd, env=None, cwd=BASE):
    print("\n$ " + " ".join(cmd), flush=True)
    full = dict(os.environ, **(env or {}))
    # the engines' default is the thing measured: nothing here may set it
    full.pop("NANOSERVE_FUSED_ATTN", None)
    return subprocess.run(cmd, cwd=cwd, env=full).returncode


def main():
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


def _is_sha(ref):
    return len(ref) >= 7 and all(c in "0123456789abcdef" for c in ref)


if __name__ == "__main__":
    sys.exit(main())
