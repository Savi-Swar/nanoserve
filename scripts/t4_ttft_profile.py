"""Where time to first token goes at concurrency 1 on a T4, nanoserve and
vLLM, short prompts (docs/ttft_profile.md). A profile, not a scored run.

    python3 scripts/t4_ttft_profile.py                 # at REF below
    NANOSERVE_SHA=<commit> python3 scripts/t4_ttft_profile.py

Self-contained like scripts/t4_fused_default.py, so it can be uploaded as
text to a GPU host and run from any directory: it clones the repo at a
pinned commit into /content and runs scripts/repro_t4.py from that clone:

  1. setup: the checkout, uv sync, vLLM 0.34.0 in its own venv, versions
  2. ttft_prof: bench.ttft_spans in two orders, bench.stepprof at batch 1
     and 8 with the fused launch off and on, scripts/vllm_stepprof.py at
     batch 1 and 8, bench.admitprof's batch-1 admission split with the
     prefill eager and captured (scripts/repro_t4.py says each)

This script sets no NANOSERVE_FUSED_ATTN: the engine's defaults are what it
profiles, and the parts that switch the launch set it themselves.

Needs an NVIDIA T4 (16 GB), 4 CPU cores, 16 GB of host memory and network.
About 80 minutes. The bundle is rewritten after every part. No secrets.

Output: /content/t4_ttft_profile_out and /content/t4_ttft_profile_out.tar.gz
"""

import os
import subprocess
import sys

REPO_URL = "https://github.com/Savi-Swar/nanoserve.git"
# the commit the run profiles; NANOSERVE_SHA overrides it
# (the commit after it sets this line and adds tests/test_ttft_profile.py)
REF = "009163185db4"
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
BASE = "/content"
PARTS = "ttft_prof"
STEM = "t4_ttft_profile"
REPO = os.path.join(BASE, "nanoserve-ttft-profile")
OUT = os.path.join(BASE, STEM + "_out")

ENV = {
    "NANOSERVE_MODEL": MODEL,
    "NANOSERVE_REPO": REPO,
    "NANOSERVE_OUT": OUT,
    "NANOSERVE_SHA": os.environ.get("NANOSERVE_SHA", ""),
}


def run(cmd, env=None, cwd=BASE):
    print("\n$ " + " ".join(cmd), flush=True)
    full = dict(os.environ, **(env or {}))
    full.pop("NANOSERVE_FUSED_ATTN", None)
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
