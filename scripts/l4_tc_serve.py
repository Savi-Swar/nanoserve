"""The tensor-core attention kernel served at 7B on an L4 against vLLM
(docs/l4_tc_serve.md).

    python3 scripts/l4_tc_serve.py                    # at REF below
    NANOSERVE_SHA=<commit> python3 scripts/l4_tc_serve.py

Self-contained like scripts/one_gpu_7b.py, so it can be uploaded as text to
a GPU host and run from any directory: it clones the repo at a pinned
commit into /content and runs scripts/repro_t4.py from that clone twice,
with the weight fetch in between:

  1. setup: the checkout, uv sync, vLLM 0.34.0 in its own venv, versions
  2. Qwen2.5-7B-Instruct's weights fetched once into the Hugging Face cache
  3. cuda (tests/test_fused_rope_attention.py on the card), stepprof
     (nanoserve's decode step with the per-head kernel, flag 1, and the
     tensor-core one, flag 3), short_tc and headline_tc (concurrency 8 and
     32, 3 runs, both server orders, flag 3), summary

Needs an NVIDIA GPU with 24 GB (written for an L4), 4 CPU cores, 32 GB of
host memory, about 40 GB of disk and network. About 80 minutes on an L4.
Each compare session is capped at 30 minutes and each profile at 20; the
bundle is rewritten after every part. No secrets.

Output: /content/l4_tc_serve_out and /content/l4_tc_serve_out.tar.gz.
"""

from __future__ import annotations

import os
import subprocess
import sys

REPO_URL = "https://github.com/Savi-Swar/nanoserve.git"
# the commit the run measures; NANOSERVE_SHA overrides it
# (the PR head adds this line, the prediction doc and tests to it)
REF = "da600813558c"
MODEL = "Qwen/Qwen2.5-7B-Instruct"
BASE = "/content"
REPO = os.path.join(BASE, "nanoserve-tc-serve")
OUT = os.path.join(BASE, "l4_tc_serve_out")
PARTS = "cuda,stepprof,short_tc,headline_tc,summary"

ENV = {
    "NANOSERVE_MODEL": MODEL,
    "NANOSERVE_REPO": REPO,
    "NANOSERVE_OUT": OUT,
    "NANOSERVE_SHA": os.environ.get("NANOSERVE_SHA", ""),
    "NANOSERVE_CUDA_TESTS": "tests/test_fused_rope_attention.py",
    "NANOSERVE_STEPPROF_FLAGS": "1 3",
    # two server starts per compare session, each a 7B load plus compile
    "NANOSERVE_READY_TIMEOUT": "1500",
    "NANOSERVE_COMPARE_CAP_S": "1800",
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
    fetch = (
        "from huggingface_hub import snapshot_download as s; "
        f"print(s({MODEL!r}, allow_patterns=['*.json', '*.safetensors', '*.txt']))"
    )
    if run([os.path.join(REPO, ".venv", "bin", "python"), "-c", fetch], cwd=REPO):
        return 1
    return run([sys.executable, "-u", script], env | {"NANOSERVE_PARTS": PARTS})


def _is_sha(ref: str) -> bool:
    return len(ref) >= 7 and all(c in "0123456789abcdef" for c in ref)


if __name__ == "__main__":
    sys.exit(main())
