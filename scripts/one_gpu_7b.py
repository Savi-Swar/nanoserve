"""Qwen2.5-7B-Instruct on one 24 GB GPU against vLLM (docs/one_gpu_7b.md).

    python3 scripts/one_gpu_7b.py                     # at REF below
    NANOSERVE_SHA=<commit> python3 scripts/one_gpu_7b.py

Self-contained, so it can be uploaded as text to a GPU host (Modal, Colab,
Kaggle) and run with that host's python from any directory: it clones the
repo at a pinned commit into /content, then runs scripts/repro_t4.py from
that clone twice, with the weight fetch in between:

  1. setup: the checkout, uv sync, vLLM 0.34.0 in its own venv, versions
  2. the model's weights fetched once into the Hugging Face cache, so the
     first server start does not spend its ready timeout downloading 15 GB
  3. cuda (tests/test_fused_rope_attention.py on the card, the 7B attention
     shape among its cases), short_fused and headline_fused (concurrency 8
     and 32, 3 runs, both server orders), summary

Needs an NVIDIA GPU with 24 GB (written for an L4), 4 CPU cores, 32 GB of
host memory (nanoserve loads the fp16 weights through host memory), about
40 GB of disk and network. About 75 minutes on an L4. Each of the four compare sessions is capped
at 30 minutes; the bundle is rewritten after every part, so a run stopped
by its host keeps what finished. No secrets.

Output: /content/one_gpu_7b_out and /content/one_gpu_7b_out.tar.gz,
rewritten after each part.
"""

from __future__ import annotations

import os
import subprocess
import sys

REPO_URL = "https://github.com/Savi-Swar/nanoserve.git"
# the commit the run measures; NANOSERVE_SHA overrides it
# (the commit before this pin: the tree measured differs from it in this line only)
REF = "19cd8c3da8e7"
MODEL = "Qwen/Qwen2.5-7B-Instruct"
BASE = "/content"
REPO = os.path.join(BASE, "nanoserve-7b")
OUT = os.path.join(BASE, "one_gpu_7b_out")

ENV = {
    "NANOSERVE_MODEL": MODEL,
    "NANOSERVE_REPO": REPO,
    "NANOSERVE_OUT": OUT,
    "NANOSERVE_SHA": os.environ.get("NANOSERVE_SHA", ""),
    "NANOSERVE_CUDA_TESTS": "tests/test_fused_rope_attention.py",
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
    parts = "cuda,short_fused,headline_fused,summary"
    return run([sys.executable, "-u", script], env | {"NANOSERVE_PARTS": parts})


def _is_sha(ref: str) -> bool:
    return len(ref) >= 7 and all(c in "0123456789abcdef" for c in ref)


if __name__ == "__main__":
    sys.exit(main())
