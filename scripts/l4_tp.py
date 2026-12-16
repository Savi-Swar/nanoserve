"""Tensor parallel at 7B on two L4s: one GPU against two on the same engine
(docs/tp_l4.md).

    python3 scripts/l4_tp.py                    # at REF below
    NANOSERVE_SHA=<commit> python3 scripts/l4_tp.py

Self-contained like scripts/l4_tc_serve.py, so it can be uploaded as text to
a GPU host and run from any directory: it clones the repo at a pinned
commit into /content and runs scripts/repro_t4.py from that clone twice,
with the weight fetch in between:

  1. setup: the checkout, uv sync, vLLM 0.34.0 in its own venv (unused
     here; setup always builds it), versions
  2. Qwen2.5-7B-Instruct's weights fetched once into the Hugging Face cache
  3. tp_l4: the GPUs' topology, the eager engine's decode step on one GPU,
     bench.tp_check (one GPU against two), nanoserve against nanoserve_tp
     on paged_fused at concurrency 8 and 32 in two orders, and the compiled
     engine with the tensor-core kernel on one GPU

Needs two NVIDIA GPUs with 24 GB each (written for two L4s), 8 CPU cores,
40 GB of host memory (a tensor-parallel rank loads the full checkpoint on
the CPU before it keeps its shard), about 40 GB of disk and network. About
70 minutes on two L4s. Each compare session is capped at 45 minutes; the
bundle is rewritten after every part. No secrets.

Output: /content/l4_tp_out and /content/l4_tp_out.tar.gz.
"""

from __future__ import annotations

import os
import subprocess
import sys

REPO_URL = "https://github.com/Savi-Swar/nanoserve.git"
# the commit the run measures; NANOSERVE_SHA overrides it
# (the PR head adds this line, the prediction doc and tests to it)
REF = "82126eff3207"
MODEL = "Qwen/Qwen2.5-7B-Instruct"
BASE = "/content"
REPO = os.path.join(BASE, "nanoserve-tp")
OUT = os.path.join(BASE, "l4_tp_out")
PARTS = "tp_l4"

ENV = {
    "NANOSERVE_MODEL": MODEL,
    "NANOSERVE_REPO": REPO,
    "NANOSERVE_OUT": OUT,
    "NANOSERVE_SHA": os.environ.get("NANOSERVE_SHA", ""),
    # a tensor-parallel server loads the 7B checkpoint once per rank, in turn
    "NANOSERVE_READY_TIMEOUT": "1800",
    "NANOSERVE_COMPARE_CAP_S": "2700",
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
