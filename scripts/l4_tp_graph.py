"""Tensor parallel with CUDA graphs at 7B on two L4s: the engine's defaults
on one GPU against the same on two (docs/tp_graph.md).

    python3 scripts/l4_tp_graph.py              # at REF below
    NANOSERVE_SHA=<commit> python3 scripts/l4_tp_graph.py

Self-contained like scripts/l4_tp.py, so it can be uploaded as text to a GPU
host and run from any directory: it clones the repo at a pinned commit into
/content and runs scripts/repro_t4.py from that clone twice, with the
weight fetch in between:

  1. setup: the checkout, uv sync, vLLM 0.34.0 in its own venv (unused
     here; setup always builds it), versions
  2. Qwen2.5-7B-Instruct's weights fetched once into the Hugging Face cache
  3. tp_graph_l4: the GPUs' list, then short prompts at concurrency 32,
     3 runs: nanoserve_default on one GPU against nanoserve_default_tp on
     two, both paged_fused_graph_compiled with NANOSERVE_FUSED_ATTN=3 and
     the captured prefill, one session per order

Needs two NVIDIA GPUs with 24 GB each (written for two L4s), 8 CPU cores,
40 GB of host memory, about 40 GB of disk and network. About 28 minutes on
two L4s. The whole run stops at DEADLINE_S, whatever is still running
(killed by process group), so the session's cost has a ceiling; each
compare session is also capped at 15 minutes. No secrets.

Output: /content/l4_tp_graph_out and /content/l4_tp_graph_out.tar.gz.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time

REPO_URL = "https://github.com/Savi-Swar/nanoserve.git"
# the commit the run measures; NANOSERVE_SHA overrides it
# (the PR head adds this line, the prediction doc and tests to it)
REF = "3e455177bc41"  # the part's commit replaces it once the rehearsal passes
MODEL = "Qwen/Qwen2.5-7B-Instruct"
BASE = "/content"
REPO = os.path.join(BASE, "nanoserve-tpg")
OUT = os.path.join(BASE, "l4_tp_graph_out")
PARTS = "tp_graph_l4"
# 38 minutes from the start: at about $2.5 an hour for two L4s, 8 cores and
# 40 GB, about $1.6 at most (docs/tp_graph.md, the cost)
DEADLINE_S = 38 * 60
T0 = time.time()

ENV = {
    "NANOSERVE_MODEL": MODEL,
    "NANOSERVE_REPO": REPO,
    "NANOSERVE_OUT": OUT,
    "NANOSERVE_SHA": os.environ.get("NANOSERVE_SHA", ""),
    # a tensor-parallel server loads the 7B checkpoint once per rank, in turn
    "NANOSERVE_READY_TIMEOUT": "900",
    "NANOSERVE_COMPARE_CAP_S": "900",
}


def left() -> float:
    return DEADLINE_S - (time.time() - T0)


def run(cmd: list[str], env: dict | None = None, cwd: str = BASE) -> int:
    """cmd in its own session, stopped with its whole group at the deadline
    (124)."""
    print(f"\n$ {' '.join(cmd)}  [{(time.time() - T0) / 60:.1f} min]", flush=True)
    if left() <= 0:
        print("DEADLINE: not started", flush=True)
        return 124
    p = subprocess.Popen(
        cmd, cwd=cwd, env=dict(os.environ, **(env or {})), start_new_session=True
    )
    try:
        return p.wait(timeout=left())
    except subprocess.TimeoutExpired:
        print(f"DEADLINE after {DEADLINE_S} s: stopping {cmd[:3]}", flush=True)
        os.killpg(p.pid, signal.SIGKILL)
        p.wait()
        return 124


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
