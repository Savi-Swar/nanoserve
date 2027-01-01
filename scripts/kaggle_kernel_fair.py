"""Kaggle GPU kernel (one T4, internet on): the contiguous-KV decode kernel
against PyTorch SDPA with and without the key and value copies
(docs/kernel_fair_t4.md; scored by bench/kernel_fair_summary.py).

Clones nanoserve at SHA, runs uv sync, the kernel's GPU equivalence tests, and
bench.kernel_fair twice in two processes, arms in forward and then reversed
order. Writes setup.json, cuda.json, forward.json and reverse.json to OUT. No
secrets, no model weights. Every command has a cap and the whole session stops
at SESSION_S. __SHA__ is replaced at push time.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import time
import uuid

SHA = os.environ.get("NANOSERVE_SHA", "__SHA__")
OUT = os.environ.get("NANOSERVE_OUT", "/kaggle/working/out")
SRC = os.environ.get("NANOSERVE_SRC", "/tmp/nanoserve-src")
REPO = os.environ.get("NANOSERVE_URL", "https://github.com/Savi-Swar/nanoserve.git")
SESSION_S = 1500
# each file under its own command, so one cannot stand in for the other
TESTS = {
    "kernel": "tests/test_kernel_equivalence.py -k kernel_matches_sdpa",
    "fair": "tests/test_kernel_fair.py",
}
T0 = time.time()


def run(cmd: str, cap_s: float, cwd: str | None = None) -> tuple[int, str]:
    """(rc, output). The command's whole process group is killed at the cap or
    at the session's end, whichever is first; rc is then 124."""
    left = min(cap_s, SESSION_S - (time.time() - T0))
    if left <= 0:
        return 124, "no session time left"
    print(f"$ {cmd}", flush=True)
    p = subprocess.Popen(
        cmd,
        shell=True,
        cwd=cwd,
        start_new_session=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        out, _ = p.communicate(timeout=left)
        rc = p.returncode
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        out, _ = p.communicate()
        rc = 124
    print(out[-6000:], f"\nrc={rc}", flush=True)
    return rc, out


def save(name: str, doc: dict) -> None:
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/{name}.json", "w") as f:
        json.dump(doc, f, indent=1)
        f.write("\n")


def count(out: str, word: str) -> int:
    m = re.findall(rf"(\d+) {word}", out)
    return int(m[-1]) if m else 0


def main() -> int:
    if not re.fullmatch(r"[0-9a-f]{40}", SHA):
        raise SystemExit(f"SHA must be a full 40-hex commit, got {SHA!r}")
    rc, _ = run(
        f"rm -rf {SRC} && git clone -q {REPO} {SRC} && git -C {SRC} checkout -q {SHA}",
        240,
    )
    if rc:
        return rc
    session = uuid.uuid4().hex
    _, head = run("git rev-parse HEAD", 30, SRC)
    _, dirty = run("git status --porcelain", 30, SRC)
    _, smi = run("nvidia-smi -L", 30)
    rc_sync, _ = run("pip install -q uv && uv sync -q --frozen --python 3.12", 600, SRC)
    save(
        "setup",
        {
            "session": session,
            "sha": head.strip(),
            "dirty": dirty.strip(),
            "rc_sync": rc_sync,
            "nvidia_smi": smi.strip(),
        },
    )
    if rc_sync:
        return rc_sync
    env = "CUDA_VISIBLE_DEVICES=0 uv run --frozen python"
    cuda, rcs = {}, []
    for name, which in TESTS.items():
        rc, out = run(f"{env} -m pytest -q -rfEs {which}", 300, SRC)
        cuda[name] = {
            "rc": rc,
            "passed": count(out, "passed"),
            "skipped": count(out, "skipped"),
            "tail": out[-3000:],
        }
        save("cuda", cuda)
        rcs.append(rc)
    for order in ("forward", "reverse"):
        rc, _ = run(
            f"{env} -m bench.kernel_fair --order {order} --session {session} --out {OUT}/{order}.json",
            240,
            SRC,
        )
        rcs.append(rc)
    print(f"done in {(time.time() - T0) / 60:.1f} min, rcs {rcs}", flush=True)
    return max(rcs)


if __name__ == "__main__":
    sys.exit(main())
