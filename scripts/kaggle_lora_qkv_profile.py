"""Kaggle GPU kernel (T4, internet on): the profile docs/lora_qkv_t4.md
predicts from, before its study runs. Clones nanoserve at SHA, syncs the
pinned deps, then runs, in order and each under its own cap:

    tests    the LoRA tests on CUDA, the fused q/k/v kernel's and the
             all-base skip's among them; if any fails the session stops
                                                                (cap 12 min)
    clock    whether this card's SM clock can be pinned here: nvidia-smi
             -lgc to 1,100 MHz, one sample read under load, then -rgc. The
             prediction's clock control takes this form or another by it
                                                                 (cap 2 min)
    profile  bench.lora_delta_bench --qkv-profile: a decode step's delta launches captured
             in one graph, per projection and fused, mixed and idle rows,
             batch 8 and 32, 10 repeats                         (cap 20 min)

Every file lands in OUT, bundled into a tar.gz rewritten after each part;
each part prints a compact JSON between ===RESULT <name>=== and ===END===.
__SHA__ is replaced at push time:

    NANOSERVE_SHA=<commit> python scripts/kaggle_lora_qkv_profile.py
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tarfile
import time

SHA = os.environ.get("NANOSERVE_SHA", "__SHA__")
REPO = "/tmp/nanoserve"
OUT = "/kaggle/working/out"
BUNDLE = "/kaggle/working/nanoserve_lora_qkv_profile_t4.tar.gz"
T0 = time.time()

TESTS = (
    ".venv/bin/python -m pytest -q -rs tests/test_lora_qkv.py "
    "tests/test_lora_qkv_profile.py tests/test_lora_graphs.py "
    "tests/test_lora_delta.py tests/test_lora_study.py tests/test_lora.py"
)
PROFILE_ARGS = "--model Qwen/Qwen2.5-1.5B-Instruct --batch 8 32 --repeats 10"
PROFILE_JSON = "lora_qkv_profile_t4.json"
CLOCK_MHZ = 1100
CAPS_S = {"tests": 720, "clock": 120, "profile": 1200}
UNSET = ("VIRTUAL_ENV", "PIP_TARGET", "NANOSERVE_LORA_KERNEL")


def minutes(since: float = T0) -> float:
    return round((time.time() - since) / 60, 1)


def sh(cmd: str, cap_s: float | None = None, cwd: str = REPO, env=None, log=None):
    """Run cmd under bash in its own session and return its exit code (124
    on timeout, after killing the whole group). With log, the output is
    tee'd there under pipefail, so the code is cmd's, not tee's."""
    print(f"\n$ {cmd}  [{minutes()} min]", flush=True)
    if log:
        cmd = f"set -o pipefail; ( {cmd} ) 2>&1 | tee {log}"
    p = subprocess.Popen(
        cmd,
        shell=True,
        cwd=cwd,
        env=dict(os.environ, **(env or {})),
        executable="/bin/bash",
        start_new_session=True,
    )
    try:
        return p.wait(timeout=cap_s)
    except subprocess.TimeoutExpired:
        print(f"TIMEOUT after {cap_s} s: {cmd}", flush=True)
        os.killpg(p.pid, 9)
        p.wait()
        return 124


def out(cmd: str, cwd: str = REPO) -> str:
    r = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True)
    return r.stdout.strip()


def load(path: str) -> dict:
    try:
        with open(path) as f:
            return json.load(f)
    except Exception as ex:  # noqa: BLE001
        return {"missing": path, "error": repr(ex)}


def bundle():
    with tarfile.open(BUNDLE + ".tmp", "w:gz") as t:
        t.add(OUT, arcname="out")
    os.replace(BUNDLE + ".tmp", BUNDLE)
    print(f"bundle {BUNDLE}: {os.path.getsize(BUNDLE) / 1024:.0f} KB", flush=True)


def emit(name: str, obj: dict):
    """Writes OUT/<name>.result.json and prints it between markers, in
    pieces of at most 900 characters (a browser read copies about 1 KB):
    ===RESULT name 1/2=== ... ===END=== ; join the pieces in order."""
    with open(f"{OUT}/{name}.result.json", "w") as f:
        json.dump(obj, f)
    text = json.dumps(obj, separators=(",", ":"))
    parts = [text[i : i + 900] for i in range(0, len(text), 900)] or [""]
    for i, part in enumerate(parts, 1):
        tag = name if len(parts) == 1 else f"{name} {i}/{len(parts)}"
        print(f"===RESULT {tag}===", flush=True)
        print(part, flush=True)
        print("===END===", flush=True)
    bundle()


def clock_probe() -> dict:
    """Try to pin the SM clock, read it under a short load, then reset."""
    lock = subprocess.run(
        ["nvidia-smi", "-lgc", f"{CLOCK_MHZ},{CLOCK_MHZ}"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    load = out(
        ".venv/bin/python -c 'import torch, subprocess; "
        'a = torch.randn(4096, 4096, device="cuda", dtype=torch.half); '
        "[a @ a for _ in range(400)]; "
        'print(subprocess.check_output(["nvidia-smi", '
        '"--query-gpu=clocks.sm,power.draw", "--format=csv,noheader"], '
        "text=True).strip()); torch.cuda.synchronize()'"
    )
    reset = subprocess.run(
        ["nvidia-smi", "-rgc"], capture_output=True, text=True, timeout=60
    )
    return {
        "lock_rc": lock.returncode,
        "lock_out": (lock.stdout + lock.stderr).strip()[:400],
        "under_load": load[:200],
        "reset_rc": reset.returncode,
        "reset_out": (reset.stdout + reset.stderr).strip()[:400],
    }


def main() -> int:
    if not re.fullmatch(r"[0-9a-f]{40}", SHA):
        raise SystemExit(f"SHA must be a full 40-hex commit, got {SHA!r}")
    os.makedirs(OUT, exist_ok=True)
    for k in sorted(os.environ):
        if k.startswith("UV_") or k in UNSET:
            print(f"unset {k}={os.environ.pop(k)}", flush=True)

    sh("nvidia-smi", 60, cwd="/", log=f"{OUT}/nvidia-smi.log")
    rc = {
        "rc_uv": sh(f"{sys.executable} -m pip install -q uv", 300, cwd="/"),
        "rc_clone": sh(
            f"rm -rf {REPO} && git clone -q "
            f"https://github.com/Savi-Swar/nanoserve.git {REPO}",
            300,
            cwd="/",
        ),
    }
    rc["rc_checkout"] = sh(f"git checkout -q {SHA} && git log --oneline -1", 60)
    rc["rc_sync"] = sh("uv sync -q --python 3.12", 900)
    ver = out(
        ".venv/bin/python -c 'import torch, triton; "
        "print(torch.__version__); print(triton.__version__); "
        "print(torch.cuda.get_device_name(0))'"
    ).splitlines()
    ver += [None] * (3 - len(ver))
    emit(
        "setup",
        {
            "sha": out("git rev-parse HEAD"),
            "sha_pinned": SHA,
            "dirty": out("git status --porcelain"),
            **rc,
            "torch": ver[0],
            "triton": ver[1],
            "gpu": ver[2],
            "minutes": minutes(),
        },
    )
    if any(rc.values()):
        raise SystemExit(f"setup failed: {rc}")

    t = time.time()
    log = f"{OUT}/tests.log"
    r = sh(TESTS, CAPS_S["tests"], log=log)
    try:
        lines = open(log).read().splitlines()
    except OSError:
        lines = []
    last = lines[-1] if lines else ""
    ok = r == 0 and " passed" in last and "failed" not in last and "error" not in last
    emit(
        "tests",
        {
            "rc": r,
            "ok": ok,
            "last": last[:200],
            "failed": [x[:200] for x in lines if x.startswith(("FAILED", "ERROR"))][:8],
            "skipped": [x[:200] for x in lines if x.startswith("SKIPPED")][:8],
            "minutes": minutes(),
            "part_minutes": minutes(t),
        },
    )
    if not ok:
        raise SystemExit("the LoRA tests did not pass on CUDA")

    try:
        clock = clock_probe()
    except Exception as ex:  # noqa: BLE001
        clock = {"error": repr(ex)}
    emit("clock", {**clock, "minutes": minutes()})

    t = time.time()
    r = sh(
        f".venv/bin/python -m bench.lora_delta_bench --qkv-profile {PROFILE_ARGS} "
        f"--out {OUT}/{PROFILE_JSON}",
        CAPS_S["profile"],
        log=f"{OUT}/profile.log",
    )
    d = load(f"{OUT}/{PROFILE_JSON}")
    emit(
        "profile",
        {
            "rc": r,
            "best": d.get("best"),
            "cells": [
                {
                    "M": c["M"],
                    "rows": c["rows"],
                    "per_proj_ms": round(c["per_proj_ms"]["mean"], 4),
                    "fused_ms": round(c["fused_ms"]["mean"], 4),
                    "ratio_median": round(c["fused_over_per_proj"]["median"], 4),
                    "bitwise_equal": c["bitwise_equal"],
                }
                for c in d.get("cells", [])
            ],
            "minutes": minutes(),
            "part_minutes": minutes(t),
            **({"missing": d["error"]} if "missing" in d else {}),
        },
    )
    print(f"\nALL DONE in {minutes()} min; bundle at {BUNDLE}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
