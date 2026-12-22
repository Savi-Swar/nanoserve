"""Kaggle GPU kernel (T4, internet on): the profile docs/lora_int8_t4.md
predicts from, before its study runs. Clones nanoserve at SHA, syncs the
pinned deps, then runs, in order and each under its own cap:

    tests    the LoRA tests on CUDA, the int8 bank's kernel and graph tests
             among them; if any fails the session stops         (cap 12 min)
    profile  bench.lora_delta_bench --int8-profile: a decode step's delta
             launches captured in one graph, on the fp16 bank and on the
             int8 bank (served config and the grid's best), mixed and idle
             rows, batch 8 and 32, 10 repeats                   (cap 20 min)
    quality  bench.lora_study --quality: the study's 50 adapters, fp16 bank
             against int8 bank, teacher-forced over 256 tokens  (cap 10 min)

Every file lands in OUT, bundled into a tar.gz rewritten after each part;
each part prints a compact JSON between ===RESULT <name>=== and ===END===.
__SHA__ is replaced at push time:

    NANOSERVE_SHA=<commit> python scripts/kaggle_lora_int8_profile.py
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
BUNDLE = "/kaggle/working/nanoserve_lora_int8_profile_t4.tar.gz"
T0 = time.time()

TESTS = (
    ".venv/bin/python -m pytest -q -rs tests/test_lora_int8.py "
    "tests/test_lora_int8_profile.py tests/test_lora_int8_study.py "
    "tests/test_lora_int8_quality.py tests/test_lora_delta.py "
    "tests/test_lora_graphs.py tests/test_lora_async_copy.py "
    "tests/test_lora_qkv.py tests/test_lora_study.py tests/test_lora.py"
)
PROFILE_ARGS = "--model Qwen/Qwen2.5-1.5B-Instruct --batch 8 32 --repeats 10"
PROFILE_JSON = "lora_int8_profile_t4.json"
QUALITY_JSON = "lora_int8_quality_t4.json"
CAPS_S = {"tests": 720, "profile": 1200, "quality": 600}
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

    t = time.time()
    r = sh(
        f".venv/bin/python -m bench.lora_delta_bench --int8-profile {PROFILE_ARGS} "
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
                    **{
                        k: round(c[f"{k}_ms"]["mean"], 4)
                        for k in ("fp16", "int8", "int8_best")
                    },
                    "ratio_median": round(c["int8_over_fp16"]["median"], 4),
                    "saved_ms": round(c["saved_ms"], 4),
                    "gb_per_s": c.get("gb_per_s"),
                }
                for c in d.get("cells", [])
            ],
            "minutes": minutes(),
            "part_minutes": minutes(t),
            **({"missing": d["error"]} if "missing" in d else {}),
        },
    )
    t = time.time()
    r = sh(
        ".venv/bin/python -m bench.lora_study --quality --device cuda "
        f"--model Qwen/Qwen2.5-1.5B-Instruct --out {OUT}/{QUALITY_JSON}",
        CAPS_S["quality"],
        log=f"{OUT}/quality.log",
    )
    q = load(f"{OUT}/{QUALITY_JSON}")
    emit(
        "quality",
        {
            "rc": r,
            "pooled": q.get("pooled"),
            "minutes": minutes(),
            "part_minutes": minutes(t),
            **({"missing": q["error"]} if "missing" in q else {}),
        },
    )
    print(f"\nALL DONE in {minutes()} min; bundle at {BUNDLE}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
