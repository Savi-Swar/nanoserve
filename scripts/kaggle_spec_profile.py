"""Kaggle GPU kernel (T4, internet on): the draft-model speculation profile.

Clones nanoserve at SHA, syncs the pinned deps, then runs, in order and each
under its own cap:

    tests    the profile's tests (tests/test_spec_draft_profile.py); if any
             fails the session stops                              (cap 10 min)
    profile  scripts/spec_draft_profile.py on CUDA: per-forward costs, the
             served policy against plain decoding (5 runs), and one run per
             fixed draft length, with the GPU's clock, power and throttle
             reasons sampled every 0.5 s beside it                (cap 30 min)
    summary  bench/spec_draft_profile_summary.py on that output   (cap 5 min)

Every file lands in OUT, and OUT is bundled into a tar.gz rewritten after
each part. Each part prints a compact JSON between ===RESULT <name>=== and
===END=== (in pieces of at most 900 characters when longer). __SHA__ is
replaced at push time:

    NANOSERVE_SHA=<commit> python scripts/kaggle_spec_profile.py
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
BUNDLE = "/kaggle/working/nanoserve_spec_profile_t4.tar.gz"
T0 = time.time()

TESTS = ".venv/bin/python -m pytest -q -rs tests/test_spec_draft_profile.py"
PROFILE_ARGS = (
    "--device cuda --target Qwen/Qwen2.5-1.5B-Instruct "
    "--draft Qwen/Qwen2.5-0.5B-Instruct --runs 5 --max-tokens 128 --k 6 "
    "--fixed 1,2,3,4,6,8,12 --reps 30"
)
GPU_QUERY = (
    "nvidia-smi --query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,"
    "utilization.gpu,clocks_throttle_reasons.active --format=csv -lms 500"
)
CAPS_S = {"tests": 600, "profile": 1800, "summary": 300}
UNSET = ("VIRTUAL_ENV", "PIP_TARGET")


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


def profile_cmd() -> str:
    return f".venv/bin/python scripts/spec_draft_profile.py {PROFILE_ARGS} --out {OUT}"


def gpu_samples(path: str) -> dict:
    """Mean SM clock and power over the sampled rows, and the throttle
    reasons seen (the csv's last column, a bit mask in hex)."""
    mhz, watts, reasons = [], [], set()
    try:
        rows = open(path).read().splitlines()[1:]
    except OSError:
        return {"n": 0}
    for row in rows:
        c = [x.strip() for x in row.split(",")]
        if len(c) < 6:
            continue
        try:
            m, w = float(c[1].split()[0]), float(c[2].split()[0])
        except (ValueError, IndexError):
            continue  # a row counts only with both readings
        mhz.append(m)
        watts.append(w)
        reasons.add(c[5])
    if not mhz:
        return {"n": 0}
    return {
        "n": len(mhz),
        "sm_mhz_mean": round(sum(mhz) / len(mhz), 1),
        "sm_mhz_min": min(mhz),
        "sm_mhz_max": max(mhz),
        "power_w_mean": round(sum(watts) / len(watts), 1),
        "throttle_reasons": sorted(reasons),
    }


def profile() -> int:
    t = time.time()
    with open(f"{OUT}/gpu_samples.csv", "w") as f:
        watch = subprocess.Popen(GPU_QUERY.split(), stdout=f, stderr=subprocess.DEVNULL)
    try:
        rc = sh(profile_cmd(), CAPS_S["profile"], log=f"{OUT}/profile.log")
    finally:
        watch.terminate()
        watch.wait()
    d = load(f"{OUT}/spec_draft_profile.json")
    env = d.get("environment") or {}
    costs = d.get("costs") or {}
    emit(
        "profile",
        {
            "rc": rc,
            "minutes": minutes(),
            "part_minutes": minutes(t),
            "git": env.get("git"),
            "git_dirty": env.get("git_dirty"),
            "gpu": gpu_samples(f"{OUT}/gpu_samples.csv"),
            "plain_step_ms": (costs.get("plain_step_ms") or {}).get("median"),
            "draft_step_ms": (costs.get("draft_step_ms") or {}).get("median"),
            "served": {
                g: [round(r.get("speedup", 0), 3) for r in v["served"]["runs"]]
                for g, v in (d.get("groups") or {}).items()
            },
            **({"missing": d["error"]} if "missing" in d else {}),
        },
    )
    return rc


def summary() -> int:
    rc = sh(
        f".venv/bin/python -m bench.spec_draft_profile_summary {OUT} "
        f"--out {OUT}/summary.json",
        CAPS_S["summary"],
        log=f"{OUT}/summary.log",
    )
    s = load(f"{OUT}/summary.json")
    emit(
        "scored",
        {
            "rc": rc,
            "groups": {
                g: {
                    "served": round(v["served"]["speedup"]["mean"], 3),
                    "limit": v["limit"],
                    "ceilings": {
                        k: [c["k"], round(c["speedup"], 3)]
                        for k, c in v["ceilings"].items()
                    },
                }
                for g, v in (s.get("groups") or {}).items()
            },
        },
    )
    return rc


def main() -> int:
    if not re.fullmatch(r"[0-9a-f]{40}", SHA):
        raise SystemExit(f"SHA must be a full 40-hex commit, got {SHA!r}")
    os.makedirs(OUT, exist_ok=True)
    for k in sorted(os.environ):
        if k.startswith("UV_") or k in UNSET:
            print(f"unset {k}={os.environ.pop(k)}", flush=True)

    # ------------------------------------------------------------ setup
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
            # the nproc command (os.cpu_count can count more on a
            # container host)
            "nproc": out("nproc", cwd="/"),
            "minutes": minutes(),
        },
    )
    if any(rc.values()):
        raise SystemExit(f"setup failed: {rc}")

    # ------------------------------------------------------------ tests
    # If any fails, the session stops: nothing after it would mean anything.
    t = time.time()
    log = f"{OUT}/tests.log"
    r = sh(TESTS, CAPS_S["tests"], log=log)
    try:
        lines = open(log).read().splitlines()
    except OSError:
        lines = []
    last = lines[-1] if lines else ""
    ok = r == 0 and " passed" in last and not re.search(r"\d+ (failed|error)", last)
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
        raise SystemExit("the profile tests did not pass")

    # ------------------------------------------------------------ the profile
    rcs = {"profile": profile()}
    if rcs["profile"] == 0:
        rcs["summary"] = summary()
    emit("summary", {"sha": SHA, "rc": rcs, "minutes": minutes()})
    print(f"\nALL DONE in {minutes()} min; bundle at {BUNDLE}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
