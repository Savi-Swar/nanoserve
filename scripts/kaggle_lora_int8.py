"""Kaggle GPU kernel (T4, internet on): the int8 adapter session
docs/lora_int8_t4.md predicts (LoRA bank weights as int8 with per-rank
scales, against the served fp16 bank). Clones nanoserve at SHA, syncs the
pinned deps, then runs, in order and each under its own cap:

    tests    the LoRA tests on CUDA (the int8 kernel against its reference,
             int8 graphs against eager, study, delta kernel, bank, async
             copy); if any fails the session stops              (cap 12 min)
    graphs   bench.lora_study --graphs --int8-ab with --only
             mixed_k,hotswap_kat,idle_ks,mixed_k8,hotswap_kat8, batch 32,
             18 runs: the six conditions in rotation, each in every
             position three times, so each int8 arm runs before its fp16
             arm in 9 runs and after it in 9                    (cap 50 min)
    quality  bench.lora_study --quality: the study's 50 adapters, fp16
             against int8, teacher-forced over 256 tokens       (cap 10 min)

with both banks at the delta kernel config each tuned to in the int8 profile
(num_warps 16; the served default is 4). The
clock is not pinned (Kaggle refuses nvidia-smi -lgc); each run's clock over
its timed part is recorded. NANOSERVE_LORA_KERNEL is not set: the study sets
the kernel per condition. Every file lands in OUT, bundled into a tar.gz
rewritten after each part; each part prints a compact JSON between
===RESULT <name>=== and ===END=== (in pieces of at most 900 characters).
Score the bundle with bench/lora_int8_t4_summary.py. __SHA__ is replaced at
push time:

    NANOSERVE_SHA=<commit> python scripts/kaggle_lora_int8.py
"""

from __future__ import annotations

import json
import os
import re
import statistics
import subprocess
import sys
import tarfile
import time

SHA = os.environ.get("NANOSERVE_SHA", "__SHA__")
REPO = "/tmp/nanoserve"
OUT = "/kaggle/working/out"
BUNDLE = "/kaggle/working/nanoserve_lora_int8_t4.tar.gz"
T0 = time.time()

TESTS = (
    ".venv/bin/python -m pytest -q -rs tests/test_lora_int8.py "
    "tests/test_lora_int8_study.py tests/test_lora_int8_quality.py "
    "tests/test_lora_graphs.py tests/test_lora_study.py tests/test_lora_delta.py "
    "tests/test_lora.py tests/test_lora_async_copy.py"
)
SCORED = "mixed_k,hotswap_kat,idle_ks,mixed_k8,hotswap_kat8"
# the study (docs/lora_int8_t4.md); --out is the result file's path
GRAPHS_ARGS = (
    "--device cuda --model Qwen/Qwen2.5-1.5B-Instruct --graphs --kernel-ab "
    f"--swap-ab --fixed-ab --int8-ab --only {SCORED} --batch 32 --runs 18 "
    "--label t4_int8"
)
GRAPHS_JSON = "lora_study_t4_int8.json"
QUALITY_ARGS = "--device cuda --model Qwen/Qwen2.5-1.5B-Instruct --label t4"
QUALITY_JSON = "lora_int8_quality_t4.json"
# the delta kernel config both banks tuned to in the int8 profile
# (results/lora_int8_profile_t4/session_v2), for both banks
KERNEL_CFG = {"block_k": 256, "block_n": 256, "n_split": 0, "num_warps": 16}
CAPS_S = {"tests": 720, "graphs": 3000, "quality": 600}
UNSET = (
    "VIRTUAL_ENV",
    "PIP_TARGET",
    "NANOSERVE_LORA_KERNEL",
    "NANOSERVE_LORA_KERNEL_CFG",
    "NANOSERVE_LORA_QKV_CFG",
)
STUDY_ENV = {"NANOSERVE_LORA_KERNEL_CFG": json.dumps(KERNEL_CFG)}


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


def r1(v):
    return None if v is None else round(v, 1)


def _num(v) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return float(v)


def gpu_means(d: dict, key: str = "gpu_during") -> dict:
    """Per condition: (mean SM clock, mean power) over its timed runs, each
    the mean of that run's samples in env.row_gates[i][key] (gpu_during: the
    whole window; gpu_timed: the timed part alone). None when any of its
    runs has no sample."""
    by = {}
    for g in (d.get("env") or {}).get("row_gates") or []:
        if not isinstance(g, dict):
            continue
        gd = g.get(key) if isinstance(g.get(key), dict) else {}
        by.setdefault(g.get("cond"), []).append(
            (_num(gd.get("sm_mhz_mean")), _num(gd.get("power_w_mean")))
        )
    res = {}
    for c, xs in by.items():
        mhz = [m for m, _ in xs]
        pw = [p for _, p in xs]
        res[c] = (
            None if None in mhz else statistics.fmean(mhz),
            None if None in pw else statistics.fmean(pw),
        )
    return res


STUDY_COLS = (
    "mean,min,max,cost_pct,within_noise,graph_steps,eager_steps,alt_steps,"
    "kernel_launches,int8_launches,sm_mhz,power_w,timed_sm_mhz,timed_power_w"
)


def study_rows(d: dict) -> dict:
    """Per condition: tok/s mean, min, max, cost vs base in %, within the
    base runs' range, decode steps replayed, eager and on the all-base
    recording, delta and fused launches, and the mean SM clock and power
    over its runs' windows and over their timed parts."""
    gpu = gpu_means(d)
    timed = gpu_means(d, "gpu_timed")
    rows = {}
    for c, r in (d.get("conditions") or {}).items():
        steps = r.get("decode_steps") or {}
        mhz, pw = gpu.get(c, (None, None))
        tmhz, tpw = timed.get(c, (None, None))
        launches = r.get("delta_launches") or {}
        rows[c] = [
            r1(r.get("mean")),
            r1(r.get("min")),
            r1(r.get("max")),
            r1(100 * r["cost_vs_base"]) if "cost_vs_base" in r else None,
            r.get("within_noise"),
            steps.get("graph"),
            steps.get("eager"),
            steps.get("alt"),
            launches.get("kernel"),
            launches.get("int8"),
            r1(mhz),
            r1(pw),
            r1(tmhz),
            r1(tpw),
        ]
    return rows


def swap_host(d: dict) -> dict:
    """Per condition, means over its timed runs of the host ms spent in the
    bank's load() and apply_pending(), and loads per run."""
    by = {}
    for g in (d.get("env") or {}).get("row_gates") or []:
        h = g.get("swap_host")
        if isinstance(h, dict):
            by.setdefault(g.get("cond"), []).append(h)
    return {
        c: {
            "load_ms": round(1e3 * statistics.fmean(h["load_s"] for h in hs), 2),
            "apply_ms": round(1e3 * statistics.fmean(h["apply_s"] for h in hs), 2),
            "loads": statistics.fmean(h["loads"] for h in hs),
        }
        for c, hs in by.items()
    }


def study_cmd(args: str, name: str) -> str:
    return f".venv/bin/python -m bench.lora_study {args} --out {OUT}/{name}"


def study_part(part: str, args: str, name: str, extra: dict | None = None) -> int:
    t = time.time()
    rc = sh(study_cmd(args, name), CAPS_S[part], env=STUDY_ENV, log=f"{OUT}/{part}.log")
    d = load(f"{OUT}/{name}")
    env = d.get("env") or {}
    emit(
        part,
        {
            "rc": rc,
            "valid": d.get("valid"),
            "invalid_reason": d.get("invalid_reason"),
            "minutes": minutes(),
            "part_minutes": minutes(t),
            "env": {
                k: env.get(k)
                for k in (
                    "git",
                    "git_dirty",
                    "device",
                    "torch",
                    "graphs",
                    "graphs_captured",
                    "fused_attn",
                    "lora_kernel_cfg",
                    "slot_bytes",
                )
            },
            "tokens_stable": d.get("tokens_stable"),
            "int8_vs_fp16": {
                c: {
                    "identical": v["identical"],
                    "rows": v["rows"],
                    "first_diff_min": min(v["first_diff"]),
                }
                for c, v in (d.get("int8_vs_fp16") or {}).items()
            },
            "swaps_per_run": d.get("swaps_per_run"),
            "swap_host": swap_host(d),
            "cols": STUDY_COLS,
            "conditions": study_rows(d),
            **(extra or {}),
            **({"missing": d["error"]} if "missing" in d else {}),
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

    # ------------------------------------------------------------ the study
    rcs = {"graphs": study_part("graphs", GRAPHS_ARGS, GRAPHS_JSON)}

    # ------------------------------------------------------------ quality
    t = time.time()
    rcs["quality"] = sh(
        f".venv/bin/python -m bench.lora_study --quality {QUALITY_ARGS} "
        f"--out {OUT}/{QUALITY_JSON}",
        CAPS_S["quality"],
        log=f"{OUT}/quality.log",
    )
    q = load(f"{OUT}/{QUALITY_JSON}")
    emit(
        "quality",
        {
            "rc": rcs["quality"],
            "pooled": q.get("pooled"),
            "minutes": minutes(),
            "part_minutes": minutes(t),
            **({"missing": q["error"]} if "missing" in q else {}),
        },
    )
    emit("summary", {"sha": SHA, "rc": rcs, "minutes": minutes()})
    print(f"\nALL DONE in {minutes()} min; bundle at {BUNDLE}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
