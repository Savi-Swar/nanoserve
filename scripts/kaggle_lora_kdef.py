"""Kaggle GPU kernel (T4, internet on): the delta kernel as the graphed LoRA
default, the session docs/lora_kdef_t4.md predicts.

Clones nanoserve at SHA, syncs the pinned deps, then runs, in order and each
under its own cap:

    tests   the LoRA tests on CUDA (graphs, study, delta kernel, bank);
            if any fails the session stops                       (cap 10 min)
    graphs  bench.lora_study --graphs --kernel-ab, batch 32, 5 runs: the
            seven conditions, idle_k included                    (cap 30 min)

with the delta kernel config of the earlier T4 sessions. NANOSERVE_LORA_KERNEL
is not set: the study sets the kernel per condition (and a stray value is
unset, since the CUDA tests check the graphed default without it). Every file
lands in OUT, and OUT is bundled into a tar.gz rewritten after each part. Each
part prints a compact JSON between ===RESULT <name>=== and ===END=== (in
pieces of at most 900 characters when longer). Score the bundle with
bench/lora_kdef_t4_summary.py. __SHA__ is replaced at push time:

    NANOSERVE_SHA=<commit> python scripts/kaggle_lora_kdef.py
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
BUNDLE = "/kaggle/working/nanoserve_lora_kdef_t4.tar.gz"
T0 = time.time()

TESTS = (
    ".venv/bin/python -m pytest -q -rs tests/test_lora_graphs.py "
    "tests/test_lora_study.py tests/test_lora_delta.py tests/test_lora.py"
)
# the study (docs/lora_kdef_t4.md, step 3); --out is the result file's full
# path (bench/lora_study.py writes exactly there)
GRAPHS_ARGS = (
    "--device cuda --model Qwen/Qwen2.5-1.5B-Instruct --graphs --kernel-ab "
    "--batch 32 --runs 5 --label t4_kdef"
)
GRAPHS_JSON = "lora_study_t4_kdef.json"
# the delta kernel config of the earlier T4 sessions
KERNEL_CFG = {"block_k": 256, "block_n": 256, "n_split": 0, "num_warps": 4}
CAPS_S = {"tests": 600, "graphs": 1800}
# unset before anything runs: the package manager's and the kernel switch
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


def r1(v):
    return None if v is None else round(v, 1)


def _num(v) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return float(v)


def gpu_means(d: dict) -> dict:
    """Per condition: (mean SM clock, mean power) over its timed runs, each
    the mean of that run's samples (env.row_gates[i].gpu_during). None when
    any of its runs has no sample."""
    by = {}
    for g in (d.get("env") or {}).get("row_gates") or []:
        if not isinstance(g, dict):
            continue
        gd = g.get("gpu_during") if isinstance(g.get("gpu_during"), dict) else {}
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
    "mean,min,max,cost_pct,within_noise,graph_steps,eager_steps,kernel_launches,"
    "sm_mhz,power_w"
)


def study_rows(d: dict) -> dict:
    """Per condition: tok/s mean, min, max, cost vs base in %, within the
    base runs' range, decode steps replayed and eager, kernel launches, and
    the mean SM clock and power over its runs."""
    gpu = gpu_means(d)
    rows = {}
    for c, r in (d.get("conditions") or {}).items():
        steps = r.get("decode_steps") or {}
        mhz, pw = gpu.get(c, (None, None))
        rows[c] = [
            r1(r.get("mean")),
            r1(r.get("min")),
            r1(r.get("max")),
            r1(100 * r["cost_vs_base"]) if "cost_vs_base" in r else None,
            r.get("within_noise"),
            steps.get("graph"),
            steps.get("eager"),
            (r.get("delta_launches") or {}).get("kernel"),
            r1(mhz),
            r1(pw),
        ]
    return rows


def study_cmd() -> str:
    return (
        f".venv/bin/python -m bench.lora_study {GRAPHS_ARGS} --out {OUT}/{GRAPHS_JSON}"
    )


def graphs() -> int:
    t = time.time()
    rc = sh(
        study_cmd(),
        CAPS_S["graphs"],
        env={"NANOSERVE_LORA_KERNEL_CFG": json.dumps(KERNEL_CFG)},
        log=f"{OUT}/graphs.log",
    )
    d = load(f"{OUT}/{GRAPHS_JSON}")
    env = d.get("env") or {}
    emit(
        "graphs",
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
                )
            },
            "swaps_per_run": d.get("swaps_per_run"),
            "cols": STUDY_COLS,
            "conditions": study_rows(d),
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
    rcs = {"graphs": graphs()}
    emit("summary", {"sha": SHA, "rc": rcs, "minutes": minutes()})
    print(f"\nALL DONE in {minutes()} min; bundle at {BUNDLE}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
