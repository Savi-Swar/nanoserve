"""Kaggle GPU kernel (T4, internet on): the unscored profile of the Triton
int8 decode GEMV (server/kernels/int8_gemv.py, docs/int8_gemv_t4.md).
Exploration, not a scored session: its figures may inform the bands of the
scored session's prediction, and that prediction says so. The second
profile (the first stopped on my bug, docs/int8_gemv_t4.md); control's hard
cap is 0.4 GPU-hours, so the whole session stops at SESSION_S (23.5 min from
the kernel's start) and each part's cap is cut to what is left. Clones
nanoserve at SHA, syncs the pinned deps, then runs, in order:

    tests     the int8 GEMV tests (the CUDA ones run here: the kernel against
              torch's CUDA kernel on every model shape and odd shapes, a
              CUDA-graph replay, the prefill path) and the weight-quant
              tests; first, small configs only (default_cfg, at most 16
              rows); if any fails the session stops                 (cap 5 min)
    bench     bench.int8_gemv_bench: compiles every candidate config first,
              each under a 30 s compile timeout (a config that times out is
              killed, recorded and skipped; compile seconds are logged and
              the file rewritten per config), then times fp16 cuBLAS, torch's
              int8pack_mm and the kernel at each compiled config, every
              projection shape at 1, 4 and 8 rows; rewrites its file and the
              table of the best config per shape after every shape; starts no
              new shape after 7 min                                (cap 8 min)
    served    bench.weight_quant_served with that table: fp16, int8 (the
              kernel) and int8_aten (torch's kernel) on the paged_fused_graph
              engine, 2 rounds at concurrency 1 and 8, 2 x concurrency
              requests of 48 tokens per arm per round               (cap 9 min)

Every file lands in OUT, bundled into a tar.gz rewritten after each part;
each part prints a compact JSON between ===RESULT <name>=== and ===END===.
__SHA__ is replaced at push time:

    NANOSERVE_SHA=<commit> python scripts/kaggle_int8_gemv_profile.py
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
BUNDLE = "/kaggle/working/nanoserve_int8_gemv_profile.tar.gz"
T0 = time.time()

TESTS = (
    ".venv/bin/python -m pytest -q -rs tests/test_int8_gemv.py "
    "tests/test_weight_quant.py tests/test_weight_quant_served.py"
)
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
BENCH_JSON = "int8_gemv_bench_t4.json"
TABLE_JSON = "int8_gemv_table_t4.json"
BENCH_ARGS = (
    f"--model {MODEL} --rows 1 4 8 --repeats 5 --compile-timeout 30 "
    "--compile-workers 3 --deadline 420"
)
SERVED_ARGS = (
    f"--model {MODEL} --device cuda --engine paged_fused_graph "
    "--modes int8 int8_aten --concurrency 1 8 --rounds 2 --waves 2 "
    "--max-tokens 48 --max-batch 8"
)
SERVED_JSON = "int8_gemv_served_profile.json"
CAPS_S = {"tests": 300, "bench": 480, "served": 540}
SESSION_S = 1410  # 23.5 min: control's 0.4 GPU-h cap, less 30 s


def cap(name: str) -> float:
    """The part's cap, cut to what is left of SESSION_S; at least 1 s, so a
    part with nothing left stops at once with rc 124."""
    return max(1.0, min(CAPS_S[name], SESSION_S - (time.time() - T0)))


UNSET = ("VIRTUAL_ENV", "PIP_TARGET", "NANOSERVE_FUSED_ATTN", "NANOSERVE_GRAPH_PREFILL")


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
        if k.startswith(("UV_", "NANOSERVE_")) or k in UNSET:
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
        "print(torch.cuda.get_device_name(0)); "
        "print(torch.cuda.get_device_capability(0))'"
    ).splitlines()
    ver += [None] * (4 - len(ver))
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
            "capability": ver[3],
            "nproc": out("nproc"),
            "minutes": minutes(),
        },
    )
    if any(rc.values()):
        raise SystemExit(f"setup failed: {rc}")

    t = time.time()
    log = f"{OUT}/tests.log"
    r = sh(TESTS, cap("tests"), log=log)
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
            "minutes": minutes(),
            "part_minutes": minutes(t),
        },
    )
    if not ok:
        raise SystemExit("the int8 GEMV tests did not pass")

    t = time.time()
    r = sh(
        f".venv/bin/python -m bench.int8_gemv_bench {BENCH_ARGS} "
        f"--out {OUT}/{BENCH_JSON} --table {OUT}/{TABLE_JSON}",
        cap("bench"),
        log=f"{OUT}/bench.log",
    )
    b = load(f"{OUT}/{BENCH_JSON}")
    emit(
        "bench",
        {
            "rc": r,
            "complete": b.get("complete"),
            "copy_gbs": (b.get("copy_bandwidth") or {}).get("gbs", {}).get("mean"),
            "step_ms": b.get("step_ms"),
            "rows": [
                {
                    k: row.get(k)
                    for k in (
                        "shape",
                        "M",
                        "best_cfg",
                        "kernel_over_fp16_time",
                        "kernel_over_aten_time",
                        "n_failed",
                    )
                }
                | {"ok": (row.get("numerics") or {}).get("ok")}
                for row in b.get("rows") or []
            ],
            "minutes": minutes(),
            "part_minutes": minutes(t),
            **({"missing": b["error"]} if "missing" in b else {}),
        },
    )
    if not os.path.exists(f"{OUT}/{TABLE_JSON}"):
        raise SystemExit("the bench wrote no table")

    t = time.time()
    r = sh(
        f".venv/bin/python -m bench.weight_quant_served {SERVED_ARGS} "
        f"--out {OUT}/{SERVED_JSON}",
        cap("served"),
        env={"NANOSERVE_INT8_GEMV_TABLE": f"{OUT}/{TABLE_JSON}"},
        log=f"{OUT}/served.log",
    )
    d = load(f"{OUT}/{SERVED_JSON}")
    emit(
        "served",
        {
            "rc": r,
            "arms": d.get("arms"),
            "errors": d.get("errors"),
            "complete": d.get("complete"),
            "rounds_written": {
                c: len(cell.get("rounds") or [])
                for c, cell in (d.get("cells") or {}).items()
            },
            "tok_s": {
                c: {
                    arm: round(sum(v) / len(v), 2) if v else None
                    for arm, v in (cell.get("tok_s") or {}).items()
                }
                for c, cell in (d.get("cells") or {}).items()
            },
            "ratio": {
                c: {
                    m: {
                        k: v.get(k)
                        for k in ("mean", "min", "max", "mode_first", "mode_second")
                    }
                    for m, v in (cell.get("ratio") or {}).items()
                }
                for c, cell in (d.get("cells") or {}).items()
            },
            "minutes": minutes(),
            "part_minutes": minutes(t),
            **({"missing": d["error"]} if "missing" in d else {}),
        },
    )
    print(f"\nALL DONE in {minutes()} min; bundle at {BUNDLE}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
