"""Kaggle GPU kernel (T4, internet on): the session docs/weight_quant_t4.md
predicts. Clones nanoserve at SHA, syncs the pinned deps, then runs, in
order and each under its own cap:

    tests     the weight-quant tests, the served A/B harness's tests and the
              tiny-engine tests; if any fails the session stops  (cap 12 min)
    quality8  bench.weight_quant_study --modes none int8: perplexity and
              top-1 agreement of int8 against fp16 on CUDA       (cap 10 min)
    quality4  the same for int4, each mode in its own process; torch's
              CUDA int4 kernels are built for sm80 and later and take bf16
              input, so on a T4 it is expected to fail, which is recorded,
              not a stop                                         (cap 10 min)
    served    bench.weight_quant_served: fp16 and int8 services on the
              paged_fused_graph engine, 6 rounds at concurrency 1 and 8, the
              two orders alternating; int4 stays out of this process, so a
              failed int4 kernel cannot touch the fp16 or int8 arm (cap 30 min)

Every file lands in OUT, bundled into a tar.gz rewritten after each part;
each part prints a compact JSON between ===RESULT <name>=== and ===END===.
Score the bundle with bench/weight_quant_t4_summary.py. __SHA__ is replaced
at push time:

    NANOSERVE_SHA=<commit> python scripts/kaggle_weight_quant_t4.py
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time

SHA = os.environ.get("NANOSERVE_SHA", "__SHA__")
REPO = "/tmp/nanoserve"
OUT = "/kaggle/working/out"
BUNDLE = "/kaggle/working/nanoserve_weight_quant_t4.tar.gz"
T0 = time.time()

TESTS = (
    ".venv/bin/python -m pytest -q -rs tests/test_weight_quant.py "
    "tests/test_weight_quant_served.py tests/test_engines_tiny.py"
)
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
QUALITY_ARGS = f"--model {MODEL} --device cuda --batches 1 --steps 5 --reps 1 --gen 64"
SERVED_ARGS = (
    f"--model {MODEL} --device cuda --engine paged_fused_graph --modes int8 "
    "--concurrency 1 8 --rounds 6 --waves 8 --max-tokens 128 --max-batch 8"
)
QUALITY8_JSON = "weight_quant_t4_int8.json"
QUALITY4_JSON = "weight_quant_t4_int4.json"
SERVED_JSON = "weight_quant_served_t4.json"
CAPS_S = {"tests": 720, "quality8": 600, "quality4": 600, "served": 1800}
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


def quality_part(name: str, mode: str, out_json: str) -> None:
    t = time.time()
    label = out_json.removeprefix("weight_quant_").removesuffix(".json")
    r = sh(
        f".venv/bin/python -m bench.weight_quant_study {QUALITY_ARGS} "
        f"--modes none {mode} --label {label}",
        CAPS_S[name],
        log=f"{OUT}/{name}.log",
    )
    src = f"{REPO}/results/{out_json}"
    if os.path.exists(src):
        shutil.copy(src, f"{OUT}/{out_json}")
    q = load(f"{OUT}/{out_json}").get("results") or {}
    try:
        tail = open(f"{OUT}/{name}.log").read().splitlines()[-4:]
    except OSError:
        tail = []
    emit(
        name,
        {
            "rc": r,
            "tail": [x[:300] for x in tail] if r else [],
            **{
                m: {
                    k: q.get(m, {}).get(k)
                    for k in ("perplexity", "top1_agreement", "bytes")
                }
                for m in ("none", mode)
            },
            "minutes": minutes(),
            "part_minutes": minutes(t),
        },
    )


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
            "minutes": minutes(),
            "part_minutes": minutes(t),
        },
    )
    if not ok:
        raise SystemExit("the weight-quant tests did not pass")

    quality_part("quality8", "int8", QUALITY8_JSON)
    quality_part("quality4", "int4", QUALITY4_JSON)

    t = time.time()
    r = sh(
        f".venv/bin/python -m bench.weight_quant_served {SERVED_ARGS} "
        f"--out {OUT}/{SERVED_JSON}",
        CAPS_S["served"],
        log=f"{OUT}/served.log",
    )
    d = load(f"{OUT}/{SERVED_JSON}")
    emit(
        "served",
        {
            "rc": r,
            "arms": d.get("arms"),
            "errors": d.get("errors"),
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
