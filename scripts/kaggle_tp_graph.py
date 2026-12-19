"""Kaggle GPU kernel (2x T4, internet on): a development check of tensor
parallel with CUDA graphs (docs/tp_graph.md), before the L4 session the
prediction there is for. Not a scored run: it shows whether the NCCL
all-reduces record and replay inside the graphs, whether the sharded rows
still match one GPU's, and the step-time ratio on T4s.

Clones nanoserve at SHA, syncs the pinned deps, then runs, in order and each
under its own cap:

    tests     the tensor-parallel tests on the CUDA box; if any fails the
              session stops                                   (cap 10 min)
    eager     bench.tp_check, Qwen2.5-3B fp16, batch 16, 128 tokens, 3 runs:
              one T4 against two, eager (the 12-16 check)     (cap 20 min)
    graph     the same with --graphs                          (cap 25 min)
    compiled  the same with --graphs --compile                (cap 35 min)

Every file lands in OUT, bundled into a tar.gz rewritten after each part;
each part prints its compact JSON between ===RESULT <name>=== and ===END===.
__SHA__ is replaced at push time:

    NANOSERVE_SHA=<commit> python scripts/kaggle_tp_graph.py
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
BUNDLE = "/kaggle/working/nanoserve_tp_graph_t4.tar.gz"
T0 = time.time()

TESTS = (
    ".venv/bin/python -m pytest -q -rs tests/test_tp_graph.py "
    "tests/test_tensor_parallel.py"
)
CHECK = (
    ".venv/bin/python -m bench.tp_check --model Qwen/Qwen2.5-3B-Instruct --tp 2 "
    "--batch 16 --max-tokens 128 --runs 3"
)
CHECKS = {"eager": "", "graph": " --graphs", "compiled": " --graphs --compile"}
CAPS_S = {"tests": 600, "eager": 1200, "graph": 1500, "compiled": 2100}
# unset before anything runs: the package manager's, and every switch the
# engines read, so each part runs the defaults it names
UNSET = (
    "VIRTUAL_ENV",
    "PIP_TARGET",
    "NANOSERVE_FUSED_ATTN",
    "NANOSERVE_GRAPH_PREFILL",
    "NANOSERVE_MERGE_PROJ",
    "NANOSERVE_GEMV_TABLE",
)
KEYS = (
    "rows",
    "rows_token_exact",
    "first_divergence",
    "control_mismatches",
    "speedup",
    "ranges_overlap",
    "exitcodes",
    "graph_steps",
)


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


def check(name: str) -> int:
    t = time.time()
    rc = sh(
        f"{CHECK}{CHECKS[name]} --label t4_{name}",
        CAPS_S[name],
        log=f"{OUT}/{name}.log",
    )
    d = load(f"{REPO}/results/tp_check_t4_{name}.json")
    if "missing" not in d:
        with open(f"{OUT}/tp_check_t4_{name}.json", "w") as f:
            json.dump(d, f, indent=1)
    res = {"rc": rc, "minutes": minutes(), "part_minutes": minutes(t)}
    res.update({k: d.get(k) for k in KEYS})
    for k in ("single_tok_s", "tp_tok_s"):
        v = d.get(k) or {}
        res[k] = [round(x, 1) for x in v.get("runs", [])]
    if "missing" in d:
        res["missing"] = d["error"]
    emit(name, res)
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
    t = time.time()
    log = f"{OUT}/tests.log"
    r = sh(TESTS, CAPS_S["tests"], log=log)
    try:
        lines = open(log).read().splitlines()
    except OSError:
        lines = []
    last = lines[-1] if lines else ""
    ok = r == 0 and " passed" in last and "failed" not in last and "error" not in last
    emit("tests", {"rc": r, "ok": ok, "last": last, "part_minutes": minutes(t)})
    if not ok:
        raise SystemExit("tests failed")

    # ------------------------------------------------------------ checks
    rcs = {name: check(name) for name in CHECKS}
    emit("done", {"rcs": rcs, "minutes": minutes()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
