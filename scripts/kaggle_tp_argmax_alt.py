"""Kaggle GPU kernel (two T4s, internet on): the local argmax's per-step
saving with both arms in one process (docs/tp_argmax_alt_t4.md, "The
prediction"; scored by bench/tp_argmax_alt_summary.py). Arm A is the
engine's full-logits gather, arm B the local argmax (each rank's (value,
index) pair gathered); bench.tp_argmax_alt picks the arm for every decode
step of a pass in one two-rank process, so no model reload or host change
falls between the arms. vLLM is not installed.

Clones nanoserve at SHA and syncs its pinned deps, downloads the model at the
pinned revision, runs the tests, starts an nvidia-smi sampler on both GPUs
(gpu.csv, one row per GPU per second), then runs, each under its own cap
(the session stops at SESSION_S):

    tests   the tensor-parallel tests, the local argmax's, the step
            profiler's and this session's (module and scorer)   (cap 8 min)
    alt     bench.tp_argmax_alt with NANOSERVE_TP_LOCAL_ARGMAX=1: warm-up
            passes alternating A and B until the GPUs' temperatures are
            steady (at least 240 s; every GPU within a 4 C range and at a
            mean power of at least 40 W over the last 60 s of gpu.csv; at
            most 900 s), then 25 measured passes, A B A B ... A; each rank
            appends every finished pass to OUT/alt.rank<r>.partial.jsonl
                                                  (cap 35 min)

The part records its first and last sampler stamps. Every file lands in OUT,
bundled into a tar.gz rewritten after each part; each part prints a compact
JSON between ===RESULT <name>=== and ===END===. __SHA__ is replaced at push
time:

    NANOSERVE_SHA=<commit> python scripts/kaggle_tp_argmax_alt.py
"""

from __future__ import annotations

import datetime
import json
import os
import re
import subprocess
import sys
import tarfile
import threading
import time

SHA = os.environ.get("NANOSERVE_SHA", "__SHA__")
REPO = "/tmp/nanoserve"
OUT = "/kaggle/working/out"
BUNDLE = "/kaggle/working/nanoserve_tp_argmax_alt.tar.gz"
T0 = time.time()

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
HF_CACHE = "/tmp/hf"
TESTS = (
    ".venv/bin/python -m pytest -q -rfEs tests/test_tensor_parallel.py "
    "tests/test_tp_graph.py tests/test_tp_argmax.py tests/test_tp_stepprof.py "
    "tests/test_tp_argmax_alt_t4.py"
)
# the engine's defaults on a T4 for the compiled engine: the captured prefill
# and the tensor-core attention kernel (docs/tp_graph.md); the local argmax
# off in this process (its default), on for the alt part, which needs both
# recordings and picks the arm per step
ENV = {
    "NANOSERVE_GRAPH_PREFILL": "1",
    "NANOSERVE_FUSED_ATTN": "3",
    "NANOSERVE_TP_LOCAL_ARGMAX": "0",
}
ALT_ENV = {"NANOSERVE_TP_LOCAL_ARGMAX": "1"}
CAPS_S = {"tests": 480, "alt": 2100}
# 0.75 session hours (2xT4): the approved 0.8 less the backstop's minute and
# Kaggle's own start and stop (docs/tp_argmax_alt_t4.md, "Budget")
SESSION_S = 2700
# setup's steps each get at most what is left of SETUP_S (0.25 h); past it a
# step times out and setup fails, so the session stops without parts
SETUP_S = 900
# the backstop: at HARD_S the session bundles what it has and exits, so no
# step past the caps (a hung command, a slow clean-up) can run on
HARD_S = SESSION_S + 60
# both GPUs, once a second, for the whole session after setup
SMI = (
    "nvidia-smi --query-gpu=timestamp,index,clocks.sm,clocks.mem,power.draw,"
    "temperature.gpu,clocks_throttle_reasons.active,pstate "
    "--format=csv,noheader,nounits -lms 1000"
)
# nvidia-smi's stdout to a file is block-buffered; line-buffer it so the
# rows up to each round's end are on disk when the sampler is stopped
SMI_CMD = ["stdbuf", "-oL", *SMI.split()]
UNSET = ("VIRTUAL_ENV", "PIP_TARGET", "NANOSERVE_FUSED_ATTN", "NANOSERVE_GRAPH_PREFILL")
# ===RESULT setup=== reports the head setting both arms run with, and the
# switch's default (off) in this process
HEAD_CHECK = (
    ".venv/bin/python -c 'from server.tensor_parallel import vocab_head_on; "
    "print(vocab_head_on())'"
)
LA_CHECK = (
    ".venv/bin/python -c 'from server.tp_argmax import local_argmax_on; "
    "print(local_argmax_on())'"
)


def cap(name: str) -> float:
    """The part's cap, cut to what is left of SESSION_S; at least 1 s, so a
    part with nothing left stops at once with rc 124."""
    return max(1.0, min(CAPS_S[name], SESSION_S - (time.time() - T0)))


def left(t: float, budget: float = SETUP_S) -> float:
    """t, cut to what is left of budget seconds since T0; at least 1 s."""
    return max(1.0, min(t, budget - (time.time() - T0)))


def hard_stop() -> None:
    print(f"\nHARD STOP at {minutes()} min (HARD_S {HARD_S} s)", flush=True)
    try:
        bundle(".hard")
    finally:
        os._exit(3)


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


def out(cmd: str, cwd: str = REPO, timeout: float = 120) -> str:
    try:
        r = subprocess.run(
            cmd, shell=True, cwd=cwd, capture_output=True, text=True, timeout=timeout
        )
    except subprocess.TimeoutExpired:
        return ""
    return r.stdout.strip()


def load(path: str) -> dict:
    try:
        with open(path) as f:
            return json.load(f)
    except Exception as ex:  # noqa: BLE001
        return {"missing": path, "error": repr(ex)}


def bundle(tmp: str = ".tmp"):
    with tarfile.open(BUNDLE + tmp, "w:gz") as t:
        t.add(OUT, arcname="out")
    os.replace(BUNDLE + tmp, BUNDLE)
    print(f"bundle {BUNDLE}: {os.path.getsize(BUNDLE) / 1024:.0f} KB", flush=True)


def emit(name: str, obj: dict):
    """Writes OUT/<name>.result.json and prints it between markers, in
    pieces of at most 900 characters: ===RESULT name 1/2=== ... ===END===."""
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


def lines(path: str) -> int:
    try:
        with open(path) as f:
            return sum(1 for _ in f)
    except OSError:
        return 0


def gpu_free() -> str:
    """The compute processes still on the GPUs (empty when both are free)."""
    return out(
        "nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader",
        cwd="/",
    )


def clear_gpus() -> str:
    """After a capped or failed part a server or profiler may hold a GPU;
    this is a throwaway Kaggle host, so kill what the parts start by
    pattern."""
    left = gpu_free()
    if left:
        subprocess.run(["pkill", "-9", "-f", "bench.tp_argmax_alt"])
        time.sleep(5)
    return left


def smi_now() -> str:
    """Now, in nvidia-smi's timestamp format (local time, as it stamps)."""
    return datetime.datetime.now().strftime("%Y/%m/%d %H:%M:%S.%f")[:-3]


def alt_part(model_path: str) -> None:
    t = time.time()
    smi_start = smi_now()
    path = f"{OUT}/alt.json"
    r = sh(
        f".venv/bin/python -m bench.tp_argmax_alt --model {model_path} "
        f"--smi-csv {OUT}/gpu.csv --partial-dir {OUT} --out {path}",
        cap("alt"),
        env={**ENV, **ALT_ENV},
        log=f"{OUT}/alt.log",
    )
    smi_end = smi_now()
    left = clear_gpus()
    d = load(path)
    ranks = d.get("ranks") or {}
    r0 = ranks.get("0") or {}
    plan = r0.get("plan") or []
    emit(
        "alt",
        {
            "rc": r,
            "gpu_left_after": left,
            "env": ALT_ENV,
            "lm_head": [(ranks.get(k) or {}).get("lm_head") for k in ("0", "1")],
            "mismatches": (ranks.get("1") or {}).get("mismatches"),
            "warm": {k: v for k, v in (r0.get("warm") or {}).items() if k != "checks"},
            "measured_arms": "".join(p["arm"] for p in plan if p["phase"] == "measure"),
            "tokens_equal": bool(plan) and all(p["tokens_equal_first"] for p in plan),
            # what each rank wrote between passes (alt.rank<r>.partial.jsonl)
            "partial_lines": [
                lines(f"{OUT}/alt.rank{k}.partial.jsonl") for k in (0, 1)
            ],
            "smi_start": smi_start,
            "smi_end": smi_end,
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
    os.environ["HF_HUB_CACHE"] = HF_CACHE
    # a daemon, so a normal exit (or setup's SystemExit) does not wait for it
    stop = threading.Timer(HARD_S - (time.time() - T0), hard_stop)
    stop.daemon = True
    stop.start()

    sh("nvidia-smi; nvidia-smi topo -m", left(60), cwd="/", log=f"{OUT}/nvidia-smi.log")
    sh(
        "nproc; free -g; df -h / /tmp /kaggle/working",
        left(60),
        cwd="/",
        log=f"{OUT}/host.log",
    )
    rc = {
        "rc_uv": sh(f"{sys.executable} -m pip install -q uv", left(300), cwd="/"),
        "rc_clone": sh(
            f"rm -rf {REPO} && git clone -q "
            f"https://github.com/Savi-Swar/nanoserve.git {REPO}",
            left(300),
            cwd="/",
        ),
    }
    rc["rc_checkout"] = sh(f"git checkout -q {SHA} && git log --oneline -1", left(60))
    rc["rc_sync"] = sh("uv sync -q --python 3.12", left(900))
    t_dl = time.time()
    dl = subprocess.Popen(
        [
            ".venv/bin/python",
            "-c",
            "import sys; from huggingface_hub import snapshot_download as s; "
            f"print(s({MODEL_ID!r}, revision={REVISION!r}, cache_dir={HF_CACHE!r}, "
            "allow_patterns=['*.json', '*.safetensors', '*.txt']))",
        ],
        cwd=REPO,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        dl_out, _ = dl.communicate(timeout=left(1200))
        rc["rc_model"] = dl.returncode
    except subprocess.TimeoutExpired:
        dl.kill()
        dl_out, rc["rc_model"] = "", 124
    model_path = (dl_out or "").strip().splitlines()[-1] if dl_out else ""
    ver = out(
        ".venv/bin/python -c 'import torch, triton; "
        "print(torch.__version__); print(triton.__version__); "
        "print(torch.cuda.get_device_name(0)); print(torch.cuda.device_count())'"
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
            "gpus": ver[3],
            "model_path": model_path,
            "revision_in_path": REVISION in model_path,
            "model_dl_s": round(time.time() - t_dl),
            "vocab_head_on": out(HEAD_CHECK),
            "local_argmax_on": out(LA_CHECK),
            "minutes": minutes(),
        },
    )
    if any(rc.values()) or REVISION not in model_path:
        raise SystemExit(f"setup failed: {rc} model {model_path!r}")

    t = time.time()
    log = f"{OUT}/tests.log"
    r = sh(TESTS, cap("tests"), log=log)
    try:
        lines = open(log).read().splitlines()
    except OSError:
        lines = []
    last = lines[-1] if lines else ""
    emit(
        "tests",
        {
            "rc": r,
            "ok": r == 0 and " passed" in last and "failed" not in last,
            "last": last[:200],
            "failed": [x[:200] for x in lines if x.startswith(("FAILED", "ERROR"))][:8],
            "minutes": minutes(),
            "part_minutes": minutes(t),
        },
    )
    # the part runs past a failing test; the scorer reads tests.ok

    smi = subprocess.Popen(
        SMI_CMD, stdout=open(f"{OUT}/gpu.csv", "w"), stderr=subprocess.DEVNULL
    )
    try:
        alt_part(model_path)
    finally:
        smi.terminate()
        try:
            smi.wait(timeout=10)
        except subprocess.TimeoutExpired:
            smi.kill()
        bundle()
    print(f"\nALL DONE in {minutes()} min; bundle at {BUNDLE}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
