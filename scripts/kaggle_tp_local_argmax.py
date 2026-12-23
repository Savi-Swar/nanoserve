"""Kaggle GPU kernel (two T4s, internet on): the local argmax measured,
nanoserve against nanoserve on one host (docs/tp_local_argmax_t4.md, "The
prediction"; scored by bench/tp_local_argmax_summary.py). Arm A is the
engine's defaults on two GPUs (the LM head split by vocabulary, the full
logits all-gathered); arm B is the same with NANOSERVE_TP_LOCAL_ARGMAX=1,
where greedy steps gather each rank's (value, index) pair instead. vLLM is
not installed.

Clones nanoserve at SHA and syncs its pinned deps, downloads the model at the
pinned revision, runs the tests, starts an nvidia-smi sampler on both GPUs
(gpu.csv, one row per GPU per second), then runs, in order and each under its
own cap (the session stops at SESSION_S):

    tests       the tensor-parallel tests, the local argmax's, the step
                profiler's and this session's scorer's        (cap 8 min)
    step_off_1  bench.tp_stepprof, arm A                       (cap 10 min)
    step_on_1   bench.tp_stepprof, arm B                       (cap 10 min)
    step_on_2   as step_on_1                                   (cap 10 min)
    step_off_2  as step_off_1, so the step runs go A B B A     (cap 10 min)
    round_1     bench.compare: nanoserve_default_tp (A), then
                nanoserve_default_tp_la (B), short prompts at concurrency
                32, 64 warm-up requests sent at concurrency 32, 3 timed runs
                of 64 requests of 128 tokens, every text kept  (cap 18 min)
    round_2     the same with B first                          (cap 18 min)

Each part records its first and last sampler stamps. Every file lands in
OUT, bundled into a tar.gz rewritten after each part; each part prints a
compact JSON between ===RESULT <name>=== and ===END===. __SHA__ is replaced
at push time:

    NANOSERVE_SHA=<commit> python scripts/kaggle_tp_local_argmax.py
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
BUNDLE = "/kaggle/working/nanoserve_tp_local_argmax.tar.gz"
T0 = time.time()

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
HF_CACHE = "/tmp/hf"
TESTS = (
    ".venv/bin/python -m pytest -q -rfEs tests/test_tensor_parallel.py "
    "tests/test_tp_graph.py tests/test_tp_argmax.py tests/test_tp_stepprof.py "
    "tests/test_tp_local_argmax_t4.py"
)
ENGINE = "paged_fused_graph_compiled"
# the engine's defaults on a T4 for the compiled engine: the captured prefill
# and the tensor-core attention kernel (docs/tp_graph.md); the local argmax
# off in this process, so arm A runs without it and arm B's server sets it
ENV = {
    "NANOSERVE_GRAPH_PREFILL": "1",
    "NANOSERVE_FUSED_ATTN": "3",
    "NANOSERVE_TP_LOCAL_ARGMAX": "0",
}
AB_ARGS = (
    "--workload short --concurrency 32 --runs 3 --warmup 64 --warmup-at-concurrency "
    "--max-tokens 128 --tp 2 --save-texts --wait-quiet 0 --max-swap-gb 0"
)
A, B = "nanoserve_default_tp", "nanoserve_default_tp_la"
ON_ENV = {"NANOSERVE_TP_LOCAL_ARGMAX": "1"}
OFF_ENV = {"NANOSERVE_TP_LOCAL_ARGMAX": "0"}
# the step runs first, A B B A, so the per-step result is in before the
# served rounds; then the rounds, A first and B first
STEPS = {
    "step_off_1": OFF_ENV,
    "step_on_1": ON_ENV,
    "step_on_2": ON_ENV,
    "step_off_2": OFF_ENV,
}
ROUNDS = {
    "round_1": f"{A} {B}",
    "round_2": f"{B} {A}",
}
CAPS_S = {"tests": 480, **{k: 600 for k in STEPS}, **{k: 1080 for k in ROUNDS}}
# 0.95 session hours (2xT4): the approved 1.0 less the backstop's minute and
# Kaggle's own start and stop (docs/tp_local_argmax_t4.md, "Budget")
SESSION_S = 3420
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
        subprocess.run(
            ["pkill", "-9", "-f", "serve.py --engine|bench.compare|bench.tp_stepprof"]
        )
        time.sleep(5)
    return left


def texts(d: dict) -> dict:
    """server -> {prompt id: the first timed run's text for it}."""
    res = {}
    for c in d.get("cells") or []:
        runs = c.get("runs") or []
        got = {}
        for s in (runs[0].get("samples") if runs else None) or []:
            if s.get("text") is not None and s["prompt_id"] not in got:
                got[s["prompt_id"]] = s["text"]
        res[c["server"]] = got
    return res


def agree(a: dict, b: dict) -> dict:
    """Where two servers' texts part, per prompt: the common prefix in
    characters, and how many prompts are equal throughout."""
    common = sorted(set(a) & set(b))
    pre = [len(os.path.commonprefix([a[k], b[k]])) for k in common]
    return {
        "prompts": len(common),
        "identical": sum(a[k] == b[k] for k in common),
        "prefix_chars": pre,
        "first_64_equal": sum(p >= 64 for p in pre),
    }


def smi_now() -> str:
    """Now, in nvidia-smi's timestamp format (local time, as it stamps)."""
    return datetime.datetime.now().strftime("%Y/%m/%d %H:%M:%S.%f")[:-3]


def round_part(name: str, servers: str, model_path: str) -> None:
    t = time.time()
    smi_start = smi_now()
    path = f"{OUT}/{name}.json"
    r = sh(
        f".venv/bin/python -m bench.compare --servers {servers} "
        f"--engine {ENGINE} --device cuda "
        f"--model {model_path} {AB_ARGS} --out {path} --md {path[:-5]}.md",
        cap(name),
        env={**ENV, "NANOSERVE_READY_TIMEOUT": "900"},
        log=f"{OUT}/{name}.log",
    )
    smi_end = smi_now()
    left = clear_gpus()
    sh(f"mkdir -p {OUT}/logs/{name} && cp -r results/compare_logs/. {OUT}/logs/{name}/")
    sh("rm -rf results/compare_logs")
    d = load(path)
    cells = d.get("cells") or []
    tx = texts(d)
    names = list(tx)
    emit(
        name,
        {
            "rc": r,
            "complete": d.get("complete"),
            "gpu_left_after": left,
            "cells": {
                c["server"]: {
                    "ready_s": c.get("ready_s"),
                    "tok_s": [round(x["tokens_per_s"], 1) for x in c.get("runs") or []],
                    "errors": [x["errors"] for x in c.get("runs") or []],
                    "tokens": [x["completion_tokens"] for x in c.get("runs") or []],
                    "ttft_p50_ms": [
                        round(x["ttft_p50_ms"]) for x in c.get("runs") or []
                    ],
                }
                for c in cells
            },
            "agreement": agree(tx[names[0]], tx[names[1]]) if len(names) == 2 else None,
            "smi_start": smi_start,
            "smi_end": smi_end,
            "minutes": minutes(),
            "part_minutes": minutes(t),
        },
    )


def step_part(name: str, env: dict, model_path: str) -> None:
    t = time.time()
    smi_start = smi_now()
    path = f"{OUT}/{name}.json"
    r = sh(
        f".venv/bin/python -m bench.tp_stepprof --model {model_path} --out {path}",
        cap(name),
        env={**ENV, **env},
        log=f"{OUT}/{name}.log",
    )
    smi_end = smi_now()
    left = clear_gpus()
    d = load(path)
    ranks = d.get("ranks") or {}
    r0 = ranks.get("0") or {}
    emit(
        name,
        {
            "rc": r,
            "gpu_left_after": left,
            "env": env,
            "lm_head": [(ranks.get(k) or {}).get("lm_head") for k in ("0", "1")],
            "lm_head_after": [
                (ranks.get(k) or {}).get("lm_head_after") for k in ("0", "1")
            ],
            "mismatches": (ranks.get("1") or {}).get("mismatches"),
            "local_argmax": r0.get("local_argmax"),
            "ids_steps": r0.get("ids_steps"),
            "alt_steps": r0.get("alt_steps"),
            "graph_steps": r0.get("graph_steps"),
            "summary": d.get("summary"),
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
    # the parts run past a failing test; the scorer reads tests.ok

    smi = subprocess.Popen(
        SMI_CMD, stdout=open(f"{OUT}/gpu.csv", "w"), stderr=subprocess.DEVNULL
    )
    try:
        for name, env in STEPS.items():
            step_part(name, env, model_path)
        for name, servers in ROUNDS.items():
            round_part(name, servers, model_path)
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
