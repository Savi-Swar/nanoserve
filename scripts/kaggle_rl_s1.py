"""Kaggle GPU kernel (two T4s, internet on): RL session 1, the rollout
engine inside the GRPO loop (docs/rl_s1_t4.md, "The prediction"; scored by
bench/rl_s1_summary.py). Trainer on GPU 0, engines on GPU 1. vLLM is not
installed.

Clones nanoserve at SHA and syncs its pinned deps, downloads
Qwen2.5-0.5B (base) at the pinned revision, fetches GSM8K and MATH-500
(their sha256s pinned in rl/data.py), runs the tests, starts an nvidia-smi
sampler on both GPUs (gpu.csv, one row per GPU per second), then runs, each
under its own cap (the session stops at SESSION_S):

    tests     the RL tests and the batch sampler's                 (cap 8 min)
    base      greedy held-out evaluation of the base model: GSM8K test
              (1,319) and MATH-500, nanoserve on GPU 1             (cap 25 min)
    bench     rollouts alone, nanoserve against HF generate on their own
              copies of the weights: warm-up batches alternating the arms
              for WARM_S, then ROUNDS rounds of 64 prompts x 8 at
              temperature 1, max 512 tokens, arms in A B B A order inside
              each round (HF: one generate call for all 512 rows)  (cap 60 min)
    inloop    GRPO steps with the backend alternating in A B B A blocks of
              BLOCK steps (nanoserve, HF, HF, nanoserve, ...) for
              INLOOP_STEPS steps; both engines synced after every update
                                                                   (cap 80 min)
    calib     three exploratory GRPO runs of CALIB_STEPS steps on
              nanoserve, one per learning rate in CALIB_LRS, training
              reward only (no held-out evaluation)            (cap 190 min)

Every part writes its records to OUT as each step or round finishes
(steps.jsonl, bench.jsonl, evals.jsonl), bundled into a tar.gz rewritten
after each part; each part prints a compact JSON between ===RESULT <name>===
and ===END===. __SHA__ is replaced at push time:

    NANOSERVE_SHA=<commit> python scripts/kaggle_rl_s1.py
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
BUNDLE = "/kaggle/working/nanoserve_rl_s1.tar.gz"
T0 = time.time()

MODEL_ID = "Qwen/Qwen2.5-0.5B"
REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"
HF_CACHE = "/tmp/hf"
TESTS = (
    ".venv/bin/python -m pytest -q -rfEs tests/test_rl_tasks_grpo.py "
    "tests/test_rl_rollout_sync.py tests/test_rl_train.py tests/test_rl_evaluate.py "
    "tests/test_rl_data.py tests/test_batched_sampling.py tests/test_rl_s1_t4.py"
)
# the shared settings of every GPU part: GSM8K prompts, 64 x 8 rollouts at
# temperature 1, at most 512 new tokens; the engines on GPU 1
COMMON = (
    "--model {model} --roll-device cuda:1 --prompts 64 --group 8 "
    "--max-tokens 512 --temperature 1.0 --num-blocks 24000 --hf-batch 512"
)
WARM_S = 300
ROUNDS = 6
INLOOP_STEPS = 24
BLOCK = 3
CALIB_STEPS = 30
CALIB_LRS = ("1e-6", "3e-6", "1e-5")
CAPS_S = {"tests": 480, "base": 1500, "bench": 3600, "inloop": 4800, "calib": 11400}
# 5.6 session hours (2xT4) at most, inside nanoserve's weekly share
# (docs/rl_s1_t4.md, "Budget")
SESSION_S = 20160
SETUP_S = 1200
HARD_S = SESSION_S + 60
SMI = (
    "nvidia-smi --query-gpu=timestamp,index,clocks.sm,clocks.mem,power.draw,"
    "temperature.gpu,clocks_throttle_reasons.active,pstate,memory.used "
    "--format=csv,noheader,nounits -lms 1000"
)
SMI_CMD = ["stdbuf", "-oL", *SMI.split()]
UNSET = ("VIRTUAL_ENV", "PIP_TARGET")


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
        subprocess.run(["pkill", "-9", "-f", "rl.run"])
        time.sleep(5)
    return left


def smi_now() -> str:
    """Now, in nvidia-smi's timestamp format (local time, as it stamps)."""
    return datetime.datetime.now().strftime("%Y/%m/%d %H:%M:%S.%f")[:-3]


def jsonl(path: str) -> list[dict]:
    try:
        with open(path) as f:
            return [json.loads(x) for x in f if x.strip()]
    except OSError:
        return []


def run_part(name: str, args: str, model_path: str, extra: dict | None = None) -> dict:
    t = time.time()
    smi_start = smi_now()
    r = sh(
        f".venv/bin/python -m rl.run {args}",
        cap(name),
        log=f"{OUT}/{name}.log",
    )
    smi_end = smi_now()
    left_ = clear_gpus()
    res = {
        "rc": r,
        "gpu_left_after": left_,
        "smi_start": smi_start,
        "smi_end": smi_end,
        "minutes": minutes(),
        "part_minutes": minutes(t),
        **(extra or {}),
    }
    return res


def main() -> int:
    if not re.fullmatch(r"[0-9a-f]{40}", SHA):
        raise SystemExit(f"SHA must be a full 40-hex commit, got {SHA!r}")
    os.makedirs(OUT, exist_ok=True)
    for k in sorted(os.environ):
        if k.startswith(("UV_", "NANOSERVE_")) or k in UNSET:
            print(f"unset {k}={os.environ.pop(k)}", flush=True)
    os.environ["HF_HUB_CACHE"] = HF_CACHE
    os.environ["NANOSERVE_RL_DATA"] = "/tmp/rl-data"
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
            f"rm -rf {REPO} && git clone -q https://github.com/Savi-Swar/nanoserve.git {REPO}",
            left(300),
            cwd="/",
        ),
    }
    rc["rc_checkout"] = sh(f"git checkout -q {SHA} && git log --oneline -1", left(60))
    rc["rc_sync"] = sh("uv sync -q --frozen --python 3.12", left(900))
    t_dl = time.time()
    dl = subprocess.Popen(
        [
            ".venv/bin/python",
            "-c",
            "from huggingface_hub import snapshot_download as s; "
            f"print(s({MODEL_ID!r}, revision={REVISION!r}, cache_dir={HF_CACHE!r}, "
            "allow_patterns=['*.json', '*.safetensors', '*.txt']))",
        ],
        cwd=REPO,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        dl_out, _ = dl.communicate(timeout=left(900))
        rc["rc_model"] = dl.returncode
    except subprocess.TimeoutExpired:
        dl.kill()
        dl_out, rc["rc_model"] = "", 124
    model_path = (dl_out or "").strip().splitlines()[-1] if dl_out else ""
    rc["rc_data"] = sh(
        ".venv/bin/python -c 'from rl import data; "
        'print(len(data.gsm8k("train")), len(data.gsm8k("test")), len(data.math500()))\'',
        left(300),
        log=f"{OUT}/data.log",
    )
    ver = out(
        ".venv/bin/python -c 'import torch, triton, transformers; "
        "print(torch.__version__); print(triton.__version__); print(transformers.__version__); "
        "print(torch.cuda.get_device_name(0)); print(torch.cuda.device_count())'"
    ).splitlines()
    ver += [None] * (5 - len(ver))
    emit(
        "setup",
        {
            "sha": out("git rev-parse HEAD"),
            "sha_pinned": SHA,
            "dirty": out("git status --porcelain"),
            **rc,
            "torch": ver[0],
            "triton": ver[1],
            "transformers": ver[2],
            "gpu": ver[3],
            "gpus": ver[4],
            "model_path": model_path,
            "revision_in_path": REVISION in model_path,
            "model_dl_s": round(time.time() - t_dl),
            "minutes": minutes(),
        },
    )
    if any(rc.values()) or REVISION not in model_path:
        raise SystemExit(f"setup failed: {rc} model {model_path!r}")

    t = time.time()
    log = f"{OUT}/tests.log"
    r = sh(TESTS, cap("tests"), log=log)
    try:
        tlines = open(log).read().splitlines()
    except OSError:
        tlines = []
    last = tlines[-1] if tlines else ""
    emit(
        "tests",
        {
            "rc": r,
            "ok": r == 0 and " passed" in last and "failed" not in last,
            "last": last[:200],
            "failed": [x[:200] for x in tlines if x.startswith(("FAILED", "ERROR"))][
                :8
            ],
            "minutes": minutes(),
            "part_minutes": minutes(t),
        },
    )

    smi = subprocess.Popen(
        SMI_CMD, stdout=open(f"{OUT}/gpu.csv", "w"), stderr=subprocess.DEVNULL
    )
    common = COMMON.format(model=model_path)
    try:
        d = f"{OUT}/base"
        res = run_part(
            "base",
            f"train --out {d} {common} --train-device cuda:0 --steps 0 --eval-at 0 --math500",
            model_path,
        )
        res["evals"] = [
            {k: v for k, v in e.items() if k != "correct"}
            for e in jsonl(f"{d}/evals.jsonl")
        ]
        emit("base", res)

        d = f"{OUT}/bench"
        res = run_part(
            "bench",
            f"bench --out {d} {common} --rounds {ROUNDS} --warm-s {WARM_S}",
            model_path,
        )
        res["records"] = len(jsonl(f"{d}/bench.jsonl"))
        emit("bench", res)

        d = f"{OUT}/inloop"
        res = run_part(
            "inloop",
            f"train --out {d} {common} --train-device cuda:0 --steps {INLOOP_STEPS} "
            f'--alternate-steps {INLOOP_STEPS} --block {BLOCK} --eval-at "" --lr 1e-6',
            model_path,
        )
        res["steps"] = len(jsonl(f"{d}/steps.jsonl"))
        emit("inloop", res)

        calib = {}
        t = time.time()
        for lr in CALIB_LRS:
            d = f"{OUT}/calib_{lr}"
            left_s = max(1.0, CAPS_S["calib"] - (time.time() - t))
            r = sh(
                f".venv/bin/python -m rl.run train --out {d} {common} --train-device cuda:0 "
                f'--steps {CALIB_STEPS} --eval-at "" --lr {lr}',
                max(1.0, min(left_s, SESSION_S - (time.time() - T0))),
                log=f"{OUT}/calib_{lr}.log",
            )
            calib[lr] = {
                "rc": r,
                "steps": len(jsonl(f"{d}/steps.jsonl")),
                "gpu_left_after": clear_gpus(),
            }
            bundle()
        emit("calib", {"runs": calib, "minutes": minutes(), "part_minutes": minutes(t)})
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
