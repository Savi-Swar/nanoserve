"""Kaggle GPU kernel (two T4s, internet on): D-P-1, one seed of the three
of the SimpleRL-Zoo replication (docs/rl_dp1_t4.md, "The prediction"; scored
by bench/rl_dp1_summary.py over the three sessions' outputs). Trainer on GPU
0, nanoserve on GPU 1. vLLM is not installed.

Clones nanoserve at SHA and syncs its pinned deps, downloads Qwen2.5-0.5B
(base) at the pinned revision, fetches GSM8K, MATH-500 and SimpleRL-Zoo's
MATH levels 1 to 4 (their sha256s pinned in rl/data.py), runs the tests,
starts an nvidia-smi sampler on both GPUs (gpu.csv, one row per GPU per
second), then runs, each under its own cap (the session stops at SESSION_S):

    tests     the RL tests and the batch sampler's                 (cap 8 min)
    dry       2 steps of the scored settings on a 2-layer model, 16
              problems per evaluation, greedy and sampled           (cap 10 min)
    train     STEPS GRPO steps at LR on nanoserve, MATH levels 1 to 4
              under SimpleRL-Zoo's simpler prompt, MATH-checker reward,
              64 prompts x 8 at temperature 1, at most 512 new tokens,
              seed SEED; greedy evaluation of GSM8K test (1,319) and
              MATH-500 at steps EVAL_AT, and sampled (temperature 1.0,
              top-p 0.95, one sample per problem) at SAMPLED_AT. The run
              stops itself after DEADLINE_S of training         (cap 210 min)

Every step and evaluation is written to OUT as it finishes (steps.jsonl,
evals.jsonl), bundled into a tar.gz rewritten after each part; each part
prints a compact JSON between ===RESULT <name>=== and ===END===. __SHA__ and
__SEED__ are replaced at push time:

    NANOSERVE_SHA=<commit> NANOSERVE_RL_SEED=<0|1|2> python scripts/kaggle_rl_dp1.py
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
SEED = os.environ.get("NANOSERVE_RL_SEED", "__SEED__")
REPO = "/tmp/nanoserve"
OUT = "/kaggle/working/out"
BUNDLE = "/kaggle/working/nanoserve_rl_dp1.tar.gz"
T0 = time.time()

MODEL_ID = "Qwen/Qwen2.5-0.5B"
REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"
HF_CACHE = "/tmp/hf"
TESTS = (
    ".venv/bin/python -m pytest -q -rfEs tests/test_rl_tasks_grpo.py "
    "tests/test_rl_rollout_sync.py tests/test_rl_train.py tests/test_rl_evaluate.py "
    "tests/test_rl_data.py tests/test_batched_sampling.py tests/test_sample_logprobs.py "
    "tests/test_rl_dp1_run.py tests/test_rl_dp1_t4.py"
)
# the shared settings of every GPU part: 64 x 8 rollouts at temperature 1, at
# most 512 new tokens (session 2's); the engines on GPU 1
COMMON = (
    "--model {model} --roll-device cuda:1 --prompts 64 --group 8 "
    "--max-tokens 512 --temperature 1.0 --num-blocks 24000 --hf-batch 512"
)
STEPS = 100
LR = "3e-6"
EVAL_AT = "0,100"  # greedy: the paper's baseline decoding, and step 100's
SAMPLED_AT = "100"  # the paper's decoding for its trained rows
TOP_P = "0.95"
# the dry part's evaluations, (step, set, temperature, top-p): both sets
# greedy at steps 0 and 2 and sampled at step 2, as the scored run's are
DRY_EVALS = {
    *((st, n, 0.0, 1.0) for st in (0, 2) for n in ("gsm8k", "math500")),
    *((2, f"{n}_sampled", 1.0, float(TOP_P)) for n in ("gsm8k", "math500")),
}
PYARROW = "pyarrow==27.0.0"
# training stops itself here (rl.run --deadline-s), leaving the cap room for
# the four evaluations after the last step taken
DEADLINE_S = 11700
CAPS_S = {"tests": 480, "dry": 600, "train": 12600}
# the cap per session: setup, tests, the dry part and the train part's cap
SESSION_S = 14880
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


def deadline_for(cap_s: float) -> int:
    """Training's own stop: DEADLINE_S, cut after a slow setup so the part's
    cap still leaves the same room for the last evaluation."""
    return max(1, int(min(DEADLINE_S, cap_s - (CAPS_S["train"] - DEADLINE_S))))


def train_args(d: str, common: str, deadline_s: int = DEADLINE_S) -> str:
    """The rl.run arguments of the scored run (docs/rl_dp1_t4.md)."""
    return (
        f"train --out {d} {common} --train-device cuda:0 --backend nanoserve "
        f"--reward exact --steps {STEPS} --lr {LR} --seed {SEED} "
        f"--train-set math_l14 --prompt simple "
        f"--eval-at {EVAL_AT} --math500 --sampled-at {SAMPLED_AT} "
        f"--sample-temperature 1.0 --sample-top-p {TOP_P} --deadline-s {deadline_s}"
    )


def dry_args(d: str, common: str) -> str:
    """The dry part: the scored arguments for 2 steps on a 2-layer model,
    16 problems per evaluation, greedy and sampled at step 2, 64 new tokens."""
    return (
        train_args(d, common, 300)
        .replace(f"--steps {STEPS}", "--steps 2")
        .replace(f"--eval-at {EVAL_AT}", "--eval-at 0,2")
        .replace(f"--sampled-at {SAMPLED_AT}", "--sampled-at 2")
        + " --layers 2 --eval-limit 16 --max-tokens 64 --eval-tokens 64"
    )


def dry_ok(dres: dict) -> bool:
    """The dry part returned 0, took its 2 steps and wrote exactly its six
    evaluations at their settings; anything else stops the session before
    a 3 h train part that the scorer would call "not measured"."""
    got = {tuple(e) for e in dres.get("evals") or []}
    return dres.get("rc") == 0 and dres.get("steps") == 2 and got == DRY_EVALS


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
    if SEED not in ("0", "1", "2"):
        raise SystemExit(f"SEED must be 0, 1 or 2, got {SEED!r}")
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
    # the MATH split is a parquet file; pyarrow reads it (not a project dep)
    rc["rc_pyarrow"] = sh(
        f"uv pip install -q --python .venv/bin/python {PYARROW}", left(300)
    )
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
        'print(len(data.gsm8k("train")), len(data.gsm8k("test")), len(data.math500()), '
        "len(data.math_l14()))'",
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
            "seed": SEED,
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
    # a skipped test is not a passed one: the memory check skips without two GPUs
    tests_ok = (
        r == 0 and " passed" in last and "failed" not in last and "skipped" not in last
    )
    emit(
        "tests",
        {
            "rc": r,
            "ok": tests_ok,
            "last": last[:200],
            "failed": [x[:200] for x in tlines if x.startswith(("FAILED", "ERROR"))][
                :8
            ],
            "minutes": minutes(),
            "part_minutes": minutes(t),
        },
    )
    # the scorer calls such a session "not measured"; the tests hold the
    # full-size memory check (docs/rl_dp1_t4.md, 2027-01-02)
    if not tests_ok:
        raise SystemExit(f"tests failed or skipped: {last[:200]!r}")

    smi = subprocess.Popen(
        SMI_CMD, stdout=open(f"{OUT}/gpu.csv", "w"), stderr=subprocess.DEVNULL
    )
    common = COMMON.format(model=model_path)
    try:
        dd = f"{OUT}/dry"
        dres = run_part("dry", dry_args(dd, common), model_path)
        dres["steps"] = len(jsonl(f"{dd}/steps.jsonl"))
        dres["evals"] = sorted(
            [e["step"], e["set"], e.get("temperature"), e.get("top_p")]
            for e in jsonl(f"{dd}/evals.jsonl")
        )
        emit("dry", dres)
        if not dry_ok(dres):
            raise SystemExit(f"dry part failed: {dres}")
        d = f"{OUT}/train"
        dl = deadline_for(cap("train"))
        res = run_part(
            "train",
            train_args(d, common, dl),
            model_path,
            {"seed": int(SEED), "deadline_s": dl},
        )
        res["steps"] = len(jsonl(f"{d}/steps.jsonl"))
        res["evals"] = [
            {k: v for k, v in e.items() if k != "correct"}
            for e in jsonl(f"{d}/evals.jsonl")
        ]
        emit("train", res)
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
