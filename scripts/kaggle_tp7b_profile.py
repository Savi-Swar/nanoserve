"""Kaggle GPU kernel (two T4s, internet on): the EXPLORATORY, UNSCORED
profile of nanoserve's two-GPU decode step at 7B (docs/tp7b_gap.md). It looks
for where nanoserve's step loses its ~6.5 ms to vLLM's (PR 108: TPOT 60.2
against 53.7 ms at concurrency 32). Nothing here is a README result.

Clones nanoserve at SHA, syncs its pinned deps and downloads
Qwen2.5-7B-Instruct at the pinned revision, then runs, in order and each
under its own cap (the session stops at SESSION_S):

    tests     the profilers' tests and the tensor-parallel graph tests
                                                                (cap 6 min)
    stepprof  bench.tp_stepprof: the served engine's state on two ranks,
              batch 32, 128 tokens; clean step times, the control channel,
              and torch.profiler on both ranks over decode steps 40-59
                                                               (cap 15 min)
    nccl_*    bench.nccl_ar: all-reduce latency at [1|8|32, 3584] fp16,
              eager and inside a CUDA graph of 56, once per NCCL setting:
              default, NCCL_PROTO=LL, NCCL_PROTO=Simple, NCCL_P2P_DISABLE=1
                                                         (cap 3 min each)
    loopprof  bench.compare, nanoserve_default_tp alone, short prompts at
              concurrency 32, 64 warm-up requests at concurrency 32, 2 timed
              runs, with NANOSERVE_LOOP_PROF: the served loop's split per
              pass (admit, evict, step, deliver)              (cap 12 min)

Every file lands in OUT, bundled into a tar.gz rewritten after each part;
each part prints a compact JSON between ===RESULT <name>=== and ===END===.
__SHA__ is replaced at push time:

    NANOSERVE_SHA=<commit> python scripts/kaggle_tp7b_profile.py
"""

from __future__ import annotations

import glob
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
BUNDLE = "/kaggle/working/nanoserve_tp7b_profile.tar.gz"
T0 = time.time()

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
HF_CACHE = "/tmp/hf"
TESTS = (
    ".venv/bin/python -m pytest -q -rfEs tests/test_tp_stepprof.py "
    "tests/test_tp_graph.py"
)
ENGINE = "paged_fused_graph_compiled"
# the engine's defaults on a T4 for the compiled engine, as PR 108 served it
ENV = {"NANOSERVE_GRAPH_PREFILL": "1", "NANOSERVE_FUSED_ATTN": "3"}
NCCL = {
    "nccl_default": {},
    "nccl_ll": {"NCCL_PROTO": "LL"},
    "nccl_simple": {"NCCL_PROTO": "Simple"},
    "nccl_p2p_off": {"NCCL_P2P_DISABLE": "1"},
}
LOOP_ARGS = (
    "--servers nanoserve_default_tp --workload short --concurrency 32 --runs 2 "
    "--warmup 64 --warmup-at-concurrency --max-tokens 128 --tp 2 "
    "--wait-quiet 0 --max-swap-gb 0"
)
CAPS_S = {"tests": 360, "stepprof": 900, **{k: 180 for k in NCCL}, "loopprof": 720}
# 0.8 session hours (2xT4): twice a pessimistic 0.4 h (docs/tp7b_gap.md)
SESSION_S = 2880
UNSET = ("VIRTUAL_ENV", "PIP_TARGET", "NANOSERVE_FUSED_ATTN", "NANOSERVE_GRAPH_PREFILL")


def cap(name: str) -> float:
    """The part's cap, cut to what is left of SESSION_S; at least 1 s, so a
    part with nothing left stops at once with rc 124."""
    return max(1.0, min(CAPS_S[name], SESSION_S - (time.time() - T0)))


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
    """After a capped or failed round a server may hold a GPU; this is a
    throwaway Kaggle host, so kill what bench.compare starts by pattern."""
    left = gpu_free()
    if left:
        subprocess.run(
            [
                "pkill",
                "-9",
                "-f",
                "serve.py --engine|bench.compare|bench.tp_stepprof|bench.nccl_ar",
            ]
        )
        time.sleep(5)
    return left


def part_json(name: str, path: str, r: int, t: float, keep) -> None:
    d = load(path)
    emit(name, {"rc": r, **keep(d), "minutes": minutes(), "part_minutes": minutes(t)})


def main() -> int:
    if not re.fullmatch(r"[0-9a-f]{40}", SHA):
        raise SystemExit(f"SHA must be a full 40-hex commit, got {SHA!r}")
    os.makedirs(OUT, exist_ok=True)
    for k in sorted(os.environ):
        if k.startswith(("UV_", "NANOSERVE_", "NCCL_")) or k in UNSET:
            print(f"unset {k}={os.environ.pop(k)}", flush=True)
    os.environ["HF_HUB_CACHE"] = HF_CACHE

    sh(
        "nvidia-smi; nvidia-smi topo -m; nvidia-smi topo -p2p r",
        60,
        cwd="/",
        log=f"{OUT}/nvidia-smi.log",
    )
    sh(
        "nproc; free -g; df -h / /tmp /kaggle/working",
        60,
        cwd="/",
        log=f"{OUT}/host.log",
    )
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
    t_dl = time.time()
    dl = subprocess.run(
        [
            ".venv/bin/python",
            "-c",
            "from huggingface_hub import snapshot_download as s; "
            f"print(s({MODEL_ID!r}, revision={REVISION!r}, cache_dir={HF_CACHE!r}, "
            "allow_patterns=['*.json', '*.safetensors', '*.txt']))",
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=1200,
    )
    rc["rc_model"] = dl.returncode
    model_path = dl.stdout.strip().splitlines()[-1] if dl.stdout.strip() else ""
    ver = out(
        ".venv/bin/python -c 'import torch, triton; "
        "print(torch.__version__); print(triton.__version__); "
        "print(torch.cuda.get_device_name(0)); print(torch.cuda.device_count()); "
        'print(".".join(map(str, torch.cuda.nccl.version())))\''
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
            "gpu": ver[2],
            "gpus": ver[3],
            "nccl": ver[4],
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

    t = time.time()
    path = f"{OUT}/tp_stepprof.json"
    r = sh(
        f".venv/bin/python -m bench.tp_stepprof --model {model_path} --out {path}",
        cap("stepprof"),
        env=ENV,
        log=f"{OUT}/stepprof.log",
    )
    left = clear_gpus()
    part_json(
        "stepprof",
        path,
        r,
        t,
        lambda d: {
            "gpu_left_after": left,
            "summary": d.get("summary"),
            "graph_steps": (d.get("ranks") or {}).get("0", {}).get("graph_steps"),
            "passes_equal": (d.get("ranks") or {}).get("0", {}).get("passes_equal"),
            "mismatches": (d.get("ranks") or {}).get("1", {}).get("mismatches"),
            "top_kernels_rank0": [
                (k["name"][:60], round(k["us"]), k["count"], k["kind"])
                for k in (d.get("ranks") or {})
                .get("0", {})
                .get("window", {})
                .get("top_kernels", [])[:12]
            ],
        },
    )

    for name, env in NCCL.items():
        t = time.time()
        path = f"{OUT}/{name}.json"
        r = sh(
            f".venv/bin/python -m bench.nccl_ar --out {path}",
            cap(name),
            env=env,
            log=f"{OUT}/{name}.log",
        )
        left = clear_gpus()
        part_json(
            name,
            path,
            r,
            t,
            lambda d: {
                "gpu_left_after": left,
                "env": d.get("env"),
                "nccl": d.get("nccl"),
                "summary": d.get("summary"),
            },
        )

    t = time.time()
    path = f"{OUT}/loopprof_compare.json"
    r = sh(
        f".venv/bin/python -m bench.compare {LOOP_ARGS} --engine {ENGINE} "
        f"--device cuda --model {model_path} --out {path} --md {path[:-5]}.md",
        cap("loopprof"),
        env={
            **ENV,
            "NANOSERVE_READY_TIMEOUT": "900",
            "NANOSERVE_LOOP_PROF": f"{OUT}/loopprof.json",
        },
        log=f"{OUT}/loopprof.log",
    )
    left = clear_gpus()
    sh(f"mkdir -p {OUT}/logs && cp -r results/compare_logs/. {OUT}/logs/")
    loops = {
        os.path.basename(p): load(p)
        for p in sorted(glob.glob(f"{OUT}/loopprof.*.json"))
    }
    d = load(path)
    emit(
        "loopprof",
        {
            "rc": r,
            "gpu_left_after": left,
            "complete": d.get("complete"),
            "tok_s": [
                round(x["tokens_per_s"], 1)
                for c in d.get("cells") or []
                for x in c.get("runs") or []
            ],
            "loops": {k: v.get("by_batch", {}).get("32") for k, v in loops.items()},
            "minutes": minutes(),
            "part_minutes": minutes(t),
        },
    )
    print(f"\nALL DONE in {minutes()} min; bundle at {BUNDLE}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
