"""Kaggle GPU kernel (two T4s, internet on): the SCORED session of the 7B
two-GPU gap row (docs/tp7b_gap.md, "The prediction"; scored by
bench/tp7b_gap_summary.py). nanoserve now splits the LM head by vocabulary
under tensor parallel (server/tensor_parallel.py, VocabParallelHead); the
rounds repeat PR 108's (scripts/kaggle_tp7b_vllm.py) against vLLM on two
GPUs with the same KV pool and no prefix cache.

Clones nanoserve at SHA and syncs its pinned deps, installs vLLM VLLM_VERSION
in its own venv while the model downloads at the pinned revision, then runs,
in order and each under its own cap (the session stops at SESSION_S):

    tests     the tensor-parallel tests (the split head among them), the
              compare arms' tests and the step profiler's   (cap 8 min)
    round_1   bench.compare: nanoserve_default_tp, then vllm_tp_nopc, short
              prompts at concurrency 32, 64 warm-up requests sent at
              concurrency 32, 3 timed runs of 64 requests of 128 tokens,
              every text kept                                  (cap 18 min)
    round_2   the same with vLLM first                         (cap 18 min)
    round_3   as round_1                                       (cap 18 min)
    round_4   as round_2                                       (cap 18 min)
    step_off_1  bench.tp_stepprof with NANOSERVE_TP_VOCAB_HEAD=0: the head
                replicated, as in PR 108                       (cap 10 min)
    step_on     bench.tp_stepprof, the head split (the default) (cap 10 min)
    step_off_2  as step_off_1, so the split run sits between two
                replicated ones (addendum of 2026-12-23)       (cap 10 min)

Every file lands in OUT, bundled into a tar.gz rewritten after each part;
each part prints a compact JSON between ===RESULT <name>=== and ===END===.
__SHA__ is replaced at push time:

    NANOSERVE_SHA=<commit> python scripts/kaggle_tp7b_gap.py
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
BUNDLE = "/kaggle/working/nanoserve_tp7b_gap.tar.gz"
T0 = time.time()

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
HF_CACHE = "/tmp/hf"
VLLM_VERSION = "0.34.0"
VLLM_VENV = "/tmp/venv-vllm"
TESTS = (
    ".venv/bin/python -m pytest -q -rfEs tests/test_tensor_parallel.py "
    "tests/test_tp_graph.py tests/test_compare_tp7b.py tests/test_tp_stepprof.py"
)
ENGINE = "paged_fused_graph_compiled"
# the engine's defaults on a T4 for the compiled engine: the captured prefill
# and the tensor-core attention kernel (docs/tp_graph.md)
ENV = {"NANOSERVE_GRAPH_PREFILL": "1", "NANOSERVE_FUSED_ATTN": "3"}
AB_ARGS = (
    "--workload short --concurrency 32 --runs 3 --warmup 64 --warmup-at-concurrency "
    "--max-tokens 128 --tp 2 --save-texts --wait-quiet 0 --max-swap-gb 0"
)
NV, VL = "nanoserve_default_tp", "vllm_tp_nopc"
ROUNDS = {
    "round_1": f"{NV} {VL}",
    "round_2": f"{VL} {NV}",
    "round_3": f"{NV} {VL}",
    "round_4": f"{VL} {NV}",
}
# the step A/B after the rounds: replicated, split, replicated, so the
# split head's saving is read against a replicated run on either side
OFF_ENV = {"NANOSERVE_TP_VOCAB_HEAD": "0"}
STEPS = {"step_off_1": OFF_ENV, "step_on": {}, "step_off_2": OFF_ENV}
CAPS_S = {"tests": 480, **{k: 1080 for k in ROUNDS}, **{k: 600 for k in STEPS}}
# 1.76 session hours (2xT4), twice the pessimistic 0.88 h (docs/tp7b_gap.md,
# the addendum of 2026-12-23)
SESSION_S = 6336
UNSET = ("VIRTUAL_ENV", "PIP_TARGET", "NANOSERVE_FUSED_ATTN", "NANOSERVE_GRAPH_PREFILL")
# ===RESULT setup=== reports the head setting the served arm runs with
HEAD_CHECK = (
    ".venv/bin/python -c 'from server.tensor_parallel import vocab_head_on; "
    "print(vocab_head_on())'"
)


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
            ["pkill", "-9", "-f", "vllm.entrypoints|serve.py --engine|bench.compare"]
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


def round_part(name: str, servers: str, model_path: str) -> None:
    t = time.time()
    path = f"{OUT}/{name}.json"
    r = sh(
        f".venv/bin/python -m bench.compare --servers {servers} "
        f"--vllm-python {VLLM_VENV}/bin/python --engine {ENGINE} --device cuda "
        f"--model {model_path} {AB_ARGS} --out {path} --md {path[:-5]}.md",
        cap(name),
        env={**ENV, "NANOSERVE_READY_TIMEOUT": "900"},
        log=f"{OUT}/{name}.log",
    )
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
            "minutes": minutes(),
            "part_minutes": minutes(t),
        },
    )


def step_part(name: str, env: dict, model_path: str) -> None:
    t = time.time()
    path = f"{OUT}/{name}.json"
    r = sh(
        f".venv/bin/python -m bench.tp_stepprof --model {model_path} --out {path}",
        cap(name),
        env={**ENV, **env},
        log=f"{OUT}/{name}.log",
    )
    left = clear_gpus()
    d = load(path)
    ranks = d.get("ranks") or {}
    emit(
        name,
        {
            "rc": r,
            "gpu_left_after": left,
            "env": env,
            "lm_head": [(ranks.get(k) or {}).get("lm_head") for k in ("0", "1")],
            "mismatches": (ranks.get("1") or {}).get("mismatches"),
            "summary": d.get("summary"),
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

    sh("nvidia-smi; nvidia-smi topo -m", 60, cwd="/", log=f"{OUT}/nvidia-smi.log")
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
    # the model downloads while vLLM installs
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
    t_v = time.time()
    rc["rc_vllm_venv"] = sh(f"uv venv -q --python 3.12 {VLLM_VENV}", 120, cwd="/")
    rc["rc_vllm"] = sh(
        f"uv pip install -q --python {VLLM_VENV}/bin/python vllm=={VLLM_VERSION}",
        1200,
        cwd="/",
    )
    vllm_s = time.time() - t_v
    try:
        dl_out, _ = dl.communicate(timeout=1200)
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
    vver = out(
        f"{VLLM_VENV}/bin/python -c 'import vllm, torch; "
        "print(vllm.__version__); print(torch.__version__)'",
        cwd="/",
    ).splitlines()
    vver += [None] * (2 - len(vver))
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
            "vllm": vver[0],
            "vllm_torch": vver[1],
            "model_path": model_path,
            "revision_in_path": REVISION in model_path,
            "model_dl_s": round(time.time() - t_dl),
            "vllm_install_s": round(vllm_s),
            "vocab_head_on": out(HEAD_CHECK),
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
    # the rounds run past a failing test; the scorer reads tests.ok

    for name, servers in ROUNDS.items():
        round_part(name, servers, model_path)
    for name, env in STEPS.items():
        step_part(name, env, model_path)
    print(f"\nALL DONE in {minutes()} min; bundle at {BUNDLE}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
