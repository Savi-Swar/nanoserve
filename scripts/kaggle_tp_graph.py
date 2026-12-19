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
    served    serve.py --tp 2 --engine paged_fused_graph on the 3B model:
              ready, 4 completions, SIGTERM; records how long the server
              took to exit, whether a rank's teardown watchdog fired, and
              the GPU processes left afterwards                (cap 20 min)
    compiled  the same as graph with --graphs --compile       (cap 35 min)
    graph_f3, compiled_f3
              graph and compiled with NANOSERVE_FUSED_ATTN=3 (the
              tensor-core attention kernel the one-GPU best engine runs):
              set in the environment, so every rank and the one-GPU path
              run it                                   (caps 25 and 35 min)

PARTS picks which of the parts run (version 1 ran eager, graph and
compiled, and the graphed ranks hung in teardown; version 2 runs graph,
served, graph_f3, compiled and compiled_f3 after the fix).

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
CHECKS = {
    "eager": "",
    "graph": " --graphs",
    "compiled": " --graphs --compile",
    "graph_f3": " --graphs",
    "compiled_f3": " --graphs --compile",
}
CHECK_ENV = {
    "graph_f3": {"NANOSERVE_FUSED_ATTN": "3"},
    "compiled_f3": {"NANOSERVE_FUSED_ATTN": "3"},
}
CAPS_S = {
    "tests": 600,
    "eager": 1200,
    "graph": 1500,
    "served": 1200,
    "compiled": 2100,
    "graph_f3": 1500,
    "compiled_f3": 2100,
}
PARTS = os.environ.get(
    "NANOSERVE_PARTS", "graph served graph_f3 compiled compiled_f3"
).split()
SERVE = [
    ".venv/bin/python",
    "serve.py",
    "--model",
    "Qwen/Qwen2.5-3B-Instruct",
    "--tp",
    "2",
    "--engine",
    "paged_fused_graph",
    "--port",
    "8791",
]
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
        env=CHECK_ENV.get(name),
        log=f"{OUT}/{name}.log",
    )
    d = load(f"{REPO}/results/tp_check_t4_{name}.json")
    if "missing" not in d:
        with open(f"{OUT}/tp_check_t4_{name}.json", "w") as f:
            json.dump(d, f, indent=1)
    res = {"rc": rc, "minutes": minutes(), "part_minutes": minutes(t)}
    res["env"] = CHECK_ENV.get(name, {})
    res.update({k: d.get(k) for k in KEYS})
    for k in ("single_tok_s", "tp_tok_s"):
        v = d.get(k) or {}
        res[k] = [round(x, 1) for x in v.get("runs", [])]
    if "missing" in d:
        res["missing"] = d["error"]
    emit(name, res)
    return rc


def _gpu_pids() -> list[str]:
    q = out("nvidia-smi --query-compute-apps=pid --format=csv,noheader", cwd="/")
    return [x.strip() for x in q.splitlines() if x.strip()]


def served() -> int:
    """Start a graphed tensor-parallel server, use it, stop it with SIGTERM
    (what bench/compare.py sends), and see that every rank leaves."""
    import signal
    import urllib.request

    t = time.time()
    cap = CAPS_S["served"]
    base = "http://127.0.0.1:8791"
    res = {"cmd": " ".join(SERVE), "gpu_pids_before": _gpu_pids()}
    log = open(f"{OUT}/served.log", "w")
    p = subprocess.Popen(
        SERVE, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
    )
    ready = False
    while time.time() - t < cap - 240 and p.poll() is None:
        try:
            with urllib.request.urlopen(base + "/healthz", timeout=5) as r:
                ready = r.status == 200
        except Exception:  # noqa: BLE001
            pass
        if ready:
            break
        time.sleep(3)
    res["ready"] = ready
    res["ready_s"] = round(time.time() - t, 1)
    done = 0
    texts = []
    for i in range(4 if ready else 0):
        body = json.dumps(
            {
                "model": "Qwen/Qwen2.5-3B-Instruct",
                "prompt": f"Count from {i} to {i + 5}:",
                "max_tokens": 24,
                "temperature": 0,
            }
        ).encode()
        req = urllib.request.Request(
            base + "/v1/completions",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                texts.append(json.load(r)["choices"][0]["text"][:80])
                done += 1
        except Exception as ex:  # noqa: BLE001
            texts.append(repr(ex)[:120])
    res["completions_ok"] = done
    res["texts"] = texts
    res["gpu_pids_serving"] = _gpu_pids()
    t_term = time.time()
    if p.poll() is None:
        p.send_signal(signal.SIGTERM)
    try:
        res["exit_code"] = p.wait(timeout=180)
        res["exit_s"] = round(time.time() - t_term, 1)
    except subprocess.TimeoutExpired:
        res["exit_code"] = None
        res["exit_s"] = None
        os.killpg(p.pid, 9)
        p.wait()
    log.close()
    time.sleep(5)
    res["gpu_pids_after"] = _gpu_pids()
    # left by any process of the server's group (an orphaned rank)
    res["group_left"] = out(f"pgrep -g {p.pid} || true", cwd="/")
    text = open(f"{OUT}/served.log", errors="replace").read()
    res["watchdog_fired"] = "most recent call first" in text
    res["tail"] = text.splitlines()[-6:]
    res["part_minutes"] = minutes(t)
    ok = (
        ready
        and done == 4
        and res["exit_code"] == 0
        and not res["gpu_pids_after"]
        and not res["group_left"]
        and not res["watchdog_fired"]
    )
    res["ok"] = ok
    emit("served", res)
    return 0 if ok else 1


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
    rcs = {}
    for name in PARTS:
        rcs[name] = served() if name == "served" else check(name)
    emit("done", {"rcs": rcs, "minutes": minutes()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
