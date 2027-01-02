"""Kaggle GPU kernel (one T4 used, internet on): the cancellation soak
(docs/cancel_soak_t4.md; scored by bench/cancel_soak_summary.py). vLLM is not
installed.

Clones nanoserve at SHA and syncs its pinned deps, downloads
Qwen2.5-1.5B-Instruct at the pinned revision, runs the soak's tests, then:

    serve     serve.py --engine paged_fused_graph on GPU 0, and its /info
    soak      bench.cancel_soak against it: PART "rehearsal" sends 60,000
              requests, PART "scored" 1,000,000; the client stops itself
              between rounds at its own time cap
    explain   after the server has stopped, bench.cancel_soak_explain: is
              each distinct mismatched text a near tie?

soak.json is rewritten after every round, and the bundle with it. Each part
prints a compact JSON between ===RESULT <name>=== and ===END===. __SHA__ and
__PART__ are replaced at push time:

    NANOSERVE_SHA=<commit> NANOSERVE_SOAK=<rehearsal|scored> \\
        python scripts/kaggle_cancel_soak.py
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request

SHA = os.environ.get("NANOSERVE_SHA", "__SHA__")
PART = os.environ.get("NANOSERVE_SOAK", "__PART__")
REPO = "/tmp/nanoserve"
OUT = "/kaggle/working/out"
BUNDLE = "/kaggle/working/nanoserve_cancel_soak.tar.gz"
T0 = time.time()

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
HF_CACHE = "/tmp/hf"
PORT = 8000
URL = f"http://127.0.0.1:{PORT}"
TESTS = (
    ".venv/bin/python -m pytest -q -rfEs tests/test_cancel_soak.py "
    "tests/test_cancel_soak_explain.py tests/test_cancel_soak_summary.py "
    "tests/test_cancel_soak_t4.py tests/test_late_cancel.py tests/test_refusals.py"
)
# 1,024 blocks hold 32 rows of any request here many times over, and keep the
# too-long prompt short: 16 tokens a block, one block the graphs' own
SERVE = (
    "serve.py --engine paged_fused_graph --device cuda --max-batch 32 "
    f"--num-blocks 1024 --max-queue 64 --port {PORT}"
)
REQUESTS = {"rehearsal": 60_000, "scored": 1_000_000}
ROUND = {"rehearsal": 4_000, "scored": 20_000}
SOAK = (
    f"-m bench.cancel_soak --url {URL} --seed 0 --concurrency 32 "
    "--prompts 64 --full-tokens 12 --cancel-frac 0.12 --cancel-tokens 64 "
    "--cancel-read 4 --oversize-frac 0.005 --oversize-repeat 1000"
)
SETUP_S = 720
CAPS = {  # seconds: tests, server start, soak, explain
    "rehearsal": {"tests": 480, "start": 300, "soak": 1500, "explain": 600},
    "scored": {"tests": 600, "start": 300, "soak": 13200, "explain": 900},
}
# the client stops between rounds this long before its part's cap: a round
# and its checks fit in the difference
SOAK_MARGIN_S = 420
SESSION_S = {"rehearsal": 3600, "scored": 16200}
# and every NANOSERVE_ variable: the server runs its defaults, the fused
# launch (NANOSERVE_FUSED_ATTN) among them
UNSET = ("VIRTUAL_ENV", "PIP_TARGET")


def session_s() -> float:
    return SESSION_S.get(PART, 0)


def cap(name: str) -> float:
    """The part's cap, cut to what is left of the session; at least 1 s."""
    return max(1.0, min(CAPS[PART][name], session_s() - (time.time() - T0)))


def soak_args(cap_s: float, pid: int) -> str:
    return (
        f"{SOAK} --requests {REQUESTS[PART]} --round {ROUND[PART]} --server-pid {pid} "
        f"--time-cap-s {max(1, int(cap_s - SOAK_MARGIN_S))} --out {OUT}/soak.json"
    )


def left(t: float, budget: float = SETUP_S) -> float:
    """t, cut to what is left of budget seconds since T0; at least 1 s."""
    return max(1.0, min(t, budget - (time.time() - T0)))


def hard_stop() -> None:
    print(f"\nHARD STOP at {minutes()} min", flush=True)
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


def wait_ready(p: subprocess.Popen, cap_s: float) -> dict | None:
    """The server's /info once it answers; None if it exits or is too slow."""
    end = time.time() + cap_s
    while time.time() < end and p.poll() is None:
        try:
            with urllib.request.urlopen(URL + "/info", timeout=5) as r:
                return json.loads(r.read())
        except OSError:
            time.sleep(1)
    return None


def stop_server(p: subprocess.Popen, wait_s: float = 60) -> int:
    """SIGTERM drains it; the group is killed if it does not exit."""
    if p.poll() is None:
        p.send_signal(signal.SIGTERM)
        try:
            p.wait(timeout=wait_s)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
    return p.returncode


def tests_passed(rc: int, last: str) -> bool:
    return rc == 0 and " passed" in last and "failed" not in last


def main() -> int:
    if not re.fullmatch(r"[0-9a-f]{40}", SHA):
        raise SystemExit(f"SHA must be a full 40-hex commit, got {SHA!r}")
    if PART not in REQUESTS:
        raise SystemExit(f"PART must be rehearsal or scored, got {PART!r}")
    os.makedirs(OUT, exist_ok=True)
    for k in sorted(os.environ):
        if k.startswith(("UV_", "NANOSERVE_")) or k in UNSET:
            print(f"unset {k}={os.environ.pop(k)}", flush=True)
    os.environ["HF_HUB_CACHE"] = HF_CACHE
    stop = threading.Timer(session_s() + 60 - (time.time() - T0), hard_stop)
    stop.daemon = True
    stop.start()

    sh("nvidia-smi", left(60), cwd="/", log=f"{OUT}/nvidia-smi.log")
    sh("nproc; free -g; ulimit -n", left(60), cwd="/", log=f"{OUT}/host.log")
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
    rc["rc_model"] = sh(
        ".venv/bin/python -c 'from huggingface_hub import snapshot_download as s; "
        f'print(s("{MODEL_ID}", revision="{REVISION}", '
        'allow_patterns=["*.json", "*.safetensors", "*.txt"]))\'',
        left(900),
        log=f"{OUT}/model.log",
    )
    model = out(f"/usr/bin/tail -n 1 {OUT}/model.log", cwd="/")
    ver = out(
        ".venv/bin/python -c 'import torch, triton; print(torch.__version__); "
        "print(triton.__version__); print(torch.cuda.get_device_name(0))'"
    ).splitlines()
    emit(
        "setup",
        {
            "sha": out("git rev-parse HEAD"),
            "sha_pinned": SHA,
            "part": PART,
            "dirty": out("git status --porcelain"),
            **rc,
            "versions": ver,
            "model_path": model,
            "minutes": minutes(),
        },
    )
    if any(rc.values()) or not model.endswith(REVISION):
        raise SystemExit(f"setup failed: {rc} model {model!r}")

    r = sh(TESTS, cap("tests"), log=f"{OUT}/tests.log")
    last = out(f"/usr/bin/tail -n 1 {OUT}/tests.log", cwd="/")
    emit("tests", {"rc": r, "last": last[:200], "minutes": minutes()})
    if not tests_passed(r, last):
        raise SystemExit(f"tests failed: {last[:200]!r}")

    # not through sh(): the soak needs the server's own pid for /proc
    p = subprocess.Popen(
        [f"{REPO}/.venv/bin/python", *SERVE.split(), "--model", model],
        cwd=REPO,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="0", PYTHONUNBUFFERED="1"),
        stdout=open(f"{OUT}/server.log", "w"),
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        info = wait_ready(p, cap("start"))
        if info is None:
            raise SystemExit(f"the server did not start: rc {p.poll()}")
        with open(f"{OUT}/info.json", "w") as f:
            json.dump(info, f, indent=1)
        t = time.time()
        c = cap("soak")
        r = sh(f".venv/bin/python -u {soak_args(c, p.pid)}", c, log=f"{OUT}/soak.log")
        alive = p.poll() is None
        doc = load(f"{OUT}/soak.json")
        emit(
            "soak",
            {
                "rc": r,
                "server_alive_after": alive,
                "complete": doc.get("complete"),
                "stopped": doc.get("stopped"),
                "baseline": doc.get("baseline"),
                "totals": doc.get("totals"),
                "part_minutes": minutes(t),
                "minutes": minutes(),
            },
        )
    finally:
        rc_server = stop_server(p)
        bundle()
    if "missing" in doc:
        raise SystemExit("the soak wrote nothing")
    r = sh(
        ".venv/bin/python -m bench.cancel_soak_explain --device cuda "
        f"--soak {OUT}/soak.json --model {model} --out {OUT}/explain.json",
        cap("explain"),
        env={"CUDA_VISIBLE_DEVICES": "0"},
        log=f"{OUT}/explain.log",
    )
    emit(
        "explain",
        {
            "rc": r,
            "rc_server": rc_server,
            "summary": load(f"{OUT}/explain.json").get("summary"),
            "minutes": minutes(),
        },
    )
    print(f"\nALL DONE in {minutes()} min; bundle at {BUNDLE}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
