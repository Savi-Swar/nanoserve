"""Kaggle GPU kernel (T4, internet on): the go/no-go check for an EAGLE-style
draft head (docs/spec_eagle_check_t4.md).

Clones nanoserve at SHA, syncs the pinned deps, then runs, in order and each
under its own cap:

    tests   tests/test_spec_eagle.py and tests/test_spec_draft_graph.py; if
            any fails, or a CUDA test is skipped, the session stops
                                                                (cap 10 min)
    costs   scripts/spec_eagle_check.py --part costs, in its own process:
            the compiled graphed plain step without and with the skinny-GEMM
            table, the verify forward with it, and the one-layer cut's step.
            A cell the score needs that is missing stops the session
                                                                (cap 20 min)
    dry     the check on 128 prompts with one minute of training: the
            mixed-precision training path on this card before the long part.
            If it fails the session stops                       (cap 10 min)
    check   scripts/spec_eagle_check.py --part check: 4,800 prompts, 20
            minutes of training, the replay                    (cap 100 min)

The GPU's clock, power and throttle reasons are sampled every 0.5 s beside
the costs part (the first card only: the kernel has two and the model is on
the first). Every file lands in OUT, bundled into a tar.gz rewritten after
each part; the trained head is written beside the bundle, not into it. Each
part prints a compact JSON between ===RESULT <name>=== and ===END=== (in
pieces of at most 900 characters when longer). The session is scored by
bench/spec_eagle_check_summary.py. The SHA placeholder is replaced at push
time:

    NANOSERVE_SHA=<commit> python scripts/kaggle_spec_eagle.py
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
BUNDLE = "/kaggle/working/nanoserve_spec_eagle_t4.tar.gz"
HEAD = "/kaggle/working/eagle_head.pt"
# outside /kaggle/working: Kaggle saves that folder as the kernel's output
DATA_CACHE = "/tmp/hf_data"
T0 = time.time()

TESTS = (
    ".venv/bin/python -m pytest -q -rfEs tests/test_spec_eagle.py "
    "tests/test_spec_draft_graph.py"
)
CUDA_TEST = "test_spec_draft_graph"  # its CUDA test must run here
CHECK = ".venv/bin/python scripts/spec_eagle_check.py --device cuda"
DRY_ARGS = (
    "--part check --train-code 64 --train-sql 32 --train-prose 32 --held 4 "
    "--train-seconds 60 --eval-every 30"
)
CHECK_ARGS = (
    "--part check --train-code 2400 --train-sql 1200 --train-prose 1200 "
    "--held 24 --train-seconds 1200 --eval-every 300 --chunk 1024"
)
# the cells bench/spec_eagle_check_summary.py reads
COST_CELLS = (
    "plain_step_ms",
    "plain_step_table_ms",
    "verify_table_ms",
    "head_step_ms",
    "plain_step_table_again_ms",
)
GPU_QUERY = (
    "nvidia-smi -i 0 --query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,"
    "utilization.gpu,clocks_throttle_reasons.active --format=csv -lms 500"
)
# each at least twice a pessimistic estimate of its part
CAPS_S = {"tests": 600, "costs": 1200, "dry": 600, "check": 6000}
UNSET = ("VIRTUAL_ENV", "PIP_TARGET")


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
            d = json.load(f)
    except Exception as ex:  # noqa: BLE001
        return {"missing": path, "error": repr(ex)}
    return d if isinstance(d, dict) else {"missing": path, "error": "not an object"}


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


def gpu_samples(path: str) -> dict:
    """Mean SM clock and power over the sampled rows, and the throttle
    reasons seen (the csv's last column, a bit mask in hex)."""
    mhz, watts, reasons = [], [], set()
    try:
        rows = open(path).read().splitlines()[1:]
    except OSError:
        return {"n": 0}
    for row in rows:
        c = [x.strip() for x in row.split(",")]
        if len(c) < 6:
            continue
        try:
            m, w = float(c[1].split()[0]), float(c[2].split()[0])
        except (ValueError, IndexError):
            continue  # a row counts only with both readings
        mhz.append(m)
        watts.append(w)
        reasons.add(c[5])
    if not mhz:
        return {"n": 0}
    return {
        "n": len(mhz),
        "sm_mhz_mean": round(sum(mhz) / len(mhz), 1),
        "sm_mhz_min": min(mhz),
        "sm_mhz_max": max(mhz),
        "power_w_mean": round(sum(watts) / len(watts), 1),
        "throttle_reasons": sorted(reasons),
    }


def tests_result(rc: int, lines: list[str]) -> dict:
    """The tests part from pytest's exit code and its -q -rfEs output: ok
    needs rc 0, " passed" in the last line with no failure or error counted
    there, and no skip in the file whose CUDA test must run on this card."""
    last = lines[-1] if lines else ""
    skipped = [x for x in lines if x.startswith("SKIPPED")]
    cuda_skipped = any(CUDA_TEST in x for x in skipped)
    passed = (
        rc == 0 and " passed" in last and not re.search(r"\d+ (failed|error)", last)
    )
    return {
        "rc": rc,
        "ok": passed and not cuda_skipped,
        "cuda_skipped": cuda_skipped,
        "last": last[:200],
        "failed": [x[:200] for x in lines if x.startswith(("FAILED", "ERROR"))][:8],
        "skipped": [x[:200] for x in skipped][:8],
    }


def _d(x) -> dict:
    return x if isinstance(x, dict) else {}


def _median(x):
    v = _d(x).get("median")
    return round(v, 4) if isinstance(v, (int, float)) else None


def costs_result(d: dict) -> dict:
    """The costs file, compactly: each cell's median, the table's state and
    any cell's error; nothing here raises on a missing or broken file."""
    env = _d(d.get("environment"))
    return {
        "git": env.get("git"),
        "git_dirty": env.get("git_dirty"),
        "plain_step_ms": _median(d.get("plain_step_ms")),
        "plain_step_table_ms": _median(d.get("plain_step_table_ms")),
        "verify_table_ms": {
            n: _median(v) for n, v in _d(d.get("verify_table_ms")).items()
        },
        "head_step_ms": _median(d.get("head_step_ms")),
        "plain_step_table_again_ms": _median(d.get("plain_step_table_again_ms")),
        "gemv": d.get("gemv"),
        "head_gemv": d.get("head_gemv"),
        "errors": {k: v for k, v in d.items() if k.endswith("_error")},
        **({"missing": d.get("error")} if "missing" in d else {}),
    }


def costs_ok(d: dict) -> bool:
    """Every cell the score reads has a median."""
    verify = _d(d.get("verify_table_ms"))
    return (
        all(_median(d.get(c)) is not None for c in COST_CELLS if c != "verify_table_ms")
        and len(verify) >= 7
        and all(_median(v) is not None for v in verify.values())
    )


def check_result(d: dict) -> dict:
    """The check's result file, compactly: the data's counts, the training
    curve, and tokens a round by group and draft length."""
    env, data, train = _d(d.get("environment")), _d(d.get("data")), _d(d.get("train"))
    log = train.get("log") if isinstance(train.get("log"), list) else []
    return {
        "git": env.get("git"),
        "git_dirty": env.get("git_dirty"),
        "train_sequences": data.get("train_sequences"),
        "train_positions": data.get("train_positions"),
        "train_near_scored": data.get("train_near_scored"),
        "tf_agreement": data.get("teacher_forced_agreement"),
        "tf_agreement_scored": data.get("teacher_forced_agreement_scored"),
        "data_s": data.get("seconds"),
        "steps": train.get("steps"),
        "epochs": train.get("epochs"),
        "train_s": train.get("seconds"),
        "last": {k: _d(log[-1]).get(k) for k in ("loss", "reg", "ce", "top1")}
        if log
        else None,
        "curve": [
            [_d(c).get("step"), _d(c).get("s"), _d(c).get("tokens_per_round")]
            for c in (
                train.get("curve") if isinstance(train.get("curve"), list) else []
            )
        ],
        "tokens_per_round": {
            g: {
                k: round(_d(x).get("tokens_per_round"), 3)
                for k, x in _d(v).items()
                if isinstance(_d(x).get("tokens_per_round"), (int, float))
            }
            for g, v in _d(d.get("replay")).items()
        },
        **({"missing": d.get("error")} if "missing" in d else {}),
    }


def run_costs() -> tuple[int, dict]:
    t = time.time()
    d = f"{OUT}/check"
    os.makedirs(d, exist_ok=True)
    watch = None
    try:
        with open(f"{d}/gpu_samples.csv", "w") as f:
            watch = subprocess.Popen(
                GPU_QUERY.split(), stdout=f, stderr=subprocess.DEVNULL
            )
    except OSError as ex:
        print(f"no GPU sampler: {ex!r}", flush=True)
    try:
        rc = sh(
            f"{CHECK} --part costs --reps 30 --out {d}",
            CAPS_S["costs"],
            log=f"{OUT}/costs.log",
        )
    finally:
        if watch is not None:
            watch.terminate()
            watch.wait()
    costs = load(f"{d}/costs.json")
    emit(
        "costs",
        {
            "rc": rc,
            "ok": costs_ok(costs),
            "minutes": minutes(),
            "part_minutes": minutes(t),
            **costs_result(costs),
            "gpu_samples": gpu_samples(f"{d}/gpu_samples.csv"),
        },
    )
    return rc, costs


def run_check(name: str, args: str, sub: str) -> int:
    t = time.time()
    rc = sh(
        f"{CHECK} {args} --data-cache {DATA_CACHE} --out {OUT}/{sub}",
        CAPS_S[name],
        log=f"{OUT}/{name}.log",
    )
    emit(
        name,
        {
            "rc": rc,
            "minutes": minutes(),
            "part_minutes": minutes(t),
            **check_result(load(f"{OUT}/{sub}/result.json")),
        },
    )
    return rc


def main() -> int:
    if not re.fullmatch(r"[0-9a-f]{40}", SHA):
        raise SystemExit(f"SHA must be a full 40-hex commit, got {SHA!r}")
    os.makedirs(OUT, exist_ok=True)
    for k in sorted(os.environ):
        if k.startswith(("UV_", "NANOSERVE_")) or k in UNSET:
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
            "nproc": out("nproc", cwd="/"),
            "minutes": minutes(),
        },
    )
    if any(rc.values()):
        raise SystemExit(f"setup failed: {rc}")

    def stop(rcs: dict, why: str):
        emit("summary", {"sha": SHA, "rc": rcs, "stopped": why, "minutes": minutes()})
        raise SystemExit(why)

    # ------------------------------------------------------------ tests
    t = time.time()
    log = f"{OUT}/tests.log"
    r = sh(TESTS, CAPS_S["tests"], log=log)
    try:
        lines = open(log).read().splitlines()
    except OSError:
        lines = []
    res = tests_result(r, lines)
    emit("tests", {**res, "minutes": minutes(), "part_minutes": minutes(t)})
    rcs: dict = {"tests": r}
    if not res["ok"]:
        stop(rcs, "the tests did not pass")

    # ------------------------------------------------------------ the parts
    rcs["costs"], costs = run_costs()
    if rcs["costs"] != 0 or not costs_ok(costs):
        stop(rcs, "a cost cell the score reads is missing")
    rcs["dry"] = run_check("dry", DRY_ARGS, "dry")
    if rcs["dry"] != 0:
        stop(rcs, "the dry check failed")
    rcs["check"] = run_check("check", f"{CHECK_ARGS} --save-head {HEAD}", "check")
    emit("summary", {"sha": SHA, "rc": rcs, "minutes": minutes()})
    print(f"\nALL DONE in {minutes()} min; bundle at {BUNDLE}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
