"""Kaggle GPU kernel (T4, internet on): does stopping the compiled layers'
per-layer recompiles change the speculative path's speed
(docs/compile_recompiles_t4.md)?

Clones nanoserve twice, at BASE (main before the fix) and at SHA (the fix),
syncs the pinned deps in each, then runs, in order and each under its own
cap:

    tests     on the fix: tests/test_compiled_layers.py and
              tests/test_spec_draft_graph.py; if any fails, or the CUDA
              test is skipped, the session stops                (cap 10 min)
    main1     on BASE: scripts/spec_draft_profile.py with PR 91's compiled
              setting (--draft-graph --verify-graph --plain-graph
              --merge-catchup --pair-graphed --draft-compile --verify-compile
              --plain-compile), 3 served runs, fixed length 6   (cap 15 min)
    fix1      the same on SHA                                   (cap 15 min)
    fix2      the same on SHA                                   (cap 15 min)
    main2     the same on BASE                                  (cap 15 min)

main1 then fix1 is the main-first order, fix2 then main2 the fix-first
order, and main1 against main2 (fix1 against fix2) is the same code twice.
Each part also counts the lines in its log where dynamo hit its recompile
limit. Each profile part writes to OUT/<part>/, is followed by
bench/spec_draft_profile_summary.py on that directory, and has the GPU's
clock, power and throttle reasons sampled every 0.5 s beside it
(OUT/<part>/gpu_samples.csv). A part that fails does not stop the ones after
it.

Every file lands in OUT, and OUT is bundled into a tar.gz rewritten after
each part. Each part prints a compact JSON between ===RESULT <name>=== and
===END=== (in pieces of at most 900 characters when longer). The SHA
placeholders are replaced at push time:

    NANOSERVE_SHA=<fix> NANOSERVE_BASE=<main> python scripts/kaggle_recompiles.py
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
BASE = os.environ.get("NANOSERVE_BASE", "__BASE__")
REPOS = {"main": "/tmp/ns_main", "fix": "/tmp/ns_fix"}
REPO = REPOS["fix"]
OUT = "/kaggle/working/out"
BUNDLE = "/kaggle/working/nanoserve_recompiles_t4.tar.gz"
T0 = time.time()

TESTS = (
    ".venv/bin/python -m pytest -q -rs tests/test_compiled_layers.py "
    "tests/test_spec_draft_graph.py"
)
CUDA_TEST = "test_spec_draft_graph"  # its CUDA test must run here
PROFILE_ARGS = (
    "--device cuda --target Qwen/Qwen2.5-1.5B-Instruct "
    "--draft Qwen/Qwen2.5-0.5B-Instruct --max-tokens 128 --k 6 --reps 30"
)
GRAPHED = "--draft-graph --verify-graph --plain-graph --merge-catchup --pair-graphed"
COMPILED = "--draft-compile --verify-compile --plain-compile"
SETTING = f"{GRAPHED} {COMPILED} --runs 3 --fixed 6"
# in the session's order: part -> which clone
PARTS = {"main1": "main", "fix1": "fix", "fix2": "fix", "main2": "main"}
GPU_QUERY = (
    "nvidia-smi -i 0 --query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,"
    "utilization.gpu,clocks_throttle_reasons.active --format=csv -lms 500"
)
CAPS_S = {
    "tests": 600,
    "main1": 900,
    "fix1": 900,
    "fix2": 900,
    "main2": 900,
    "summary": 300,
}
LIMIT_LINE = "hit config.recompile_limit"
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


def part_cmd(part: str) -> str:
    return (
        f".venv/bin/python scripts/spec_draft_profile.py {PROFILE_ARGS} "
        f"{SETTING} --out {OUT}/{part}"
    )


def summary_cmd(part: str) -> str:
    return (
        f".venv/bin/python -m bench.spec_draft_profile_summary {OUT}/{part} "
        f"--out {OUT}/{part}/summary.json"
    )


def limit_hits(log: str) -> int:
    """Lines in a part's log where dynamo hit its recompile limit."""
    try:
        return sum(LIMIT_LINE in x for x in open(log, errors="replace"))
    except OSError:
        return -1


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
    """The tests part from pytest's exit code and its -q -rs output: ok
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


def part_result(d: dict) -> dict:
    """What a part's profile JSON says, compactly; nothing here raises on a
    missing or broken file."""
    env, costs = _d(d.get("environment")), _d(d.get("costs"))
    served, decode, graphed, paired = {}, {}, {}, {}
    for g, v in _d(d.get("groups")).items():
        runs = _d(_d(v).get("served")).get("runs")
        runs = [_d(r) for r in runs] if isinstance(runs, list) else []
        for key, dst in (
            ("speedup", served),
            ("decode_speedup", decode),
            ("vs_graphed_plain", paired),
        ):
            dst[g] = [
                round(r[key], 3) if isinstance(r.get(key), (int, float)) else None
                for r in runs
            ]
        step = _d(_d(v).get("plain_graph")).get("step_s")
        if isinstance(step, (int, float)) and step > 0:
            graphed[g] = round(1 / step, 1)
    return {
        "git": env.get("git"),
        "git_dirty": env.get("git_dirty"),
        "drafter": d.get("drafter"),
        "verifier": d.get("verifier"),
        "verify7_ms": _d(_d(costs.get("verify_ms")).get("7")).get("median"),
        "merged2_ms": _d(costs.get("draft_merged2_ms")).get("median"),
        "draft_step_ms": _d(costs.get("draft_step_ms")).get("median"),
        "eager_draft_step_ms": _d(costs.get("eager_draft_step_ms")).get("median"),
        "served": served,
        "decode": decode,
        "paired": paired,
        **({"graphed_plain_tok_s": graphed} if graphed else {}),
        **({"missing": d.get("error")} if "missing" in d else {}),
    }


def run_part(part: str) -> int:
    """One profile part on its clone, its GPU samples, its summary and its
    count of recompile-limit hits."""
    t = time.time()
    d = f"{OUT}/{part}"
    repo = REPOS[PARTS[part]]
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
        rc = sh(part_cmd(part), CAPS_S[part], cwd=repo, log=f"{OUT}/{part}.log")
    finally:
        if watch is not None:
            watch.terminate()
            watch.wait()
    rc_summary = None
    if os.path.exists(f"{d}/spec_draft_profile.json"):
        rc_summary = sh(
            summary_cmd(part), CAPS_S["summary"], cwd=repo, log=f"{d}/summary.log"
        )
    emit(
        part,
        {
            "rc": rc,
            "rc_summary": rc_summary,
            "clone": PARTS[part],
            "sha": out("git rev-parse HEAD", cwd=repo),
            "recompile_limit_hits": limit_hits(f"{OUT}/{part}.log"),
            "minutes": minutes(),
            "part_minutes": minutes(t),
            **part_result(load(f"{d}/spec_draft_profile.json")),
            "gpu_samples": gpu_samples(f"{d}/gpu_samples.csv"),
        },
    )
    return rc


def main() -> int:
    for name, sha in (("SHA", SHA), ("BASE", BASE)):
        if not re.fullmatch(r"[0-9a-f]{40}", sha):
            raise SystemExit(f"{name} must be a full 40-hex commit, got {sha!r}")
    os.makedirs(OUT, exist_ok=True)
    for k in sorted(os.environ):
        if k.startswith("UV_") or k in UNSET:
            print(f"unset {k}={os.environ.pop(k)}", flush=True)

    # ------------------------------------------------------------ setup
    sh("nvidia-smi", 60, cwd="/", log=f"{OUT}/nvidia-smi.log")
    rc = {"rc_uv": sh(f"{sys.executable} -m pip install -q uv", 300, cwd="/")}
    for clone, sha in (("fix", SHA), ("main", BASE)):
        repo = REPOS[clone]
        rc[f"rc_clone_{clone}"] = sh(
            f"rm -rf {repo} && git clone -q "
            f"https://github.com/Savi-Swar/nanoserve.git {repo}",
            300,
            cwd="/",
        )
        rc[f"rc_checkout_{clone}"] = sh(
            f"git checkout -q {sha} && git log --oneline -1", 60, cwd=repo
        )
        rc[f"rc_sync_{clone}"] = sh("uv sync -q --python 3.12", 900, cwd=repo)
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
            "base": out("git rev-parse HEAD", cwd=REPOS["main"]),
            "base_pinned": BASE,
            "dirty": out("git status --porcelain")
            + out("git status --porcelain", cwd=REPOS["main"]),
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
    res = tests_result(r, lines)
    emit("tests", {**res, "minutes": minutes(), "part_minutes": minutes(t)})
    if not res["ok"]:
        emit("summary", {"sha": SHA, "rc": {"tests": r}, "minutes": minutes()})
        raise SystemExit("the tests did not pass")

    # ------------------------------------------------------------ the parts
    rcs = {"tests": r}
    for part in PARTS:
        try:
            rcs[part] = run_part(part)
        except Exception as ex:  # noqa: BLE001
            print(f"part {part} raised: {ex!r}", flush=True)
            rcs[part] = f"raised: {ex!r}"[:200]
    emit("summary", {"sha": SHA, "base": BASE, "rc": rcs, "minutes": minutes()})
    print(f"\nALL DONE in {minutes()} min; bundle at {BUNDLE}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
