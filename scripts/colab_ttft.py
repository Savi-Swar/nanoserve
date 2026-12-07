"""TTFT on a Colab T4: the Kaggle kernel's settings, run from a notebook.

Kaggle's GPU queue did not start the nanoserve-ttft kernel, so the TTFT
comparison runs on Colab's free T4. The notebook downloads
scripts/kaggle_vllm_compare.py at SCRIPT_SHA and runs its ttftmin phase
with the kernel's settings: nanoserve at the fix fad1652 against vLLM
n-gram with its prefix cache off, in both orders, on the 32 grounded-edit
prompts after 8 warmup prompts, 3 runs per cell, then bench.ttft_split at
the fix. The analysis discards each server's first run and scores the
result against the prediction b7a08cf (results/ttft_prediction_t4.md).

notebooks/colab_ttft_t4.ipynb is built from the block between the notebook
markers below, so the code that runs on Colab is the code the tests cover.
The notebook stops unless the GPU is a Tesla T4, kills the whole run 50
minutes after that check, and downloads one bundle JSON. `unpack` turns the
bundle into platform-labelled files under results/.

    python scripts/colab_ttft.py notebook          # rebuild the notebook
    python scripts/colab_ttft.py unpack BUNDLE     # bundle -> results/
"""

from __future__ import annotations

# --- notebook begin ---
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.request

FIX_SHA = "fad1652a4ecc71aaa283617c090d35aec34b3dc3"
BASE_SHA = "09cb0bb8c731a92f76ff9637e7f1bc6eb5f3e0a0"
PREDICTION_SHA = "b7a08cf817cdc4ac4f166a1a049678ced87f6015"
# the script commit that adds the ttftmin phase; the code it measures is FIX_SHA
SCRIPT_SHA = "30261758dd73cfa60c1477713dff83f71e340b83"
SCRIPT_URL = (
    "https://raw.githubusercontent.com/Savi-Swar/nanoserve/"
    f"{SCRIPT_SHA}/scripts/kaggle_vllm_compare.py"
)
# the Kaggle kernel's settings (saviturswarup1/nanoserve-ttft) with the
# ttftmin phase: the fix against vLLM n-gram with its prefix cache off
KERNEL_ENV = {
    "NANOSERVE_SHA": FIX_SHA,
    "NANOSERVE_BASE_SHA": BASE_SHA,
    "NANOSERVE_PHASES": "ttftmin",
    "NANOSERVE_ENGINE": "paged_fused_graph_compiled",
    "NANOSERVE_SPEC_ENGINE": "spec_graph",
    "NANOSERVE_MODEL": "Qwen/Qwen2.5-1.5B-Instruct",
}
OUT = "/kaggle/working/out"  # where the script writes; fixed in the script
WORK = "/content/ttft"
BUDGET_S = 50 * 60  # from the GPU check to the kill; packing takes seconds
BUNDLE_KIND = "nanoserve-ttft-bundle"


def gpu_check() -> dict:
    """The GPU's name, driver and CUDA version; raises unless every GPU is a
    Tesla T4, since the comparison must stay on the Kaggle kernel's GPU."""
    try:
        q = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        rows = (
            [r.split(", ") for r in q.stdout.strip().splitlines()]
            if q.returncode == 0
            else []
        )
    except (OSError, subprocess.TimeoutExpired):
        rows = []
    names = [r[0].strip() for r in rows]
    if not names or any(n != "Tesla T4" for n in names):
        raise RuntimeError(
            f"STOP: this runtime's GPU is {names or 'none'}, not a Tesla T4. "
            "The TTFT comparison must run on a T4. Use Runtime > Change runtime "
            "type > T4 GPU, then Runtime > Run all again. If Colab gives no T4, "
            "try later; do not run on another GPU."
        )
    full = subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout
    cuda = re.search(r"CUDA Version:\s*([\d.]+)", full)
    return {
        "gpus": names,
        "driver": rows[0][1].strip(),
        "memory_total": rows[0][2].strip(),
        "driver_cuda": cuda.group(1) if cuda else None,
        "nvidia_smi": full,
    }


def _tee(stream, log) -> None:
    for line in iter(stream.readline, b""):
        sys.stdout.write(line.decode(errors="replace"))
        sys.stdout.flush()
        log.write(line)
        log.flush()


def _kill_group(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def run_watchdog(cmd: list[str], env: dict, deadline: float, log_path: str) -> dict:
    """Run cmd in its own session, echoing and logging its output, and kill
    the whole session (servers and vLLM workers included) at deadline, an
    absolute time.time(). Also kills it on a normal exit (stragglers) and on
    an interrupt."""
    start = time.time()
    timed_out = False
    with open(log_path, "ab") as log:
        p = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        t = threading.Thread(target=_tee, args=(p.stdout, log), daemon=True)
        t.start()
        try:
            rc = p.wait(timeout=max(1.0, deadline - time.time()))
        except subprocess.TimeoutExpired:
            timed_out = True
            print(
                f"\nWATCHDOG: the deadline passed, killing the run (pid {p.pid})",
                flush=True,
            )
            _kill_group(p.pid)
            rc = p.wait()
        except BaseException:
            _kill_group(p.pid)
            raise
        _kill_group(p.pid)
        t.join(timeout=10)
    return {
        "cmd": cmd,
        "returncode": rc,
        "timed_out": timed_out,
        "elapsed_s": round(time.time() - start, 1),
    }


def run_ttft(t0: float, budget_s: float = BUDGET_S) -> dict:
    """Download the Kaggle script at SCRIPT_SHA and run its ttftmin phase
    until t0 + budget_s. Never raises on a failed run: the pack cell still
    packs what exists."""
    os.makedirs(WORK, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    res: dict = {"t0": t0, "budget_s": budget_s, "script_url": SCRIPT_URL}
    try:
        with urllib.request.urlopen(SCRIPT_URL, timeout=60) as r:
            src = r.read()
        if b"def ttftmin_phase" not in src:
            raise RuntimeError("the downloaded script has no ttftmin phase")
        script = os.path.join(WORK, "kaggle_vllm_compare.py")
        with open(script, "wb") as f:
            f.write(src)
        res["script_sha256"] = hashlib.sha256(src).hexdigest()
        env = dict(os.environ, PYTHONUNBUFFERED="1", **KERNEL_ENV)
        res.update(
            run_watchdog(
                [sys.executable, script],
                env,
                t0 + budget_s,
                os.path.join(WORK, "run.log"),
            )
        )
    except Exception as e:  # noqa: BLE001 - recorded, the pack cell still runs
        res["error"] = f"{type(e).__name__}: {e}"
        print(f"run failed: {res['error']}", flush=True)
    res["finished_s_after_t0"] = round(time.time() - t0, 1)
    return res


def versions(repo: str = "/tmp/nanoserve", vllm_venv: str = "/tmp/venv-vllm") -> dict:
    """Python, torch, torch's CUDA and vLLM in each venv the script built."""
    code = (
        "import json, sys, torch\n"
        "d = {'python': sys.version.split()[0], 'torch': torch.__version__, "
        "'torch_cuda': torch.version.cuda}\n"
        "try:\n    import vllm\n    d['vllm'] = vllm.__version__\n"
        "except ImportError:\n    pass\n"
        "print(json.dumps(d))"
    )
    out = {"notebook_python": sys.version.split()[0]}
    for name, py in (
        ("nanoserve_venv", f"{repo}/.venv/bin/python"),
        ("vllm_venv", f"{vllm_venv}/bin/python"),
    ):
        try:
            r = subprocess.run(
                [py, "-c", code], capture_output=True, text=True, timeout=300
            )
            out[name] = json.loads(r.stdout.strip().splitlines()[-1])
        except Exception as e:  # noqa: BLE001 - a missing venv is recorded, not fatal
            out[name] = {"error": f"{type(e).__name__}: {e}"}
    return out


def pack_bundle(
    gpu: dict,
    run: dict,
    out_dir: str = OUT,
    dest_dir: str = WORK,
    log_path: str | None = None,
    vers: dict | None = None,
) -> str:
    """One JSON with every result file's text, the GPU, the versions, the
    protocol and the run's log tail. Returns its path."""
    files = {}
    for name in sorted(os.listdir(out_dir)) if os.path.isdir(out_dir) else []:
        path = os.path.join(out_dir, name)
        if os.path.isfile(path) and name.endswith((".json", ".md")):
            with open(path, encoding="utf-8") as f:
                files[name] = f.read()
    log_path = log_path or os.path.join(WORK, "run.log")
    tail = ""
    if os.path.exists(log_path):
        with open(log_path, encoding="utf-8", errors="replace") as f:
            tail = "".join(f.readlines()[-5000:])
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    bundle = {
        "kind": BUNDLE_KIND,
        "version": 1,
        "platform": "colab",
        "created_utc": stamp,
        "gpu": gpu,
        "versions": versions() if vers is None else vers,
        "protocol": {
            **KERNEL_ENV,
            "prediction_sha": PREDICTION_SHA,
            "script_sha": SCRIPT_SHA,
            "note": "Kaggle kernel nanoserve-ttft's settings, ttftmin phase; the "
            "first run of each server is discarded in the analysis",
        },
        "run": run,
        "files": files,
        "log_tail": tail,
    }
    path = os.path.join(dest_dir, f"nanoserve_ttft_colab_t4_{stamp}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(bundle, f, indent=1)
    print(f"packed {len(files)} result files into {path}: {sorted(files)}")
    return path


# --- notebook end ---

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOTEBOOK = os.path.join(ROOT, "notebooks", "colab_ttft_t4.ipynb")
# the files the ttft phases write, and the platform-labelled names they get
_NAME = re.compile(
    r"^(ttft_split_t4|ttft_t4)_(fix|base|vllm_first|base_1|base_2|nanoserve_first"
    r"|nopc_vllm_first|nopc_nanoserve_first)\.(json|md)$"
)


def unpacked_name(name: str) -> str | None:
    """ttft_t4_base_1.json -> ttft_t4_colab_base_1.json; None for any name
    the ttft phases do not write (the bundle is a downloaded file)."""
    m = _NAME.match(name)
    if not m:
        return None
    stem, part, ext = m.groups()
    if (stem == "ttft_split_t4") != (part in ("fix", "base")):
        return None
    return f"{stem}_colab_{part}.{ext}"


def unpack(bundle_path: str, results_dir: str, force: bool = False) -> dict:
    """Write the bundle's result files under results_dir with the platform in
    their names, plus ttft_t4_colab_env.json (GPU, versions, protocol, run)
    and ttft_t4_colab_log.txt. Refuses a bundle from anything but a T4 and
    any overwrite unless force."""
    with open(bundle_path, encoding="utf-8") as f:
        b = json.load(f)
    if b.get("kind") != BUNDLE_KIND or b.get("version") != 1:
        raise ValueError(f"{bundle_path} is not a v1 {BUNDLE_KIND}")
    if b.get("platform") != "colab":
        raise ValueError(f"platform is {b.get('platform')!r}, expected 'colab'")
    gpus = b.get("gpu", {}).get("gpus") or []
    if not gpus or any(g != "Tesla T4" for g in gpus):
        raise ValueError(f"GPU is {gpus}, not a Tesla T4")
    if b.get("protocol", {}).get("NANOSERVE_SHA") != FIX_SHA:
        raise ValueError("the bundle ran another commit than the fix")
    plan, skipped = {}, []
    for name, text in sorted(b["files"].items()):
        dest = unpacked_name(name)
        if dest is None:
            skipped.append(name)
        else:
            plan[dest] = text
    env = {k: v for k, v in b.items() if k not in ("files", "log_tail")}
    env["files"] = {unpacked_name(n) or n: n for n in sorted(b["files"])}
    plan["ttft_t4_colab_env.json"] = json.dumps(env, indent=1) + "\n"
    plan["ttft_t4_colab_log.txt"] = b.get("log_tail", "")
    clash = [n for n in plan if os.path.exists(os.path.join(results_dir, n))]
    if clash and not force:
        raise FileExistsError(f"would overwrite {clash}; pass --force")
    for name, text in plan.items():
        with open(os.path.join(results_dir, name), "w", encoding="utf-8") as f:
            f.write(text)
    return {"written": sorted(plan), "skipped": skipped}


def _block() -> str:
    with open(os.path.abspath(__file__), encoding="utf-8") as f:
        src = f.read()
    start = src.index("# --- notebook begin ---\n") + len("# --- notebook begin ---\n")
    return src[start : src.index("# --- notebook end ---")].strip() + "\n"


def _cell(kind: str, text: str) -> dict:
    if kind == "code":
        text = text.rstrip("\n")  # ruff's notebook format: no trailing newline
    lines = text.splitlines(keepends=True)
    cell = {"cell_type": kind, "metadata": {}, "source": lines}
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    return cell


INTRO = """\
# nanoserve: time to first token on a T4 (Colab)

The Kaggle kernel `nanoserve-ttft`'s settings on Colab's free T4. It
measures time to first token of nanoserve with the admit fix (commit
`fad1652`) against vLLM with n-gram speculation and its prefix cache off, so
neither server answers a prompt from a cache. The prediction it is scored
against was committed first (`b7a08cf`, `results/ttft_prediction_t4.md`).

**To run:**

1. Open this notebook in Colab.
2. Runtime > Change runtime type > **T4 GPU** > Save.
3. Runtime > **Run all**. The first cell stops the run unless the GPU is a
   Tesla T4. The run is killed 50 minutes after that check at the latest.
4. The last cell downloads `nanoserve_ttft_colab_t4_<time>.json`. Keep it in
   Downloads. Then Runtime > Disconnect and delete runtime.

No token or secret is needed: the model (Qwen2.5-1.5B-Instruct) is not gated
and the repository is public.
"""


def build_notebook() -> dict:
    cells = [
        _cell("markdown", INTRO),
        _cell(
            "code",
            "# 1. Stop unless the GPU is a Tesla T4; record the GPU, driver and CUDA.\n"
            + _block()
            + "\n\nT0 = time.time()\nGPU = gpu_check()\n"
            'print(GPU["nvidia_smi"])\n'
            'print("OK:", GPU["gpus"], "driver", GPU["driver"], "CUDA", GPU["driver_cuda"])\n',
        ),
        _cell(
            "code",
            "# 2. The ttftmin phase (about 35 min), killed 50 minutes after the GPU check.\n"
            "RUN = run_ttft(T0)\n"
            'print({k: v for k, v in RUN.items() if k != "cmd"})\n',
        ),
        _cell(
            "code",
            "# 3. One results JSON (results, GPU, versions, log), downloaded.\n"
            "from google.colab import files\n\n"
            "BUNDLE = pack_bundle(GPU, RUN)\n"
            "files.download(BUNDLE)\n",
        ),
    ]
    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }


def notebook_text() -> str:
    return json.dumps(build_notebook(), indent=1, ensure_ascii=False) + "\n"


def main(argv=None) -> int:
    import argparse

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("notebook", help=f"rebuild {os.path.relpath(NOTEBOOK, ROOT)}")
    u = sub.add_parser("unpack", help="bundle JSON -> results/*colab*")
    u.add_argument("bundle")
    u.add_argument("--results", default=os.path.join(ROOT, "results"))
    u.add_argument("--force", action="store_true")
    a = p.parse_args(argv)
    if a.cmd == "notebook":
        os.makedirs(os.path.dirname(NOTEBOOK), exist_ok=True)
        with open(NOTEBOOK, "w", encoding="utf-8") as f:
            f.write(notebook_text())
        print(f"wrote {NOTEBOOK}")
    else:
        print(json.dumps(unpack(a.bundle, a.results, a.force), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
