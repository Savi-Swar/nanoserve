# nanoserve: the vLLM comparisons again, with vLLM decoding plain greedy.
#
# bench.compare used to start vLLM without --generation-config vllm, so on
# Qwen2.5-1.5B-Instruct it decoded with the repetition penalty of 1.1 from the
# model's generation_config.json (nanoserve PR 24). Every "vs vLLM" row on that
# model was measured that way. This session measures them again with the flag,
# and measures what the penalty cost vLLM (vllm against vllm_genconfig, the old
# launch, in one session).
#
# Runs on a free T4, on Colab (paste into ONE code cell, runtime T4 GPU) or as
# a Kaggle script kernel. No secrets, no Drive. Every result file lands in OUT
# and in one tar.gz that is rewritten after each part, so a session that dies
# keeps what it finished:
#   Kaggle: /kaggle/working/out and /kaggle/working/nanoserve_vllm_plain_t4.tar.gz
#   Colab:  /content/out and /content/nanoserve_vllm_plain_t4.tar.gz (a browser
#           download is offered at the end; the raw per-request JSON is in it)
# Each part also prints its markdown table, then a compact JSON summary
# (per-server tok/s, TTFT, TPOT, errors; same-text counts per server pair)
# between ===RESULT <name>=== and ===END===, split into pieces of at most 900
# characters (===RESULT <name> 1/2=== ...) when longer. Per-request data is
# only in OUT and the bundle.
#
# Parts, in the order they run (first orders of all three before any second
# order), each with its own cap:
#   setup            clone, pinned deps, vLLM 0.34.0 in its own venv      (cap 20 min)
#   smoke            vLLM starts with --generation-config vllm, c 1, 1 run (cap 8 min)
#                    if it does not, the server log tail is printed and the
#                    session stops: nothing else here means anything
#   short_*          short prompts, c 1/8/32, 3 runs:
#                    vllm, vllm_genconfig (penalty on), nanoserve          (cap 26 min per order)
#   shared_*         shared-prefix, c 8/32, 3 runs:
#                    vllm, nanoserve, nanoserve_prefix                     (cap 22 min per order)
#   parity_*         grounded-edit, c 1/4, 6 runs, 32 requests:
#                    vllm_ngram, nanoserve_spec (spec_graph, earliest2-6)  (cap 26 min per order)
# Expected about 2 h; 2.7 h if every part hits its cap.
import json
import os
import subprocess
import sys
import tarfile
import time

# The commit must contain bench.compare's vllm_genconfig server (nanoserve PR 24). Set it to the
# merge commit of that PR before the session.
SHA = "6ce671738fd5297a247f2dac50e14238ed0ee4cf"  # main after PRs 24, 27, 29
PARTS = os.environ.get(
    "NANOSERVE_PARTS", "smoke,short,shared,parity,short2,shared2,parity2"
).split(",")
REPO = "/tmp/nanoserve"
VLLM = "/tmp/venv-vllm"
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
ROOT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "/content"
OUT = f"{ROOT}/out"
BUNDLE = f"{ROOT}/nanoserve_vllm_plain_t4.tar.gz"
T0 = time.time()
assert len(SHA) == 40, "set SHA to the merged commit first"


def minutes():
    return round((time.time() - T0) / 60, 1)


def sh(cmd, cap_s=None, cwd=REPO, env=None):
    """Run a shell command in its own session; on timeout kill the whole
    group (servers included). Returns the exit code (124 on timeout)."""
    print(f"\n$ {cmd}  [{minutes()} min]", flush=True)
    e = dict(os.environ, **(env or {}))
    p = subprocess.Popen(cmd, shell=True, cwd=cwd, env=e, start_new_session=True)
    try:
        return p.wait(timeout=cap_s)
    except subprocess.TimeoutExpired:
        print(f"TIMEOUT after {cap_s} s: {cmd}", flush=True)
        os.killpg(p.pid, 9)
        p.wait()
        return 124


def cleanup():
    # anything a capped part left behind holds the GPU
    subprocess.run(
        "pkill -9 -f 'vllm.entrypoints|serve.py|bench.compare' || true", shell=True
    )
    time.sleep(3)


def load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception as ex:  # noqa: BLE001
        return {"missing": path, "error": repr(ex)}


def short(name):
    return name.replace("vllm/cuda", "vllm").replace("nanoserve/", "ns/")


def compact(d):
    """What a RESULT block carries (the full JSON is in OUT and the bundle):
    per server and concurrency, tok/s mean [min, max] over runs, mean TTFT
    p50 and TPOT p50, errors; and per pair of servers at one concurrency,
    on how many prompts both gave one text and the same one."""
    rows, texts = [], {}
    for c in d.get("cells", []):
        runs = c.get("runs", [])
        if not runs:
            continue
        tps = [r["tokens_per_s"] for r in runs]
        rows.append(
            [
                short(c["server"]),
                c["concurrency"],
                round(sum(tps) / len(tps), 1),
                round(min(tps), 1),
                round(max(tps), 1),
                round(sum(r["ttft_p50_ms"] for r in runs) / len(runs)),
                round(sum(r["tpot_p50_ms"] for r in runs) / len(runs), 1),
                sum(r["errors"] for r in runs),
            ]
        )
        by = texts.setdefault(c["concurrency"], {}).setdefault(short(c["server"]), {})
        for r in runs:
            for smp in r.get("samples", []):
                if not smp.get("error"):
                    by.setdefault(smp["prompt_id"], set()).add(smp.get("text_sha"))
    same = {}
    for conc, servers in texts.items():
        names = sorted(servers)
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                pa, pb = servers[a], servers[b]
                both = set(pa) & set(pb)
                eq = sum(len(pa[k]) == 1 and pa[k] == pb[k] for k in both)
                same[f"{a}={b}@c{conc}"] = f"{eq}/{len(both)}"
    return {
        "cols": "server,c,tok_s_mean,min,max,ttft_p50_ms,tpot_p50_ms,errors",
        "rows": rows,
        "same_text": same,
    }


def bundle():
    with tarfile.open(BUNDLE + ".tmp", "w:gz") as t:
        t.add(OUT, arcname="out")
    os.replace(BUNDLE + ".tmp", BUNDLE)
    print(f"bundle {BUNDLE}: {os.path.getsize(BUNDLE) / 1024:.0f} KB", flush=True)


def emit(name, obj):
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


def compare(name, servers, extra, cap_s, env=None):
    """One bench.compare session; its JSON, table and server logs go to OUT."""
    out = f"{OUT}/{name}.json"
    rc = sh(
        f".venv/bin/python -m bench.compare --servers {servers} "
        f"--vllm-python {VLLM}/bin/python --engine paged_fused_graph_compiled "
        f"--device cuda --model {MODEL} --warmup 8 --wait-quiet 60 --max-swap-gb 0 "
        f"{extra} --out {out} --md {out[:-5]}.md",
        cap_s,
        env=env,
    )
    cleanup()
    sh(f"mkdir -p {OUT}/logs/{name} && cp -r results/compare_logs/. {OUT}/logs/{name}/")
    if os.path.exists(out[:-5] + ".md"):
        with open(out[:-5] + ".md") as f:
            print(f.read(), flush=True)  # the full table, in the log
    emit(name, {"rc": rc, "minutes": minutes(), **compact(load(out))})
    return rc


# ---------------------------------------------------------------- setup
os.makedirs(OUT, exist_ok=True)
os.environ.pop("VIRTUAL_ENV", None)
for k in [k for k in os.environ if k.startswith("UV_") or k == "PIP_TARGET"]:
    os.environ.pop(k)
sh("nvidia-smi", cwd="/")
sh(
    f"rm -rf {REPO} && git clone -q https://github.com/Savi-Swar/nanoserve.git {REPO}",
    cwd="/",
)
sh(f"git checkout -q {SHA} && git log --oneline -1", 60)
sh(f"{sys.executable} -m pip install -q uv", 300, cwd="/")
rc_sync = sh("uv sync -q --python 3.12", 900)
rc_vllm = sh(
    f"uv venv -q --python 3.12 {VLLM} && "
    f"uv pip install -q --python {VLLM}/bin/python vllm==0.34.0",
    900,
    cwd="/",
)
ver = subprocess.run(
    f'{REPO}/.venv/bin/python -c "import torch,transformers;print(torch.__version__,'
    f'transformers.__version__,torch.cuda.get_device_name(0))"; '
    f'{VLLM}/bin/python -c "import vllm,torch;print(vllm.__version__,torch.__version__)"; '
    f"git -C {REPO} rev-parse HEAD; git -C {REPO} status --short | wc -l; nproc; "
    "free -g | head -2",
    shell=True,
    capture_output=True,
    text=True,
)
emit(
    "setup",
    {
        "sha": SHA,
        "rc_sync": rc_sync,
        "rc_vllm": rc_vllm,
        "versions": ver.stdout.strip().splitlines(),
        "stderr_tail": [x[:160] for x in ver.stderr.strip().splitlines()[-3:]],
        "minutes": minutes(),
    },
)
if rc_sync or rc_vllm:
    raise SystemExit("setup failed")

# ---------------------------------------------------------------- smoke
# Does vLLM 0.34.0 start with --generation-config vllm, and does it then give
# nanoserve's text? One run, concurrency 1, both servers.
if "smoke" in PARTS:
    rc = compare(
        "smoke",
        "vllm nanoserve",
        "--workload short --concurrency 1 --runs 1",
        480,
    )
    d = load(f"{OUT}/smoke.json")
    started = any(
        c.get("server") == "vllm/cuda" and c.get("runs") for c in d.get("cells", [])
    )
    if not started:
        sh(f"tail -n 60 {OUT}/logs/smoke/* | cut -c1-400")
        emit("smoke_failed", {"rc": rc, "minutes": minutes()})
        raise SystemExit("vLLM did not serve with --generation-config vllm")

SHORT = "--workload short --concurrency 1 8 32 --runs 3"
SHARED = "--workload shared-prefix --concurrency 8 32 --runs 3"
PARITY = (
    "--workload grounded-edit --concurrency 1 4 --runs 6 --requests 32 "
    "--max-tokens 256 --spec-engine spec_graph --spec-lookup earliest2-6"
)
PREFILL = {"NANOSERVE_GRAPH_PREFILL": "1"}  # as in the PR 22 sessions
SESSIONS = {
    "short": ("short_vllm_first", "vllm vllm_genconfig nanoserve", SHORT, 1560, None),
    "shared": (
        "shared_vllm_first",
        "vllm nanoserve nanoserve_prefix",
        SHARED,
        1320,
        PREFILL,
    ),
    "parity": ("parity_vllm_first", "vllm_ngram nanoserve_spec", PARITY, 1560, None),
    "short2": (
        "short_nanoserve_first",
        "nanoserve vllm_genconfig vllm",
        SHORT,
        1560,
        None,
    ),
    "shared2": (
        "shared_nanoserve_first",
        "nanoserve_prefix nanoserve vllm",
        SHARED,
        1320,
        PREFILL,
    ),
    "parity2": (
        "parity_nanoserve_first",
        "nanoserve_spec vllm_ngram",
        PARITY,
        1560,
        None,
    ),
}
done = {}
for part in PARTS:
    if part in SESSIONS:
        name, servers, extra, cap, env = SESSIONS[part]
        done[name] = compare(name, servers, extra, cap, env)

emit("summary", {"sha": SHA, "parts": PARTS, "rc": done, "minutes": minutes()})
print(f"\nALL DONE in {minutes()} min; bundle at {BUNDLE}", flush=True)
try:  # Colab: offer the bundle as a browser download
    from google.colab import files  # type: ignore

    files.download(BUNDLE)
except Exception as ex:  # noqa: BLE001
    print(f"(no Colab download: {type(ex).__name__})", flush=True)
