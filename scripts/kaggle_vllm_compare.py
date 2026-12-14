"""Kaggle kernel: nanoserve against vLLM on one T4, and tensor parallel on two.

Pushed as a GPU + internet script kernel (see HANDOFF.md section 1). It
clones this repo at a pinned commit, builds two venvs (nanoserve from
uv.lock; vLLM on its own, since it pins its own torch and transformers),
and runs bench.compare with vLLM as the reference at concurrency 1, 8 and
32 in both server orders. Phase "tp" (the T4 x2 machine has two cards)
checks tensor-parallel greedy agreement (bench.tp_check) and measures one
GPU against two (bench.compare nanoserve vs nanoserve_tp, 3B model).
Phase "prefix" serves the shared-prefix workload with the gather engine
without and with --prefix-cache, vLLM as the reference, both orders.
Phase "fusedpc" does the same with ENGINE (the fused graphed engine), on the
short workload and on shared-prefix.
Phase "gprefill" measures the captured prefill (NANOSERVE_GRAPH_PREFILL):
bench.gprefill_check (token agreement with the eager prefill, admission
time at batch 1/8/32), then served A/Bs against vLLM on the short workload
and, with the prefix cache, on shared-prefix.
Phase "pccheck" runs only bench.gprefill_check --prefix: the prefix
cache's batched hits against a state with no cache, token by token, at
batch 1/8/32 (no servers, no vLLM).
Phase "beat" is the screen for a copy-heavy workload (grounded-edit:
hand a passage back with one rename) at concurrency 1 and 4: vLLM default,
vLLM with n-gram speculation, nanoserve's ENGINE and nanoserve spec_cont
(prompt lookup), in both server orders.
Phase "speccheck" runs bench.spec_check (grounded-edit, batch 1 and 4):
spec_cont and spec_graph against the compiled graphed engine, token by
token, with the logit gap at any row that leaves the reference.
Phase "prof" runs bench.stepprof on CUDA (GPU-busy time and the top
kernels per decode step, fused eager vs graphed, batch 8 and 32). Phase
"vprof" runs scripts/vllm_stepprof.py in the vLLM venv: vLLM's decode step
at the same batches and prompt, so the two kernel lists can be compared.
Phase "fuse" measures the compiled graph engine against the plain one in
the same session: bench.graph_compile_check (greedy agreement, tok/s,
capture time), bench.stepprof on both engines, and bench.compare serving
each engine alone at concurrency 8 and 32, in both orders.
Phase "loop" splits the serving loop outside the decode step
(server.loopprof): nanoserve alone at concurrency 8 and 32 with
NANOSERVE_LOOP_PROF set, at each commit in NANOSERVE_LOOP_SHAS (default:
the pinned one), so a loop change is compared within one session.
Phase "stepsplit" profiles a served speculative step on both servers
(vLLM n-gram and spec_graph earliest2-6) and serves nanoserve at
NANOSERVE_BASE_SHA in the same session as the control for a host fix.
Phase "ttft" measures time to first token before and after an admit fix
in one session: bench.ttft_split in-process at the pinned commit and at
NANOSERVE_BASE_SHA, then the grounded-edit served (c1 and c4, 3 runs, the
first a warm-up to discard) with vLLM n-gram both with its prefix cache and
without it, nanoserve at the pinned commit and at the base.
Phase "ttftmin" is that cut to fit a Colab session: the pinned commit
against vLLM n-gram without its prefix cache only, in both orders, then
bench.ttft_split at the pinned commit.
Phase "attnv2" measures the verify attention kernel (NANOSERVE_VERIFY_ATTN)
against the per-row kernel: CUDA tests, a microbench with SDPA, token
exactness, step profiles and a same-session served A/B with vLLM.
Phase "lora" runs bench.lora_study on CUDA at each commit in
NANOSERVE_LORA_SHAS (default: the pinned one), in rounds that alternate the
commit order, so a LoRA change gets a before/after within one session.
Phase "draftk_tune" is the tuning pass of the draft-length sweep
(docs/draftk.md): grounded-edit at c1 and c4, vLLM n-gram and spec_graph
(earliest2-6) at each draft length in NANOSERVE_DRAFTK_LIST, one run per
server and length in each of two passes, the second in reverse order.
Phase "draftk_score" serves the lengths frozen in the prediction
(NANOSERVE_DRAFTK_PICK, e.g. "1=12/16,4=8/8": concurrency=vLLM k/nanoserve
k) on fresh runs in both server orders.
NANOSERVE_VLLM_PIN pins the vLLM version installed (empty = latest).
Everything it produces lands in /kaggle/working/out for `kaggle kernels
output` to pull.

    NANOSERVE_SHA=<commit> python scripts/kaggle_vllm_compare.py
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

# This session's results were measured before the fused attention launch
# became the paged fused engines' default on CUDA (docs/fused_default.md).
# A rerun keeps it off, as those results ran, unless the caller sets the
# variable.
os.environ.setdefault("NANOSERVE_FUSED_ATTN", "0")

SHA = os.environ.get("NANOSERVE_SHA", "__SHA__")
MODEL = os.environ.get("NANOSERVE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
ENGINE = os.environ.get("NANOSERVE_ENGINE", "paged_fused_graph")
RUNS = os.environ.get("NANOSERVE_RUNS", "5")
PHASES = os.environ.get("NANOSERVE_PHASES", "vllm,tp").split(",")
LOOP_SHAS = [s for s in os.environ.get("NANOSERVE_LOOP_SHAS", "").split(",") if s]
LORA_SHAS = [s for s in os.environ.get("NANOSERVE_LORA_SHAS", "").split(",") if s]
BASE_SHA = os.environ.get("NANOSERVE_BASE_SHA", "")
TP_MODEL = os.environ.get("NANOSERVE_TP_MODEL", "Qwen/Qwen2.5-3B-Instruct")
# beat phase: the nanoserve speculation engine and the results' file stem
# (spec_cont -> beat_screen_t4_*, the first screen; spec_graph -> its rerun)
SPEC_ENGINE = os.environ.get("NANOSERVE_SPEC_ENGINE", "spec_cont")
BEAT_STEM = os.environ.get("NANOSERVE_BEAT_STEM", "beat_screen_t4")
BEAT_SERVERS = os.environ.get(
    "NANOSERVE_BEAT_SERVERS", "vllm,vllm_ngram,nanoserve,nanoserve_spec"
).split(",")
# prompt-lookup policy for nanoserve_spec (server/spec_draft.py); empty = default
SPEC_LOOKUP = os.environ.get("NANOSERVE_SPEC_LOOKUP", "")
# a second policy served as nanoserve_spec@POLICY in the same compare run: the control
CONTROL_LOOKUP = os.environ.get("NANOSERVE_CONTROL_LOOKUP", "")
# fusedpc phase: workloads to serve (short first; shared-prefix is optional)
FUSEDPC_WORKLOADS = os.environ.get("NANOSERVE_FUSEDPC_WORKLOADS", "short").split(",")
# draft-length sweep (docs/draftk.md): the lengths tuned, and the ones frozen
DRAFTK_LIST = [
    int(k) for k in os.environ.get("NANOSERVE_DRAFTK_LIST", "8,12,16").split(",")
]
DRAFTK_PICK = os.environ.get("NANOSERVE_DRAFTK_PICK", "")
VLLM_PIN = os.environ.get("NANOSERVE_VLLM_PIN", "")
# the repo and both venvs live outside /kaggle/working, so the kernel output
# (everything under /kaggle/working) is only the results
REPO = "/tmp/nanoserve"
OUT = "/kaggle/working/out"
VLLM_VENV = "/tmp/venv-vllm"


_CAPPED = False


def sh(cmd: str, cwd: str | None = None, check: bool = True) -> int:
    if _CAPPED:
        print(f"\n(GPU cap reached, skipped) $ {cmd}", flush=True)
        return 1
    print(f"\n$ {cmd}", flush=True)
    return subprocess.run(cmd, shell=True, cwd=cwd, check=check).returncode


def gpu_cap(minutes: float) -> None:
    """Stop the GPU work after `minutes`: kill every other process in this
    process group (bench.compare, its servers) and skip later commands, so
    main() still copies what finished to OUT. bench.compare writes each
    cell as it completes, so the cap loses only the cell in progress."""
    import signal
    import threading

    def stop() -> None:
        global _CAPPED
        _CAPPED = True
        print(f"GPU cap: {minutes} min reached, stopping", flush=True)
        me, grp = os.getpid(), os.getpgid(0)
        for pid in os.listdir("/proc"):
            if pid.isdigit() and int(pid) != me:
                try:
                    if os.getpgid(int(pid)) == grp:
                        os.kill(int(pid), signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass

    try:
        os.setpgid(0, 0)  # own group: the stop reaches the subprocesses
    except OSError:
        pass  # already a group/session leader
    t = threading.Timer(60.0 * minutes, stop)
    t.daemon = True
    t.start()


def install_vllm() -> None:
    if os.path.exists(f"{VLLM_VENV}/bin/python"):
        return
    sh(f"uv venv -q --python 3.12 {VLLM_VENV}")
    # --python, not VIRTUAL_ENV: the Kaggle image points uv at the system
    # interpreter, and the first run installed vLLM there
    pkg = f"vllm=={VLLM_PIN}" if VLLM_PIN else "vllm"
    sh(f"uv pip install -q --python {VLLM_VENV}/bin/python {pkg}")
    sh(
        f"{VLLM_VENV}/bin/python -c 'import vllm, torch; print(vllm.__version__, torch.__version__)'"
    )


def vprof_phase() -> int:
    install_vllm()
    return sh(
        f"{VLLM_VENV}/bin/python scripts/vllm_stepprof.py --model {MODEL} "
        "--batches 8 32 --out results/stepprof_t4_vllm.json",
        cwd=REPO,
        check=False,
    )


def fuse_phase() -> int:
    rc = sh(
        f".venv/bin/python -m bench.graph_compile_check --model {MODEL} "
        "--batch 8 32 --label t4",
        cwd=REPO,
        check=False,
    )
    rc |= sh(
        f".venv/bin/python -m bench.stepprof --device cuda --model {MODEL} "
        "--engines paged_fused_graph paged_fused_graph_compiled --batches 8 32 "
        "--steps 20 --label t4_compiled",
        cwd=REPO,
        check=False,
    )
    for tag, engines in (
        ("graph_first", ("paged_fused_graph", "paged_fused_graph_compiled")),
        ("compiled_first", ("paged_fused_graph_compiled", "paged_fused_graph")),
    ):
        for eng in engines:
            rc |= sh(
                f".venv/bin/python -m bench.compare --servers nanoserve --engine {eng} "
                f"--label {eng} --device cuda --model {MODEL} --concurrency 8 32 "
                f"--runs {RUNS} --warmup 8 --wait-quiet 60 --max-swap-gb 0 "
                f"--out {OUT}/fuse/{tag}_{eng}.json --md {OUT}/fuse/{tag}_{eng}.md",
                cwd=REPO,
                check=False,
            )
    for name in ("graph_compile_check_t4.json", "stepprof_t4_compiled.json"):
        if os.path.exists(f"{REPO}/results/{name}"):
            shutil.copy(f"{REPO}/results/{name}", OUT)
    return rc


def loop_phase() -> int:
    rc = 0
    for sha in LOOP_SHAS or [SHA]:
        sh(f"git checkout -q {sha} && git log --oneline -1", cwd=REPO)
        d = f"{OUT}/loopprof/{sha[:7]}"
        os.makedirs(d, exist_ok=True)
        for c in (8, 32):
            rc |= sh(
                f"NANOSERVE_LOOP_PROF={d}/c{c}.json .venv/bin/python -m bench.compare "
                f"--servers nanoserve --engine {ENGINE} --device cuda --model {MODEL} "
                f"--concurrency {c} --runs 2 --warmup 8 --wait-quiet 60 --max-swap-gb 0 "
                f"--out {d}/compare_c{c}.json --md {d}/compare_c{c}.md",
                cwd=REPO,
                check=False,
            )
    sh(f"git checkout -q {SHA}", cwd=REPO)
    return rc


def lora_phase(rounds: int = 2) -> int:
    rc = 0
    shas = LORA_SHAS or [SHA]
    os.makedirs(f"{OUT}/lora", exist_ok=True)
    for r in range(rounds):
        # alternate the order so drift over the session hits both commits
        for sha in shas if r % 2 == 0 else shas[::-1]:
            sh(f"git checkout -q {sha} && git log --oneline -1", cwd=REPO)
            label = f"t4_{sha[:7]}_r{r}"
            rc |= sh(
                f".venv/bin/python -m bench.lora_study --device cuda --model {MODEL} "
                f"--batch 32 --runs 3 --label {label}",
                cwd=REPO,
                check=False,
            )
            f = f"{REPO}/results/lora_study_{label}.json"
            if os.path.exists(f):
                shutil.copy(f, f"{OUT}/lora/")
    sh(f"git checkout -q {SHA}", cwd=REPO)
    return rc


def vllm_phase() -> int:
    install_vllm()
    rc = 0
    # both server orders: the T4 heats and drops its clocks under load, so a
    # server measured first on a cold card can look faster than it is
    for tag, order in (
        ("vllm_first", "vllm nanoserve"),
        ("nanoserve_first", "nanoserve vllm"),
    ):
        rc |= sh(
            f".venv/bin/python -m bench.compare --servers {order} "
            f"--vllm-python {VLLM_VENV}/bin/python --engine {ENGINE} --device cuda "
            f"--model {MODEL} --concurrency 1 8 32 --runs {RUNS} --warmup 8 "
            "--wait-quiet 60 --max-swap-gb 0 "
            f"--out results/compare_t4_{tag}.json --md results/compare_t4_{tag}.md",
            cwd=REPO,
            check=False,
        )
    return rc


def prefix_phase() -> int:
    """The shared-prefix workload (32 prompts behind one ~300-token
    preamble): the gather engine without and with --prefix-cache (the prefix
    cache needs the gather path), vLLM (prefix caching on by default in its
    V1 engine) as the reference. Both server orders."""
    sh(f"uv venv -q --python 3.12 {VLLM_VENV}")
    pkg = f"vllm=={VLLM_PIN}" if VLLM_PIN else "vllm"
    sh(f"uv pip install -q --python {VLLM_VENV}/bin/python {pkg}")
    sh(
        f"{VLLM_VENV}/bin/python -c 'import vllm, torch; print(vllm.__version__, torch.__version__)'"
    )
    rc = 0
    for tag, order in (
        ("vllm_first", "vllm nanoserve nanoserve_prefix"),
        ("nanoserve_first", "nanoserve_prefix nanoserve vllm"),
    ):
        rc |= sh(
            f".venv/bin/python -m bench.compare --workload shared-prefix --servers {order} "
            f"--vllm-python {VLLM_VENV}/bin/python --engine paged --device cuda "
            f"--model {MODEL} --concurrency 1 8 32 --runs {RUNS} --warmup 8 "
            "--wait-quiet 60 --max-swap-gb 0 "
            f"--out results/compare_t4_prefix_{tag}.json --md results/compare_t4_prefix_{tag}.md",
            cwd=REPO,
            check=False,
        )
    return rc


def fusedpc_phase() -> int:
    """The prefix cache on the fused graphed engine (ENGINE): vLLM (prefix
    caching on by default), nanoserve without and with --prefix-cache, on
    the short workload (the 0.80/0.85-of-vLLM rows; bench.compare repeats
    the same 32 prompts every run, so a prefix cache serves repeats) and,
    if NANOSERVE_FUSEDPC_WORKLOADS names it, shared-prefix. Both server
    orders, c 1/8/32."""
    install_vllm()
    rc = 0
    for wl in FUSEDPC_WORKLOADS:
        stem = "fusedpc_t4_" + wl.replace("-", "")
        for tag, order in (
            ("vllm_first", "vllm nanoserve nanoserve_prefix"),
            ("nanoserve_first", "nanoserve_prefix nanoserve vllm"),
        ):
            rc |= sh(
                f".venv/bin/python -m bench.compare --workload {wl} --servers {order} "
                f"--vllm-python {VLLM_VENV}/bin/python --engine {ENGINE} --device cuda "
                f"--model {MODEL} --concurrency 1 8 32 --runs {RUNS} --warmup 8 "
                "--wait-quiet 60 --max-swap-gb 0 "
                f"--out results/{stem}_{tag}.json --md results/{stem}_{tag}.md",
                cwd=REPO,
                check=False,
            )
            for ext in ("json", "md"):  # copied as each finishes
                f = f"{REPO}/results/{stem}_{tag}.{ext}"
                if os.path.exists(f):
                    shutil.copy(f, OUT)
    return rc


def gprefill_phase() -> int:
    """The captured prefill, one session:
    1. its CPU tests on this image, then bench.gprefill_check on CUDA: rows
       equal to the eager prefill after 64 greedy tokens, and the batch's
       admission time with and without it (short and shared-prefix prompts,
       batch 1/8/32);
    2. served short workload, c 1/8/32, in the order vLLM + on | off | off |
       on + vLLM (the flag reaches the server through the environment), so
       on/off and vLLM/nanoserve are both compared in both orders;
    3. served shared-prefix with the flag on: vLLM, nanoserve and
       nanoserve_prefix (the prefix cache, hits of 128+ tokens), both orders.
    Each file is copied to OUT as it is written."""
    install_vllm()
    rc = sh(
        ".venv/bin/python -m pytest -q -rs -p no:warnings tests/test_graph_prefill.py "
        f"> {OUT}/gprefill_pytest.txt 2>&1; rc=$?; cat {OUT}/gprefill_pytest.txt; exit $rc",
        cwd=REPO,
        check=False,
    )
    rc |= sh(
        f".venv/bin/python -m bench.gprefill_check --device cuda --model {MODEL} "
        "--batch 1 8 32 --max-tokens 64 --repeats 10 --label t4",
        cwd=REPO,
        check=False,
    )
    f = f"{REPO}/results/gprefill_check_t4.json"
    if os.path.exists(f):
        shutil.copy(f, OUT)

    def served(wl: str, servers: str, flag: str, name: str) -> int:
        r = sh(
            f"NANOSERVE_GRAPH_PREFILL={flag} .venv/bin/python -m bench.compare "
            f"--workload {wl} --servers {servers} "
            f"--vllm-python {VLLM_VENV}/bin/python --engine {ENGINE} --device cuda "
            f"--model {MODEL} --concurrency 1 8 32 --runs {RUNS} --warmup 8 "
            "--wait-quiet 60 --max-swap-gb 0 "
            f"--out {OUT}/gprefill_t4_{name}.json --md {OUT}/gprefill_t4_{name}.md",
            cwd=REPO,
            check=False,
        )
        return r

    rc |= served("short", "vllm nanoserve", "1", "short_vllm_on")
    rc |= served("short", "nanoserve", "0", "short_off_1")
    rc |= served("short", "nanoserve", "0", "short_off_2")
    rc |= served("short", "nanoserve vllm", "1", "short_on_vllm")
    rc |= served(
        "shared-prefix", "vllm nanoserve nanoserve_prefix", "1", "shared_vllm_first"
    )
    rc |= served(
        "shared-prefix",
        "nanoserve_prefix nanoserve vllm",
        "1",
        "shared_nanoserve_first",
    )
    return rc


def beat_phase() -> int:
    """grounded-edit (bench/grounded_edit.py): every prompt asks for its
    passage back with one rename, so most output tokens are in the prompt.
    Four servers, speculation on and off on each side, so a nanoserve win
    has to beat vLLM's own prompt lookup too. 32 requests per run (each
    prompt once), 256 tokens each (all copy). NANOSERVE_BEAT_SERVERS picks a
    subset, NANOSERVE_SPEC_LOOKUP the drafting policy, and
    NANOSERVE_CONTROL_LOOKUP adds nanoserve_spec at a second policy to the same
    runs. bench.compare writes its JSON after every timed run, so a session
    stopped partway (GPU quota) keeps every finished run."""
    install_vllm()
    rc = 0
    # the control is one more server in the same compare run, so it shares
    # the session, the card and the interleaving with the policy cells
    servers = BEAT_SERVERS + (
        [f"nanoserve_spec@{CONTROL_LOOKUP}"] if CONTROL_LOOKUP else []
    )
    runs = [("vllm_first", servers), ("nanoserve_first", servers[::-1])]
    for tag, order in runs:
        rc |= sh(
            f".venv/bin/python -m bench.compare --workload grounded-edit "
            f"--servers {' '.join(order)} --vllm-python {VLLM_VENV}/bin/python "
            f"--engine {ENGINE} --spec-engine {SPEC_ENGINE} --device cuda "
            + (f"--spec-lookup {SPEC_LOOKUP} " if SPEC_LOOKUP else "")
            + f"--model {MODEL} --concurrency 1 4 --runs {RUNS} --requests 32 "
            "--max-tokens 256 --warmup 8 --wait-quiet 60 --max-swap-gb 0 "
            f"--out {OUT}/{BEAT_STEM}_{tag}.json --md {OUT}/{BEAT_STEM}_{tag}.md",
            cwd=REPO,
            check=False,
        )
    return rc


def draftk_servers(ks: list[int]) -> list[str]:
    """vLLM n-gram at each draft length, then spec_graph at each."""
    return [f"vllm_ngram#k{k}" for k in ks] + [f"nanoserve_spec#k{k}" for k in ks]


def parse_draftk_pick(pick: str) -> dict[int, tuple[int, int]]:
    """'1=12/16,4=8/8' -> {1: (12, 16), 4: (8, 8)}: concurrency -> (vLLM k,
    nanoserve k)."""
    out = {}
    for part in filter(None, pick.split(",")):
        c, _, ks = part.partition("=")
        v, _, n = ks.partition("/")
        out[int(c)] = (int(v), int(n))
    if not out:
        raise ValueError(f"NANOSERVE_DRAFTK_PICK {pick!r}: want e.g. 1=12/16,4=8/8")
    return out


def draftk_compare(servers: list[str], conc: list[int], runs: int, stem: str) -> int:
    """One bench.compare run on grounded-edit: spec_graph with earliest2-6
    (its served default, named explicitly) and vLLM n-gram, 32 requests of
    256 tokens per run, 8 warm-up requests per server, as in the beat phase."""
    return sh(
        f".venv/bin/python -m bench.compare --workload grounded-edit "
        f"--servers {' '.join(servers)} --vllm-python {VLLM_VENV}/bin/python "
        f"--engine {ENGINE} --spec-engine spec_graph --spec-lookup earliest2-6 "
        f"--device cuda --model {MODEL} --concurrency {' '.join(map(str, conc))} "
        f"--runs {runs} --requests 32 --max-tokens 256 --warmup 8 "
        f"--wait-quiet 60 --max-swap-gb 0 --out {OUT}/{stem}.json --md {OUT}/{stem}.md",
        cwd=REPO,
        check=False,
    )


def draftk_tune_phase() -> int:
    """The tuning pass: every length on both servers at c1 and c4, one run
    per pass, two passes in opposite orders (2 runs per server and length),
    so drift over the session lands on every length alike."""
    install_vllm()
    servers = draftk_servers(DRAFTK_LIST)
    rc = draftk_compare(servers, [1, 4], 1, "draftk_tune_t4_pass_a")
    rc |= draftk_compare(servers[::-1], [1, 4], 1, "draftk_tune_t4_pass_b")
    return rc


def draftk_score_phase() -> int:
    """The scored session: the frozen lengths only, fresh runs (NANOSERVE_RUNS),
    both server orders, one concurrency at a time (each has its own pick)."""
    install_vllm()
    rc = 0
    for c, (kv, kn) in sorted(parse_draftk_pick(DRAFTK_PICK).items()):
        v, n = f"vllm_ngram#k{kv}", f"nanoserve_spec#k{kn}"
        rc |= draftk_compare([v, n], [c], int(RUNS), f"draftk_score_t4_c{c}_vllm_first")
        rc |= draftk_compare(
            [n, v], [c], int(RUNS), f"draftk_score_t4_c{c}_nanoserve_first"
        )
    return rc


VLLM_NGRAM = (
    '{"method": "ngram", "num_speculative_tokens": 8, '
    '"prompt_lookup_min": 2, "prompt_lookup_max": 4}'
)


def stepsplit_phase() -> int:
    """Where a served speculative step goes, on both servers, in one session.
    1. vLLM's verify round in-process with torch.profiler
       (scripts/vllm_stepprof.py --spec-config): wall and GPU kernel time per
       round at batch 1 and 4 on the grounded-edit prompts, 255 tokens.
    2. nanoserve's offline spec_graph step (bench.stepprof): phases and
       kernels at batch 1 and 4.
    3. Both servers served as in the beat phase (earliest2-6, c1 and c4, both
       orders, 2 runs) with NANOSERVE_LOOP_PROF on, so nanoserve's loop is
       split into admit / evict / step / deliver.
    4. The same session's control for the stream-end fix: nanoserve at
       NANOSERVE_BASE_SHA (default: SHA's first parent), served alone from
       a second worktree between the two rounds above."""
    install_vllm()
    rc = sh(
        f"{VLLM_VENV}/bin/python scripts/vllm_stepprof.py --model {MODEL} "
        f"--batches 1 4 --steps 255 --reps 3 --prompt grounded-edit "
        f"--spec-config '{VLLM_NGRAM}' --out {OUT}/stepprof_t4_vllm_spec.json",
        cwd=REPO,
        check=False,
    )
    rc |= sh(
        f".venv/bin/python -m bench.stepprof --device cuda --model {MODEL} "
        "--engines spec_graph paged_fused_graph_compiled --batches 1 4 "
        "--steps 20 --repeats 3 --prompt grounded-edit --label t4_stepsplit",
        cwd=REPO,
        check=False,
    )
    if os.path.exists(f"{REPO}/results/stepprof_t4_stepsplit.json"):
        shutil.copy(f"{REPO}/results/stepprof_t4_stepsplit.json", OUT)
    # the stream-end fix's same-session control: nanoserve at BASE (the
    # commit before the fix) in a second worktree, served in the order
    # V F B | B F V so drift hits both commits alike
    base = (
        BASE_SHA
        or subprocess.run(
            ["git", "rev-parse", f"{SHA}^1"], cwd=REPO, capture_output=True, text=True
        ).stdout.strip()
    )
    base_dir = "/tmp/nanoserve-base"
    rc |= sh(
        f"git worktree add -f {base_dir} {base} && git -C {base_dir} log --oneline -1",
        cwd=REPO,
        check=False,
    )
    os.makedirs(f"{OUT}/loopprof", exist_ok=True)

    def served(servers: list[str], cwd: str, name: str, prof: bool) -> int:
        env = f"NANOSERVE_LOOP_PROF={OUT}/loopprof/{name}.json " if prof else ""
        return sh(
            f"{env}{REPO}/.venv/bin/python -m bench.compare --workload grounded-edit "
            f"--servers {' '.join(servers)} --vllm-python {VLLM_VENV}/bin/python "
            f"--engine {ENGINE} --spec-engine {SPEC_ENGINE} --device cuda "
            f"--spec-lookup earliest2-6 --model {MODEL} --concurrency 1 4 "
            f"--runs 2 --requests 32 --max-tokens 256 --warmup 8 --wait-quiet 60 "
            f"--max-swap-gb 0 --out {OUT}/stepsplit_t4_{name}.json "
            f"--md {OUT}/stepsplit_t4_{name}.md",
            cwd=cwd,
            check=False,
        )

    rc |= served(["vllm_ngram", "nanoserve_spec"], REPO, "vllm_first", True)
    rc |= served(["nanoserve_spec"], base_dir, "base_1", False)
    rc |= served(["nanoserve_spec"], base_dir, "base_2", False)
    rc |= served(["nanoserve_spec", "vllm_ngram"], REPO, "nanoserve_first", True)
    return rc


def ttft_phase() -> int:
    """Time to first token before and after the admit fixes, one session.
    1. bench.ttft_split at SHA and at BASE (the fix's copy of the bench,
       run against the base's server code): every part of one admit, and
       the prefill forward with all-position against last-position logits.
    2. Served grounded-edit (earliest2-6, c1 and c4, 3 runs; the analysis
       discards each server's first run): vLLM n-gram with its prefix cache
       (the default) and without it, nanoserve at SHA, and at BASE from a
       second worktree, in the order V F B | B F V."""
    install_vllm()
    base = (
        BASE_SHA
        or subprocess.run(
            ["git", "rev-parse", f"{SHA}^1"], cwd=REPO, capture_output=True, text=True
        ).stdout.strip()
    )
    base_dir = "/tmp/nanoserve-base"
    rc = sh(
        f"git worktree add -f {base_dir} {base} && git -C {base_dir} log --oneline -1 "
        f"&& cp {REPO}/bench/ttft_split.py {base_dir}/bench/",
        cwd=REPO,
        check=False,
    )
    for name, cwd in (("fix", REPO), ("base", base_dir)):
        rc |= sh(
            f"{REPO}/.venv/bin/python -m bench.ttft_split --model {MODEL} "
            f"--out {OUT}/ttft_split_t4_{name}.json",
            cwd=cwd,
            check=False,
        )

    def served(servers: list[str], cwd: str, name: str) -> int:
        return sh(
            f"{REPO}/.venv/bin/python -m bench.compare --workload grounded-edit "
            f"--servers {' '.join(servers)} --vllm-python {VLLM_VENV}/bin/python "
            f"--engine {ENGINE} --spec-engine {SPEC_ENGINE} --device cuda "
            f"--spec-lookup earliest2-6 --model {MODEL} --concurrency 1 4 "
            f"--runs 3 --requests 32 --max-tokens 256 --warmup 8 --wait-quiet 60 "
            f"--max-swap-gb 0 --out {OUT}/ttft_t4_{name}.json "
            f"--md {OUT}/ttft_t4_{name}.md",
            cwd=cwd,
            check=False,
        )

    vl = ["vllm_ngram", "vllm_ngram_nopc"]
    rc |= served([*vl, "nanoserve_spec"], REPO, "vllm_first")
    rc |= served(["nanoserve_spec"], base_dir, "base_1")
    rc |= served(["nanoserve_spec"], base_dir, "base_2")
    rc |= served(["nanoserve_spec", *reversed(vl)], REPO, "nanoserve_first")
    return rc


def ttftmin_phase() -> int:
    """The ttft phase cut to fit a Colab session (scripts/colab_ttft.py):
    nanoserve at SHA against vLLM n-gram with its prefix cache off, so
    neither side serves a prompt from a cache, in the order V F | F V
    (grounded-edit, earliest2-6, c1 and c4, 3 runs, 8 warmup prompts); then
    bench.ttft_split at SHA if the watchdog leaves time. No base and no
    vLLM with its cache: those are in the full ttft phase."""
    install_vllm()
    rc = 0
    for name, servers in (
        ("nopc_vllm_first", ["vllm_ngram_nopc", "nanoserve_spec"]),
        ("nopc_nanoserve_first", ["nanoserve_spec", "vllm_ngram_nopc"]),
    ):
        rc |= sh(
            f"{REPO}/.venv/bin/python -m bench.compare --workload grounded-edit "
            f"--servers {' '.join(servers)} --vllm-python {VLLM_VENV}/bin/python "
            f"--engine {ENGINE} --spec-engine {SPEC_ENGINE} --device cuda "
            f"--spec-lookup earliest2-6 --model {MODEL} --concurrency 1 4 "
            f"--runs 3 --requests 32 --max-tokens 256 --warmup 8 --wait-quiet 60 "
            f"--max-swap-gb 0 --out {OUT}/ttft_t4_{name}.json "
            f"--md {OUT}/ttft_t4_{name}.md",
            cwd=REPO,
            check=False,
        )
    rc |= sh(
        f"{REPO}/.venv/bin/python -m bench.ttft_split --model {MODEL} "
        f"--out {OUT}/ttft_split_t4_fix.json",
        cwd=REPO,
        check=False,
    )
    return rc


def attnv2_phase() -> int:
    """Verify attention (server/kernels/verify_attention_triton.py,
    NANOSERVE_VERIFY_ATTN=1) against the per-row paged kernel, one session:
    1. the CUDA tests of the kernel and of spec_graph;
    2. bench.verify_attn_bench: per-row kernel, verify kernel and SDPA on the
       verify shapes;
    3. bench.spec_check with the flag on: token-exact against the compiled
       engine at batch 1 and 4;
    4. bench.stepprof of spec_graph, flag off and on, batch 1 and 4;
    5. served grounded-edit, earliest2-6, c1 and c4, 2 runs, in the order
       vLLM, on, off | off, on, vLLM (the flag reaches the server through
       the environment), each cell written as it completes."""
    install_vllm()
    rc = sh(
        ".venv/bin/python -m pytest -q -rs -p no:warnings "
        "tests/test_verify_attention.py tests/test_spec_graph.py "
        f"> {OUT}/attnv2_pytest.txt 2>&1; rc=$?; cat {OUT}/attnv2_pytest.txt; exit $rc",
        cwd=REPO,
        check=False,
    )
    if rc:
        print("verify attention: CUDA tests failed, skipping the timed cells")
        return rc
    rc |= sh(
        ".venv/bin/python -m bench.verify_attn_bench "
        f"--out {OUT}/verify_attn_bench_t4.json",
        cwd=REPO,
        check=False,
    )
    rc |= sh(
        "NANOSERVE_VERIFY_ATTN=1 .venv/bin/python -m bench.spec_check --device cuda "
        f"--model {MODEL} --batch 1 4 --max-tokens 128 --label t4_verify_attn",
        cwd=REPO,
        check=False,
    )
    for flag, tag in (("0", "off"), ("1", "on")):
        rc |= sh(
            f"NANOSERVE_VERIFY_ATTN={flag} .venv/bin/python -m bench.stepprof "
            f"--device cuda --model {MODEL} --engines spec_graph --batches 1 4 "
            f"--steps 20 --repeats 2 --prompt grounded-edit --label t4_attnv2_{tag}",
            cwd=REPO,
            check=False,
        )
    for name in (
        "spec_check_t4_verify_attn.json",
        "stepprof_t4_attnv2_off.json",
        "stepprof_t4_attnv2_on.json",
    ):
        if os.path.exists(f"{REPO}/results/{name}"):
            shutil.copy(f"{REPO}/results/{name}", OUT)

    def served(servers: list[str], flag: str, name: str) -> int:
        return sh(
            f"NANOSERVE_VERIFY_ATTN={flag} .venv/bin/python -m bench.compare "
            f"--workload grounded-edit --servers {' '.join(servers)} "
            f"--vllm-python {VLLM_VENV}/bin/python --engine {ENGINE} "
            f"--spec-engine {SPEC_ENGINE} --device cuda --spec-lookup earliest2-6 "
            f"--model {MODEL} --concurrency 1 4 --runs 2 --requests 32 "
            "--max-tokens 256 --warmup 8 --wait-quiet 60 --max-swap-gb 0 "
            f"--out {OUT}/attnv2_t4_{name}.json --md {OUT}/attnv2_t4_{name}.md",
            cwd=REPO,
            check=False,
        )

    rc |= served(["vllm_ngram", "nanoserve_spec"], "1", "vllm_first")
    rc |= served(["nanoserve_spec"], "0", "off_1")
    rc |= served(["nanoserve_spec"], "0", "off_2")
    rc |= served(["nanoserve_spec", "vllm_ngram"], "1", "nanoserve_first")
    return rc


def main() -> int:
    cap = os.environ.get("NANOSERVE_GPU_CAP_MIN", "")
    if cap:
        gpu_cap(float(cap))
    os.makedirs(OUT, exist_ok=True)
    # the image's uv settings send installs to the system interpreter; log
    # them and clear them so each venv gets its own packages
    for k in sorted(os.environ):
        if k.startswith("UV_") or k in ("VIRTUAL_ENV", "PIP_TARGET"):
            print(f"unset {k}={os.environ.pop(k)}", flush=True)
    sh("nvidia-smi")
    sh(
        f"rm -rf {REPO} && git clone -q https://github.com/Savi-Swar/nanoserve.git {REPO}"
    )
    sh(f"git checkout -q {SHA} && git log --oneline -1", cwd=REPO)
    sh(f"{sys.executable} -m pip install -q uv")
    sh("uv sync -q --python 3.12", cwd=REPO)
    sh(".venv/bin/python -c 'import sys; print(sys.prefix)'", cwd=REPO)
    sh(
        ".venv/bin/python -c 'import torch; print(torch.__version__, "
        "torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))'",
        cwd=REPO,
    )
    rc = 0
    if "speccheck" in PHASES:
        rc |= sh(
            f".venv/bin/python -m bench.spec_check --device cuda --model {MODEL} "
            "--batch 1 4 --max-tokens 128 --label t4_spec",
            cwd=REPO,
            check=False,
        )
    if "prof" in PHASES:
        # where a decode step goes on the T4: GPU-busy time and top kernels
        # per step, fused eager vs graphed, at the batches where the gap is
        rc |= sh(
            f".venv/bin/python -m bench.stepprof --device cuda --model {MODEL} "
            "--engines paged_fused paged_fused_graph --batches 8 32 --steps 20 "
            "--label t4",
            cwd=REPO,
            check=False,
        )
    if "tp" in PHASES:
        rc |= sh(
            f".venv/bin/python -m bench.tp_check --model {TP_MODEL} --tp 2 "
            "--batch 16 --max-tokens 128",
            cwd=REPO,
            check=False,
        )
        rc |= sh(
            ".venv/bin/python -m bench.compare --servers nanoserve nanoserve_tp "
            f"--engine paged_fused --device cuda --model {TP_MODEL} --tp 2 "
            f"--concurrency 8 32 --runs {RUNS} --warmup 8 --wait-quiet 60 "
            "--max-swap-gb 0 --out results/compare_t4_tp.json "
            "--md results/compare_t4_tp.md",
            cwd=REPO,
            check=False,
        )
    if "loop" in PHASES:
        rc |= loop_phase()
    if "lora" in PHASES:
        rc |= lora_phase()
    if "fuse" in PHASES:
        os.makedirs(f"{OUT}/fuse", exist_ok=True)
        rc |= fuse_phase()
    if "vprof" in PHASES:
        rc |= vprof_phase()
    if "vllm" in PHASES:
        rc |= vllm_phase()
    if "prefix" in PHASES:
        rc |= prefix_phase()
    if "fusedpc" in PHASES:
        rc |= fusedpc_phase()
    if "gprefill" in PHASES:
        rc |= gprefill_phase()
    if "pccheck" in PHASES:
        rc |= sh(
            f".venv/bin/python -m bench.gprefill_check --device cuda --model {MODEL} "
            "--batch 1 8 32 --max-tokens 64 --repeats 10 --prefix --skip-graph "
            "--label t4_prefix",
            cwd=REPO,
            check=False,
        )
        f = f"{REPO}/results/gprefill_check_t4_prefix.json"
        if os.path.exists(f):
            shutil.copy(f, OUT)
    if "ttft" in PHASES:
        rc |= ttft_phase()
    if "ttftmin" in PHASES:
        rc |= ttftmin_phase()
    if "stepsplit" in PHASES:
        rc |= stepsplit_phase()
    if "attnv2" in PHASES:
        rc |= attnv2_phase()
    if "beat" in PHASES:
        rc |= beat_phase()
    if "draftk_tune" in PHASES:
        rc |= draftk_tune_phase()
    if "draftk_score" in PHASES:
        rc |= draftk_score_phase()
    for name in (
        "spec_check_t4_spec.json",
        "tp_check.json",
        "compare_t4_tp.json",
        "compare_t4_tp.md",
        "stepprof_t4.json",
        "stepprof_t4_vllm.json",
    ):
        if os.path.exists(f"{REPO}/results/{name}"):
            shutil.copy(f"{REPO}/results/{name}", OUT)
    for tag in (
        "vllm_first",
        "nanoserve_first",
        "prefix_vllm_first",
        "prefix_nanoserve_first",
    ):
        for ext in ("json", "md"):
            f = f"{REPO}/results/compare_t4_{tag}.{ext}"
            if os.path.exists(f):
                shutil.copy(f, OUT)
    logs = f"{REPO}/results/compare_logs"
    if os.path.isdir(logs):
        shutil.copytree(logs, f"{OUT}/compare_logs", dirs_exist_ok=True)
    print(f"\nbench.compare exit {rc}", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
