"""Reproduce nanoserve's T4 result against vLLM, with its ablations, in one script.

The result: on the shared-prefix workload (32 prompts behind one ~300-token
system preamble, greedy, 128 tokens), nanoserve's compiled, CUDA-graphed
engine with its prefix cache served 1.05 times vLLM 0.34.0's tokens per
second at concurrency 32, in both server orders, with vLLM decoding plain
greedy and caching prefixes too (README, "vLLM decoding plain greedy: the
rerun"). This script measures that again and takes the configuration apart
one piece at a time.

    python3 scripts/repro_t4.py                      # in a checkout, or anywhere: it clones
    NANOSERVE_SHA=<commit> python3 scripts/repro_t4.py
    NANOSERVE_PARTS=setup,cuda,headline python3 scripts/repro_t4.py
    NANOSERVE_MODEL=Qwen/Qwen2.5-7B-Instruct NANOSERVE_CUDA_TESTS=tests/test_fused_rope_attention.py \
        NANOSERVE_PARTS=setup,cuda,short_fused,headline_fused,summary python3 scripts/repro_t4.py

Needs an NVIDIA GPU (written for a T4, 16 GB), python3, git and network (the
model, PyTorch and vLLM wheels). About 1.5 h on a T4. No secrets.
NANOSERVE_MODEL picks another model (default Qwen/Qwen2.5-1.5B-Instruct); a
7B in fp16 needs a 24 GB card (scripts/one_gpu_7b.py, docs/one_gpu_7b.md).

Parts, in order, each with its own time cap; a part that fails or hits its
cap is recorded and the rest still run:

  setup     the checkout at NANOSERVE_SHA (default: this checkout's HEAD if the
            script sits in one, else main), uv sync, vLLM 0.34.0 in its own
            venv, versions and nvidia-smi
  cuda      tests/test_lora_delta.py (or NANOSERVE_CUDA_TESTS) on the GPU:
            the kernel against its reference with the stricter asserts. Its CUDA tests skip when
            torch sees no GPU or Triton is missing; here a skip, or no test
            at all, fails the part, so it cannot pass without the kernel
            having run on the card
  headline  shared-prefix, concurrency 8 and 32, 3 runs: vLLM and nanoserve
            with its prefix cache, in both server orders
  ablate    shared-prefix, concurrency 8 and 32, 3 runs, nanoserve alone,
            one change at a time from the headline configuration:
              full        paged_fused_graph_compiled, prefix cache, captured prefill
              no_gprefill the same without captured prefill
              no_prefix   the same without the prefix cache
              no_compile  paged_fused_graph (CUDA graphs, no torch.compile)
              fused_attn  full plus the fused rotary/KV-write/attention launch
            run in that order and then in reverse, so drift over the session
            falls on every configuration alike
  headline_fused
            (not in the default parts) the headline with the fused
            rotary/KV-write/attention launch on (NANOSERVE_FUSED_ATTN=1), the
            ablation that beat full in the first session (docs/report.md)
  short_fused
            (not in the default parts) short prompts, concurrency 8 and 32,
            3 runs, vLLM and nanoserve in the headline_fused configuration,
            both orders. Short prompts never reach the prefix cache's
            128-token minimum, so the cache only keeps the configuration
            the same as headline_fused's
  short     (not in the default parts) short prompts, c 1/8/32, vLLM and
            nanoserve, both orders
  parity    (not in the default parts) grounded-edit, c 1/4, 6 runs: vLLM with
            n-gram speculation and spec_graph, both orders
  attn_micro
            (not in the default parts) bench.fused_attn_bench micro at the
            model's attention shape (NANOSERVE_ATTN_SHAPE, default 1.5b):
            contexts 80 and 396 (the short and shared-prefix workloads'
            mean context during decode), rows unshared and sharing a
            320-token prefix, batch 8 and 32, the per-head kernel at 4 and 8
            warps, the grouped kernel, the unfused path, attention alone
  stepprof  (not in the default parts) bench.stepprof on the compiled
            engine, batch 8 and 32, contexts 80 and 396, with the per-head
            fused kernel (NANOSERVE_FUSED_ATTN=1) and then the grouped one
            (=2), or the flags in NANOSERVE_STEPPROF_FLAGS: step wall, GPU
            busy, GEMM time and the top kernels
  vllm_stepprof
            (not in the default parts) scripts/vllm_stepprof.py, the same
            batches and contexts, vLLM's prefix cache on (the rows share
            the prompt's blocks) and off (each row its own, like stepprof)
  headline_tc, short_tc
            (not in the default parts) headline_fused and short_fused with
            the tensor-core grouped kernel (NANOSERVE_FUSED_ATTN=3), both
            orders
  headline_pf, short_pf
            (not in the default parts) vLLM, nanoserve_prefix and
            nanoserve_prefix_pf (the same with NANOSERVE_PREFILL_FIRST=1) in
            one session with the tensor-core kernel, shared prefix
            (headline_pf) or short prompts (short_pf), concurrency 8 and 32,
            in two orders: vLLM first, and the rule-on server first
  admitprof_packed
            (not in the default parts) admitprof with
            NANOSERVE_PACKED_PREFILL=1: the same bursts and split, the
            batched prefills packed
  headline_ps, short_ps
            (not in the default parts) vLLM, nanoserve_prefix_pf and
            nanoserve_prefix_ps (the rule on with NANOSERVE_PACKED_PREFILL=1
            and NANOSERVE_SKIP_IDLE_STEP=1) in one session, as headline_pf
            and short_pf
  admitprof_abba
            (not in the default parts) admitprof four times on one card:
            the engine's defaults (packing off), packed with attention per
            prompt (NANOSERVE_PACKED_PREFILL=1, NANOSERVE_PACKED_ATTN=
            per_prompt), per prompt again, the defaults again (ABBA), so each
            arm runs first in one pair: admitprof_d1, _pp1, _pp2, _d2
  headline_pp, short_pp
            (not in the default parts) vLLM, nanoserve_prefix_default (the
            engine's defaults) and nanoserve_prefix_pp (the defaults with
            packing, attention per prompt) in one session, in two orders:
            vLLM first, and the per-prompt server first (docs/l4_pack_attn.md)
  fused_gate
            (not in the default parts) bench.fused_attn_bench gate: the paged
            fused engines as they start with NANOSERVE_FUSED_ATTN unset
            against the same engines with the launch off, max batch 1, 8 and
            32, token for token (docs/fused_default.md)
  short_fd  (not in the default parts) short prompts, c 1/8/32, 3 runs: vLLM,
            nanoserve_default (the engine's defaults, the fused launch on
            because nothing sets the variable) and nanoserve_default_unfused
            (the same with NANOSERVE_FUSED_ATTN=0) in one session, in two
            orders, the default in the middle both times
  gp_gate   (not in the default parts) bench.gprefill_gate: paged_fused_graph
            and paged_fused_graph_compiled as they start with
            NANOSERVE_GRAPH_PREFILL unset (the captured prefill on) against
            the same engines with it 0, max batch 1, 8 and 32, 128 tokens,
            token for token (docs/gprefill_default.md)
  gp_diag   (not in the default parts) bench.gprefill_diag: the gate's six
            cells, four builds each (eager, eager again, captured, and the
            padded prefill run eagerly with NANOSERVE_GRAPH_PREFILL=padded),
            tokens and logits at every step (docs/gprefill_default.md)
  gp_gate2  (not in the default parts) bench.gprefill_diag --gate: the new
            gate after the first failed (docs/gprefill_default_2.md):
            captured against the padded prefill run eagerly, token for
            token, in the six cells; flips against eager reported
  short_gp  (not in the default parts) short prompts, c 1/8/32, 3 runs: vLLM,
            nanoserve_default (the engine's defaults, the captured prefill on
            because nothing sets the variable) and nanoserve_default_eager
            (the same with NANOSERVE_GRAPH_PREFILL=0) in one session, in two
            orders, the default in the middle both times

  gemv_gate (not in the default parts) bench.gemv_check on the compiled
            engine at batch 1, 2, 4 and 8, 128 tokens, 3 runs: the T4
            skinny-GEMM table against it off, token for token
            (docs/gemv_c1.md)
  short_gemv (not in the default parts) short prompts, c 1/8, 3 runs: vLLM,
            nanoserve_default and nanoserve_default_gemv (the same with
            NANOSERVE_GEMV_TABLE set to results/gemv_dispatch_t4.json) in
            one session, in two orders, the default in the middle both times

  The parts measured before docs/gprefill_default.md set
  NANOSERVE_GRAPH_PREFILL=0 where they ran without it (short, fused_gate,
  short_fd, ttft_prof's eager arms), so they still run what they ran.
  headline_gqa
            (not in the default parts) the headline_fused comparison with
            the grouped kernel (NANOSERVE_FUSED_ATTN=2), vLLM first only:
            a screen, not a headline
  attn_correct
            (not in the default parts) bench.fused_attn_bench correct with
            every sweep variant (ATTN_SWEEP): each against the torch
            reference and the unfused path, split 1 and 4, every case shape,
            plus a CUDA graph replay check of each tensor-core variant
  attn_sweep
            (not in the default parts) bench.fused_attn_bench micro at the
            model's attention shape with the sweep variants next to the
            served kernels: contexts 80 and 396, rows unshared and sharing a
            320-token prefix, batch 8 and 32, split 1, 2 and 4
  attn_served
            (not in the default parts) attn_sweep's command without the
            sweep variants: the served kernels alone, written to the same
            files (attn_sweep.json, attn_sweep.result.json). For a card
            that cannot compile every variant (docs/prefix_ceiling_t4.md)
  cascade_sweep
            (not in the default parts) bench.fused_attn_bench micro at batch
            32, contexts 80 and 396, rows unshared and sharing a 320-token
            prefix, with the cascade-kernel candidates (CASCADE_SWEEP) next
            to the served kernels; a candidate the card cannot compile is
            recorded in the file and the part goes on
  cascade_confirm
            (not in the default parts) the same cells again in a new
            process with one candidate, the one
            bench.cascade_kernel_summary --pick reads out of
            cascade_sweep.json, at 15 repeats (docs/cascade_kernel_t4.md)
  admitprof (not in the default parts) bench.admitprof on the compiled engine
            with the tensor-core kernel (NANOSERVE_FUSED_ATTN=3) and
            prefix cache, in-process: bursts of 8 and 32 requests on both
            workloads with the prefill-first rule off and on, the split of
            one batched admission (miss and hit paths, batch 1, 7, 31) and
            the batch-1 decode step
  ttft_prof (not in the default parts) where time to first token goes at
            concurrency 1 on short prompts (docs/ttft_profile.md):
            bench.ttft_spans in two orders (TTFT_ARMS, then reversed), each
            arm a fresh server with client and server clock reads per
            request; bench.stepprof at batch 1 and 8, context 80, with the
            fused launch off, on, on, off; scripts/vllm_stepprof.py at batch
            1 and 8, contexts 20 and 80, prefix cache on and off (the engine's
            own first-token time and its decode step); bench.admitprof's
            batch-1 admission split and batch-1 decode step with the prefill
            eager and captured
  tp_l4     (not in the default parts) tensor parallel on two GPUs
            (docs/tp_l4.md), with the fused attention launch off everywhere
            but the last step, since a tensor-parallel runner stays unfused:
            the GPUs' list and topology (tp_topo.log); bench.stepprof of the
            eager paged_fused engine on one GPU at batch 8 and 32;
            bench.tp_check (one GPU against two, batch 16, 128 tokens, token
            for token); short prompts at 8 and 32, 3 runs, nanoserve against
            nanoserve_tp on paged_fused in two orders; and the compiled engine
            with the tensor-core kernel on one GPU (the engine's best single
            GPU), same workload
  tp_graph_l4
            (not in the default parts) tensor parallel with CUDA graphs on
            two GPUs (docs/tp_graph.md): the GPUs' list (tpg_topo.log), then
            short prompts at concurrency 32, 3 runs, nanoserve_default on
            one GPU against nanoserve_default_tp on two, both the compiled
            engine with the tensor-core kernel (NANOSERVE_FUSED_ATTN=3) and
            the captured prefill, in two orders
  long_prefix
            (not in the default parts) a longer shared prefix
            (docs/long_prefix_t4.md): about 300, 800 and 1,500 shared tokens,
            concurrency 32, LONG_RUNS runs, vLLM as the parts above launch
            it, vLLM tuned as its guide says, and nanoserve with its prefix
            cache on the engine's defaults; LONG_ORDERS picks the orders, and
            the second runs the lengths in reverse too
  summary   python -m bench.repro_summary OUT -> OUT/summary.json

Every bench.compare run samples the GPU during each run (SM clock,
temperature, power, throttle reasons), not only before it. Output: OUT
(default ./repro_t4_out next to the checkout's parent, or /kaggle/working or
/content on those hosts) and OUT.tar.gz, rewritten after each part, so a
session that dies keeps what it finished. Each part also prints a compact
JSON line between ===RESULT <part>=== and ===END===.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import xml.etree.ElementTree as ET

REPO_URL = "https://github.com/Savi-Swar/nanoserve.git"
MODEL = os.environ.get("NANOSERVE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
CUDA_TESTS = os.environ.get("NANOSERVE_CUDA_TESTS", "tests/test_lora_delta.py")
VLLM_VERSION = "0.34.0"
PARTS = os.environ.get("NANOSERVE_PARTS", "setup,cuda,headline,ablate,summary").split(
    ","
)
T0 = time.time()

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for root in ("/kaggle/working", "/content"):
    if os.path.isdir(root):
        BASE = root
        break
else:
    BASE = (
        os.path.dirname(HERE) if os.path.isdir(os.path.join(HERE, ".git")) else "/tmp"
    )
OUT = os.environ.get("NANOSERVE_OUT", os.path.join(BASE, "repro_t4_out"))
BUNDLE = OUT + ".tar.gz"
REPO = os.environ.get("NANOSERVE_REPO", os.path.join(BASE, "nanoserve-repro"))
VLLM = os.path.join(BASE, "venv-vllm")

SHARED = "--workload shared-prefix --concurrency 8 32 --runs 3"
SHORT = "--workload short --concurrency 1 8 32 --runs 3"
SHORT_8_32 = "--workload short --concurrency 8 32 --runs 3"
SHORT_1_8 = "--workload short --concurrency 1 8 --runs 3"
PARITY = (
    "--workload grounded-edit --concurrency 1 4 --runs 6 --requests 32 "
    "--max-tokens 256 --spec-engine spec_graph --spec-lookup earliest2-6"
)
GPREFILL = {"NANOSERVE_GRAPH_PREFILL": "1"}
# the captured prefill off: the graphed engines' default before
# docs/gprefill_default.md, set by the parts measured before it so they run
# what their results ran
EAGER = {"NANOSERVE_GRAPH_PREFILL": "0"}
# The paged fused engines turn the fused attention launch on when nothing
# sets NANOSERVE_FUSED_ATTN (docs/fused_default.md). The parts measured
# without it say so, so they still run what their results ran.
UNFUSED = {"NANOSERVE_FUSED_ATTN": "0"}
PLAIN = {**GPREFILL, **UNFUSED}
COMPILED = "paged_fused_graph_compiled"
# name: (bench.compare servers, engine, environment)
FUSED = {**GPREFILL, "NANOSERVE_FUSED_ATTN": "1"}
GQA = {**GPREFILL, "NANOSERVE_FUSED_ATTN": "2"}
TC = {**GPREFILL, "NANOSERVE_FUSED_ATTN": "3"}
# the fused-attention flags the stepprof part profiles, one run each
STEPPROF_FLAGS = os.environ.get("NANOSERVE_STEPPROF_FLAGS", "1 2").split()
ATTN_SHAPE = os.environ.get("NANOSERVE_ATTN_SHAPE", "1.5b")
# mean context during decode: prompt + 64 of the 128 generated tokens
# (short prompts 14 to 23 tokens, shared-prefix 330 to 338)
PROFILE_CTX = "80 396"
PROFILE = f"--batches 8 32 --ctx {PROFILE_CTX}"
# attention kernel candidates (docs/l4_attn_sweep.md): the per-head kernel
# with other tiles and warps, the grouped kernel on tensor cores
ATTN_SWEEP = (
    "ph_L256_w8 ph_L256_w16 ph_L128_w4 ph_L128_w8 ph_L64_w4 "
    "tc_L32_w4 tc_L64_w4 tc_L128_w4 tc_L64_w8 tc_L128_w8"
)
# the cascade-kernel session's candidates (docs/cascade_kernel_t4.md; the
# scorer's CANDIDATES, in its order): the cascade pair with fp32 dots (cs)
# and with broadcast multiplies (cb), the grouped kernel with broadcast
# multiplies (gb)
CASCADE_SWEEP = (
    "cs_M16_L32_p2_w4 cs_M16_L32_p5_w4 cs_M16_L32_p10_w4 cs_M16_L64_p5_w4 "
    "cs_M32_L32_p10_w4 cs_M32_L64_p5_w4 cs_M64_L32_p10_w4 "
    "cb_M8_L32_p2_w4 cb_M8_L32_p5_w4 cb_M8_L64_p5_w8 cb_M16_L16_p10_w4 "
    "cb_M16_L32_p5_w8 cb_M16_L32_p10_w8 cb_M32_L16_p10_w8 "
    "gb_L32_w4 gb_L64_w4 gb_L64_w8 gb_L128_w8"
)
# the shared cell first: it is the one the pick and the score read
CASCADE_CELLS = f"--shape {ATTN_SHAPE} --ctx {PROFILE_CTX} --shared 320 0 --batches 32"
# bench.ttft_spans arms, first order; the second runs them reversed
TTFT_ARMS = (
    "nanoserve_default nanoserve_default_gprefill nanoserve_prefix_default "
    "vllm vllm_nopc"
)
ABLATIONS = {
    "full": ("nanoserve_prefix", COMPILED, PLAIN),
    "no_gprefill": (
        "nanoserve_prefix",
        COMPILED,
        {**UNFUSED, "NANOSERVE_GRAPH_PREFILL": "0"},
    ),
    "no_prefix": ("nanoserve", COMPILED, PLAIN),
    "no_compile": ("nanoserve_prefix", "paged_fused_graph", PLAIN),
    "fused_attn": ("nanoserve_prefix", COMPILED, FUSED),
}
# the long_prefix part: (workload, its name in the files), and per order the
# servers; nothing sets a NANOSERVE_ variable, so the engine runs its defaults
LONG = (
    ("shared-prefix", "300"),
    ("shared-prefix-800", "800"),
    ("shared-prefix-1500", "1500"),
)
LONG_SERVERS = {
    "vllm_first": "vllm vllm_tuned nanoserve_prefix_default",
    "nanoserve_first": "nanoserve_prefix_default vllm_tuned vllm",
}
LONG_ORDERS = os.environ.get(
    "NANOSERVE_LONG_ORDERS", "vllm_first nanoserve_first"
).split()
LONG_RUNS = os.environ.get("NANOSERVE_LONG_RUNS", "3")
CAP_S = {
    "setup": 1800,
    "cuda": 900,
    "compare": int(os.environ.get("NANOSERVE_COMPARE_CAP_S", "1500")),
    "profile": 1200,
    "cascade_sweep": 2400,
}


def minutes() -> float:
    return round((time.time() - T0) / 60, 1)


def sh(cmd: str, cap_s: float | None = None, cwd: str | None = None, env=None) -> int:
    """Run a shell command in its own session; on timeout kill the whole
    group (servers included). The exit code, 124 on timeout."""
    print(f"\n$ {cmd}  [{minutes()} min]", flush=True)
    p = subprocess.Popen(
        cmd,
        shell=True,
        executable="/bin/bash",
        cwd=cwd or REPO,
        env=dict(os.environ, **(env or {})),
        start_new_session=True,
    )
    try:
        return p.wait(timeout=cap_s)
    except subprocess.TimeoutExpired:
        print(f"TIMEOUT after {cap_s} s: {cmd}", flush=True)
        os.killpg(p.pid, 9)
        p.wait()
        return 124


def out(cmd: str, cwd: str | None = None) -> str:
    r = subprocess.run(cmd, shell=True, cwd=cwd or REPO, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()


def cleanup() -> None:
    # A capped part can leave a server holding the GPU. Matched by what
    # bench.compare starts; pkill runs without a shell, so it cannot match
    # a wrapper of its own.
    subprocess.run(
        [
            "pkill",
            "-9",
            "-f",
            "vllm.entrypoints|serve.py --engine|bench.compare --servers",
        ]
    )
    time.sleep(3)


def bundle() -> None:
    with tarfile.open(BUNDLE + ".tmp", "w:gz") as t:
        t.add(OUT, arcname=os.path.basename(OUT))
    os.replace(BUNDLE + ".tmp", BUNDLE)
    print(f"bundle {BUNDLE}: {os.path.getsize(BUNDLE) / 1024:.0f} KB", flush=True)


def emit(name: str, obj: dict) -> None:
    with open(os.path.join(OUT, f"{name}.result.json"), "w") as f:
        json.dump(obj, f, indent=1)
    print(f"===RESULT {name}===\n{json.dumps(obj, separators=(',', ':'))}\n===END===")
    bundle()


def compare(name: str, servers: str, engine: str, extra: str, env=None) -> int:
    """One bench.compare session; its JSON, table and server logs go to OUT."""
    path = os.path.join(OUT, f"{name}.json")
    rc = sh(
        f".venv/bin/python -m bench.compare --servers {servers} "
        f"--vllm-python {VLLM}/bin/python --engine {engine} --device cuda "
        f"--model {MODEL} --warmup 8 --wait-quiet 60 --max-swap-gb 0 "
        f"{extra} --out {path} --md {path[:-5]}.md",
        CAP_S["compare"],
        env=env,
    )
    cleanup()
    sh(
        f"mkdir -p {OUT}/logs/{name} && cp -r results/compare_logs/. {OUT}/logs/{name}/ ; rm -rf results/compare_logs"
    )
    if os.path.exists(path[:-5] + ".md"):
        with open(path[:-5] + ".md") as f:
            print(f.read(), flush=True)
    emit(
        name,
        {
            "rc": rc,
            "minutes": minutes(),
            "servers": servers,
            "engine": engine,
            "env": env or {},
        },
    )
    return rc


# the tp_l4 part: (bench.compare servers) per order, nanoserve with one GPU
# first, then the two-GPU server first
TP_ORDERS = {
    "one_first": "nanoserve nanoserve_tp",
    "tp_first": "nanoserve_tp nanoserve",
}
TP_ENGINE = "paged_fused"
# every result the tensor-parallel parts back (results/tp_check.json,
# measured at 1dc0ca0 and added at 7cc38d44; results/tp_l4 at 82126eff and a409f2c1, results/tp_graph_l4 at
# 0328ffed) was measured before the LM head was split by vocabulary
# (8658d313): a replicated head on every rank and no gather. HEAD splits it
# by default, so these parts keep it replicated; a replicated head also
# leaves the local argmax off (server/tp_argmax.py, enable)
REPLICATED_HEAD = {"NANOSERVE_TP_VOCAB_HEAD": "0"}


def tp_l4() -> dict:
    """The tp_l4 part (docs/tp_l4.md); the part's rc per step."""
    rc = {}
    rc["tp_topo"] = profile(
        "tp_topo",
        # one command at a time, in one shell, so the log holds them all:
        # chained with && before profile()'s pipe, a failing `topo -m` (the
        # first session's Modal host, rc 255) skipped the rest and the tee,
        # and left no log. The step's rc is free's; the GPU list in the log
        # is what the scorer checks, and topo's own rc is in the log.
        "bash -c 'nvidia-smi -L; nvidia-smi topo -m; echo topo_rc=$?; nproc; free -g'",
        cap_s=60,
    )
    rc["tp_stepprof"] = profile(
        "tp_stepprof",
        f".venv/bin/python -m bench.stepprof --model {MODEL} --device cuda "
        f"--engines {TP_ENGINE} {PROFILE} --out {OUT}/tp_stepprof.json",
        UNFUSED,
    )
    rc["tp_check"] = profile(
        "tp_check",
        f"bash -c '.venv/bin/python -m bench.tp_check --model {MODEL} --tp 2 "
        "--batch 16 --max-tokens 128 --runs 3 --label l4 && "
        f"mv results/tp_check_l4.json {OUT}/tp_check.json'",
        {**UNFUSED, **REPLICATED_HEAD},
        cap_s=2400,
    )
    for order, servers in TP_ORDERS.items():
        name = f"tp_{order}"
        rc[name] = compare(
            name,
            servers,
            TP_ENGINE,
            f"{SHORT_8_32} --tp 2",
            {**UNFUSED, **REPLICATED_HEAD},
        )
    rc["tp_best_one"] = compare("tp_best_one", "nanoserve", COMPILED, SHORT_8_32, TC)
    return rc


# the tp_graph_l4 part: (bench.compare servers) per order, the engine's
# defaults on one GPU first, then the two-GPU server first
TPG_ORDERS = {
    "one_first": "nanoserve_default nanoserve_default_tp",
    "tp_first": "nanoserve_default_tp nanoserve_default",
}
TPG_SHORT = "--workload short --concurrency 32 --runs 3"


def tp_graph_l4() -> dict:
    """The tp_graph_l4 part (docs/tp_graph.md); the part's rc per step."""
    rc = {}
    rc["tpg_topo"] = profile(
        "tpg_topo",
        "bash -c 'nvidia-smi -L; nvidia-smi topo -m; echo topo_rc=$?; nproc; free -g'",
        cap_s=60,
    )
    for order, servers in TPG_ORDERS.items():
        name = f"tpg_{order}"
        rc[name] = compare(
            name, servers, COMPILED, f"{TPG_SHORT} --tp 2", {**TC, **REPLICATED_HEAD}
        )
    return rc


def profile(name: str, cmd: str, env=None, cap_s: float | None = None) -> int:
    """One profiling command, capped; its JSON lands in OUT, its log next to it."""
    log = os.path.join(OUT, f"{name}.log")
    rc = sh(
        f"{cmd} 2>&1 | tee {log}; exit ${{PIPESTATUS[0]}}",
        cap_s or CAP_S["profile"],
        env=env,
    )
    cleanup()
    emit(name, {"rc": rc, "minutes": minutes(), "cmd": cmd, "env": env or {}})
    return rc


def setup() -> dict:
    os.makedirs(OUT, exist_ok=True)
    os.environ.pop("VIRTUAL_ENV", None)
    want = os.environ.get("NANOSERVE_SHA", "")
    if not os.path.isdir(os.path.join(REPO, ".git")):
        sh(f"git clone -q {REPO_URL} {REPO}", 600, cwd="/")
    if not want and os.path.isdir(os.path.join(HERE, ".git")):
        want = out("git rev-parse HEAD", cwd=HERE)
    sh("git fetch -q origin", 300)
    rc_co = sh(f"git checkout -q {want or 'origin/main'}", 60)
    sh(f"{sys.executable} -m pip install -q uv", 600, cwd="/")
    rc_sync = sh("uv sync -q --python 3.12", CAP_S["setup"])
    rc_vllm = sh(
        f"uv venv -q --python 3.12 {VLLM} && "
        f"uv pip install -q --python {VLLM}/bin/python vllm=={VLLM_VERSION}",
        CAP_S["setup"],
        cwd="/",
    )
    info = {
        "sha": out("git rev-parse HEAD"),
        "model": MODEL,
        "dirty": out("git status --short"),
        "rc_checkout": rc_co,
        "rc_sync": rc_sync,
        "rc_vllm": rc_vllm,
        "nanoserve": out(
            '.venv/bin/python -c "import torch, transformers; '
            'print(torch.__version__, transformers.__version__, torch.cuda.get_device_name(0))"'
        ),
        "vllm": out(
            f'{VLLM}/bin/python -c "import vllm, torch; print(vllm.__version__, torch.__version__)"'
        ),
        "nvidia_smi": out(
            "nvidia-smi --query-gpu=name,memory.total,driver_version,clocks.max.sm,power.limit "
            "--format=csv,noheader"
        ),
        # os.cpu_count(): every CPU the kernel reports. nproc_cmd: what the
        # nproc command prints, the CPUs this process may run on, the number
        # scripts/t4_vllm_plain.py recorded (docs/fused_default.md, the
        # correction of 2026-12-14). Both, so either session compares.
        "nproc": os.cpu_count(),
        "nproc_cmd": out("nproc"),
        "minutes": minutes(),
    }
    emit("setup", info)
    return info


def judge_junit(path: str, rc: int) -> dict:
    """pytest's exit code made strict: a skipped test, or none collected,
    fails the part even when pytest exits 0."""
    try:
        root = ET.parse(path).getroot()
    except (OSError, ET.ParseError):
        return {"rc": rc or 1, "pytest_rc": rc, "junit": "missing"}
    suite = root if root.tag == "testsuite" else root.find("testsuite")
    n = {k: int(suite.get(k, 0)) for k in ("tests", "failures", "errors", "skipped")}
    strict = rc or (1 if n["skipped"] or not n["tests"] else 0)
    return {"rc": strict, "pytest_rc": rc} | n


def ttft_prof_steps() -> list[tuple[str | None, str, dict | None, float | None]]:
    """The ttft_prof part, in order: (name, command, environment, cap). A
    step named None is the summary, run with sh() and no result of its own."""
    steps: list[tuple[str | None, str, dict | None, float | None]] = []
    arms = TTFT_ARMS.split()
    for order, these in (("a", arms), ("b", arms[::-1])):
        name = f"ttft_spans_{order}"
        steps.append(
            (
                name,
                f".venv/bin/python -m bench.ttft_spans run --arms {' '.join(these)} "
                f"--vllm-python {VLLM}/bin/python --engine {COMPILED} "
                f"--model {MODEL} --out-dir {OUT}/{name}",
                None,
                2700,
            )
        )
    steps.append(
        (
            None,
            f".venv/bin/python -m bench.ttft_spans summary {OUT}/ttft_spans_a "
            f"{OUT}/ttft_spans_b --out {OUT}/ttft_spans_summary.json",
            None,
            None,
        )
    )
    for i, flag in enumerate(("0", "1", "1", "0")):
        name = f"stepprof_b1_f{flag}_{'ab'[i // 2]}"
        steps.append(
            (
                name,
                f".venv/bin/python -m bench.stepprof --model {MODEL} --device cuda "
                f"--engines {COMPILED} --batches 1 8 --ctx 80 --out {OUT}/{name}.json",
                {**EAGER, "NANOSERVE_FUSED_ATTN": flag},
                None,
            )
        )
    for cache, flag in (("on", ""), ("off", " --no-prefix-caching")):
        name = f"vllm_b1_cache_{cache}"
        steps.append(
            (
                name,
                f"{VLLM}/bin/python scripts/vllm_stepprof.py --model {MODEL} "
                f"--batches 1 8 --ctx 20 80{flag} --out {OUT}/{name}.json",
                None,
                None,
            )
        )
    for name, env in (("admitprof_b1", EAGER), ("admitprof_b1_gprefill", GPREFILL)):
        steps.append(
            (
                name,
                f".venv/bin/python -m bench.admitprof --model {MODEL} --device cuda "
                f"--engine {COMPILED} --max-batch 8 --concurrency 8 --burst-reps 1 "
                f"--batches 1 --out {OUT}/{name}.json",
                env,
                None,
            )
        )
    return steps


def main() -> int:
    if not shutil.which("nvidia-smi"):
        # also keeps cleanup()'s pkill off any machine that is not a GPU box
        print("no nvidia-smi: this script needs an NVIDIA GPU", flush=True)
        return 2
    os.makedirs(OUT, exist_ok=True)
    rc: dict[str, int] = {}
    if "setup" in PARTS:
        info = setup()
        if info["rc_checkout"] or info["rc_sync"] or info["rc_vllm"]:
            print("setup failed; nothing else here means anything", flush=True)
            return 1
    if "cuda" in PARTS:
        log = os.path.join(OUT, "cuda_tests.txt")
        junit = os.path.join(OUT, "cuda_tests.xml")
        got = judge_junit(
            junit,
            sh(
                f".venv/bin/python -m pytest -q -rs --junitxml {junit} "
                f"{CUDA_TESTS} 2>&1 | tee {log}; exit ${{PIPESTATUS[0]}}",
                CAP_S["cuda"],
            ),
        )
        rc["cuda"] = got["rc"]
        emit(
            "cuda",
            got | {"tail": out(f"tail -n 3 {log}", cwd="/"), "minutes": minutes()},
        )
    if "headline" in PARTS:
        for order, servers in (
            ("vllm_first", "vllm nanoserve_prefix"),
            ("nanoserve_first", "nanoserve_prefix vllm"),
        ):
            name = f"headline_{order}"
            rc[name] = compare(name, servers, COMPILED, SHARED, PLAIN)
    if "headline_fused" in PARTS:
        for order, servers in (
            ("vllm_first", "vllm nanoserve_prefix"),
            ("nanoserve_first", "nanoserve_prefix vllm"),
        ):
            name = f"headline_fused_{order}"
            rc[name] = compare(name, servers, COMPILED, SHARED, FUSED)
    if "short_fused" in PARTS:
        for order, servers in (
            ("vllm_first", "vllm nanoserve_prefix"),
            ("nanoserve_first", "nanoserve_prefix vllm"),
        ):
            name = f"short_fused_{order}"
            rc[name] = compare(name, servers, COMPILED, SHORT_8_32, FUSED)
    if "ablate" in PARTS:
        names = list(ABLATIONS)
        for block, order in (("a", names), ("b", names[::-1])):
            for n in order:
                servers, engine, env = ABLATIONS[n]
                name = f"ablate_{n}_{block}"
                rc[name] = compare(name, servers, engine, SHARED, env)
    if "short" in PARTS:
        for order, servers in (
            ("vllm_first", "vllm nanoserve"),
            ("nanoserve_first", "nanoserve vllm"),
        ):
            rc[f"short_{order}"] = compare(
                f"short_{order}", servers, COMPILED, SHORT, {**UNFUSED, **EAGER}
            )
    if "parity" in PARTS:
        for order, servers in (
            ("vllm_first", "vllm_ngram nanoserve_spec"),
            ("nanoserve_first", "nanoserve_spec vllm_ngram"),
        ):
            rc[f"parity_{order}"] = compare(
                f"parity_{order}", servers, COMPILED, PARITY
            )
    if "attn_micro" in PARTS:
        rc["attn_micro"] = profile(
            "attn_micro",
            f".venv/bin/python -m bench.fused_attn_bench micro --shape {ATTN_SHAPE} "
            f"--ctx {PROFILE_CTX} --shared 0 320 --batches 8 32 --warps 4 8 "
            f"--out {OUT}/attn_micro.json",
        )
    if "attn_correct" in PARTS:
        rc["attn_correct"] = profile(
            "attn_correct",
            f".venv/bin/python -m bench.fused_attn_bench correct "
            f"--variants {ATTN_SWEEP} --out {OUT}/attn_correct.json",
        )
    if "attn_sweep" in PARTS:
        rc["attn_sweep"] = profile(
            "attn_sweep",
            f".venv/bin/python -m bench.fused_attn_bench micro --shape {ATTN_SHAPE} "
            f"--ctx {PROFILE_CTX} --shared 0 320 --batches 8 32 --splits 1 2 4 "
            f"--variants {ATTN_SWEEP} --out {OUT}/attn_sweep.json",
        )
    if "attn_served" in PARTS:
        rc["attn_sweep"] = profile(
            "attn_sweep",
            f".venv/bin/python -m bench.fused_attn_bench micro --shape {ATTN_SHAPE} "
            f"--ctx {PROFILE_CTX} --shared 0 320 --batches 8 32 --splits 1 2 4 "
            f"--out {OUT}/attn_sweep.json",
        )
    if "cascade_sweep" in PARTS:
        rc["cascade_sweep"] = profile(
            "cascade_sweep",
            f".venv/bin/python -m bench.fused_attn_bench micro {CASCADE_CELLS} "
            f"--variants {CASCADE_SWEEP} --out {OUT}/cascade_sweep.json",
            cap_s=CAP_S["cascade_sweep"],
        )
    if "cascade_confirm" in PARTS:
        # braces: profile's tee and exit code then cover the pick as well
        rc["cascade_confirm"] = profile(
            "cascade_confirm",
            "{ PICK=$(.venv/bin/python -m bench.cascade_kernel_summary "
            f'--pick {OUT}/cascade_sweep.json) && echo "pick: $PICK" && '
            f".venv/bin/python -m bench.fused_attn_bench micro {CASCADE_CELLS} "
            f'--variants "$PICK" --repeats 15 --out {OUT}/cascade_confirm.json; }}',
        )
    if "stepprof" in PARTS:
        for flag in STEPPROF_FLAGS:
            name = f"stepprof_f{flag}"
            rc[name] = profile(
                name,
                f".venv/bin/python -m bench.stepprof --model {MODEL} --device cuda "
                f"--engines {COMPILED} {PROFILE} --out {OUT}/{name}.json",
                {**GPREFILL, "NANOSERVE_FUSED_ATTN": flag},
            )
    if "tp_l4" in PARTS:
        rc.update(tp_l4())
    if "tp_graph_l4" in PARTS:
        rc.update(tp_graph_l4())
    if "admitprof" in PARTS:
        rc["admitprof"] = profile(
            "admitprof",
            f".venv/bin/python -m bench.admitprof --model {MODEL} --device cuda "
            f"--engine {COMPILED} --out {OUT}/admitprof.json",
            TC,
        )
    if "ttft_prof" in PARTS:
        for name, cmd, env, cap_s in ttft_prof_steps():
            if name is None:
                sh(cmd)
            else:
                rc[name] = profile(name, cmd, env, cap_s=cap_s)
    if "vllm_stepprof" in PARTS:
        for cache, flag in (("on", ""), ("off", " --no-prefix-caching")):
            name = f"stepprof_vllm_cache_{cache}"
            rc[name] = profile(
                name,
                f"{VLLM}/bin/python scripts/vllm_stepprof.py --model {MODEL} "
                f"{PROFILE}{flag} --out {OUT}/{name}.json",
            )
    if "headline_tc" in PARTS:
        for order, servers in (
            ("vllm_first", "vllm nanoserve_prefix"),
            ("nanoserve_first", "nanoserve_prefix vllm"),
        ):
            name = f"headline_tc_{order}"
            rc[name] = compare(name, servers, COMPILED, SHARED, TC)
    if "short_tc" in PARTS:
        for order, servers in (
            ("vllm_first", "vllm nanoserve_prefix"),
            ("nanoserve_first", "nanoserve_prefix vllm"),
        ):
            name = f"short_tc_{order}"
            rc[name] = compare(name, servers, COMPILED, SHORT_8_32, TC)
    if "admitprof_packed" in PARTS:
        rc["admitprof_packed"] = profile(
            "admitprof_packed",
            f".venv/bin/python -m bench.admitprof --model {MODEL} --device cuda "
            f"--engine {COMPILED} --out {OUT}/admitprof_packed.json",
            {**TC, "NANOSERVE_PACKED_PREFILL": "1"},
        )
    for part, extra in (("headline_ps", SHARED), ("short_ps", SHORT_8_32)):
        if part not in PARTS:
            continue
        # rule on, and rule on with packed prefill and the idle-step skip,
        # next to each other in both orders (docs/l4_packed.md)
        for order, servers in (
            ("vllm_first", "vllm nanoserve_prefix_pf nanoserve_prefix_ps"),
            ("nanoserve_first", "nanoserve_prefix_ps nanoserve_prefix_pf vllm"),
        ):
            name = f"{part}_{order}"
            rc[name] = compare(name, servers, COMPILED, extra, TC)
    if "admitprof_abba" in PARTS:
        base = {**TC, "NANOSERVE_PACKED_PREFILL": "0", "NANOSERVE_PACKED_ATTN": "mask"}
        pp = {
            **TC,
            "NANOSERVE_PACKED_PREFILL": "1",
            "NANOSERVE_PACKED_ATTN": "per_prompt",
        }
        for name, env in (
            ("admitprof_d1", base),
            ("admitprof_pp1", pp),
            ("admitprof_pp2", pp),
            ("admitprof_d2", base),
        ):
            rc[name] = profile(
                name,
                f".venv/bin/python -m bench.admitprof --model {MODEL} --device cuda "
                f"--engine {COMPILED} --out {OUT}/{name}.json",
                env,
            )
    for part, extra in (("headline_pp", SHARED), ("short_pp", SHORT_8_32)):
        if part not in PARTS:
            continue
        # the shipped default and packing with attention per prompt; the
        # default in the middle both times (docs/l4_pack_attn.md)
        for order, servers in (
            ("vllm_first", "vllm nanoserve_prefix_default nanoserve_prefix_pp"),
            ("nanoserve_first", "nanoserve_prefix_pp nanoserve_prefix_default vllm"),
        ):
            name = f"{part}_{order}"
            rc[name] = compare(name, servers, COMPILED, extra, TC)
    for part, extra in (("headline_pf", SHARED), ("short_pf", SHORT_8_32)):
        if part not in PARTS:
            continue
        # rule off and on next to each other, off in the middle both times;
        # the rule-on server runs last in one order and first in the other
        for order, servers in (
            ("vllm_first", "vllm nanoserve_prefix nanoserve_prefix_pf"),
            ("nanoserve_first", "nanoserve_prefix_pf nanoserve_prefix vllm"),
        ):
            name = f"{part}_{order}"
            rc[name] = compare(name, servers, COMPILED, extra, TC)
    if "fused_gate" in PARTS:
        rc["fused_gate"] = profile(
            "fused_gate",
            f".venv/bin/python -m bench.fused_attn_bench gate --model {MODEL} "
            f"--max-tokens 64 --out {OUT}/fused_gate.json",
            EAGER,
        )
    if "short_fd" in PARTS:
        # the engine's defaults with the fused launch on (nothing sets the
        # variable) and off, next to vLLM (docs/fused_default.md)
        for order, servers in (
            ("vllm_first", "vllm nanoserve_default nanoserve_default_unfused"),
            ("nanoserve_first", "nanoserve_default_unfused nanoserve_default vllm"),
        ):
            name = f"short_fd_{order}"
            rc[name] = compare(name, servers, COMPILED, SHORT, EAGER)
    if "gp_gate" in PARTS:
        # the captured prefill as the graphed engines start (the variable
        # unset) against it off, token for token (docs/gprefill_default.md)
        rc["gp_gate"] = profile(
            "gp_gate",
            f".venv/bin/python -m bench.gprefill_gate --model {MODEL} "
            f"--max-tokens 128 --out {OUT}/gp_gate.json",
        )
    if "gp_diag" in PARTS:
        # why the gate failed: captured against the padded prefill run
        # eagerly and against eager, with the logit margins at each flip
        rc["gp_diag"] = profile(
            "gp_diag",
            f".venv/bin/python -m bench.gprefill_diag --model {MODEL} "
            f"--max-tokens 128 --out {OUT}/gp_diag.json",
        )
    if "gp_gate2" in PARTS:
        # the gate docs/gprefill_default_2.md pre-registers: exits 1 unless
        # captured equals padded eager in every cell
        rc["gp_gate2"] = profile(
            "gp_gate2",
            f".venv/bin/python -m bench.gprefill_diag --gate --model {MODEL} "
            f"--max-tokens 128 --out {OUT}/gp_gate2.json",
        )
    if "short_gp" in PARTS:
        # the engine's defaults with the captured prefill on (nothing sets
        # the variable) and off, next to vLLM (docs/gprefill_default.md)
        for order, servers in (
            ("vllm_first", "vllm nanoserve_default nanoserve_default_eager"),
            ("nanoserve_first", "nanoserve_default_eager nanoserve_default vllm"),
        ):
            name = f"short_gp_{order}"
            rc[name] = compare(name, servers, COMPILED, SHORT)
    if "gemv_gate" in PARTS:
        # the skinny-GEMM table on the compiled engine against it off, token
        # for token, at batch 1, 2, 4 and 8 (docs/gemv_c1.md)
        rc["gemv_gate"] = profile(
            "gemv_gate",
            f"( .venv/bin/python -m bench.gemv_check --model {MODEL} "
            f"--engine {COMPILED} --batch 1 2 4 8 --variants off gemv "
            f"--gemv-table results/gemv_dispatch_t4.json --max-tokens 128 "
            f"--runs 3 --label c1_gate && "
            f"cp results/gemv_check_c1_gate.json {OUT}/gemv_gate.json )",
        )
    if "short_gemv" in PARTS:
        # the engine's defaults with the T4 skinny-GEMM table and without it,
        # next to vLLM, concurrency 1 and 8 (docs/gemv_c1.md)
        for order, servers in (
            ("vllm_first", "vllm nanoserve_default nanoserve_default_gemv"),
            ("nanoserve_first", "nanoserve_default_gemv nanoserve_default vllm"),
        ):
            name = f"short_gemv_{order}"
            rc[name] = compare(name, servers, COMPILED, SHORT_1_8)
    if "headline_gqa" in PARTS:
        name = "headline_gqa_vllm_first"
        rc[name] = compare(name, "vllm nanoserve_prefix", COMPILED, SHARED, GQA)
    if "long_prefix" in PARTS:
        for order in LONG_ORDERS:
            step = 1 if order == "vllm_first" else -1
            for workload, n in LONG[::step]:
                name = f"long_{n}_{order}"
                extra = f"--workload {workload} --concurrency 32 --runs {LONG_RUNS}"
                rc[name] = compare(name, LONG_SERVERS[order], COMPILED, extra)
    if "summary" in PARTS:
        rc["summary"] = sh(f".venv/bin/python -m bench.repro_summary {OUT}", 300)
    emit("done", {"parts": PARTS, "rc": rc, "minutes": minutes()})
    print(f"\nALL DONE in {minutes()} min; bundle at {BUNDLE}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
