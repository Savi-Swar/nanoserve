"""The honest benchmark: nanoserve against a reference server, same machine,
same model, same weights precision, same client, one command.

    python -m bench.compare                       # both servers, C in {1,8,32}, 3 runs
    python -m bench.compare --runs 5              # the committed README table
    python -m bench.compare --servers nanoserve --concurrency 8 --runs 1

What it does, per (server, concurrency C):

1. Starts the server itself (nanoserve: serve.py on this venv; reference:
   llama-server with Metal), waits for /v1/models, sends 4 unrecorded warm-up
   requests at C=1.
2. Runs a closed loop: C client threads, each sending one streaming
   `POST /v1/completions` at a time, until a shared budget of N requests is
   used. Greedy, max_tokens fixed, EOS ignored on both servers, so completion
   token counts are a property of the harness and not of the model's mood.
3. Records per request: send time, first-token time, finish time, completion
   tokens as the server reports them in `usage`.
4. Repeats the cell R times on the warm server and reports mean plus the
   min-max spread. The spread of the reference against itself is the noise
   floor; a difference between servers is only called one when the two
   min-max ranges do not overlap.
5. Writes every sample, the software versions and the exact server command
   lines to results/compare.json, and the Markdown table to
   results/compare.md. The README table is pasted from that file.

The methodology, and what the table cannot claim, are in DESIGN.md section 3.
No third-party dependencies: stdlib HTTP client, threads, subprocess.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import http.client
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field

from . import long_prefix
from .grounded_edit import prompts as grounded_edit_prompts
from .metrics import pct

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
# the skinny-GEMM dispatch table measured on a T4 for Qwen2.5-1.5B
# (bench/gemv_bench.py); a server on another GPU refuses it
GEMV_TABLE_T4 = os.path.join(ROOT, "results", "gemv_dispatch_t4.json")

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_GGUF = os.path.join(ROOT, "models", "qwen2.5-1.5b-instruct-fp16.gguf")
GGUF_URL = (
    "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/"
    "qwen2.5-1.5b-instruct-fp16.gguf"
)

# 32 short chat-style prompts, 20 to 60 tokens each. Assigned round-robin by
# request index, so every run of a cell sends the same prompts in the same
# order. Short on purpose: this table is about decode throughput and
# scheduling; prefill-heavy workloads get their own table later.
PROMPTS = [
    "Explain what a hash map is and when you would choose it over a balanced tree. Give one concrete example.",
    "Write a short paragraph describing how the water cycle works, aimed at a ten-year-old.",
    "What are the main differences between TCP and UDP? When would a game developer pick each one?",
    "Summarize the plot of a heist movie you invent on the spot, in five sentences.",
    "Describe three ways to make a slow Python loop faster, and the trade-off of each.",
    "Give me a recipe for a simple weeknight pasta that uses only five ingredients.",
    "Explain how a CPU cache works and why cache misses hurt performance so much.",
    "Write a haiku about winter, then explain the imagery you chose and why.",
    "What is the difference between a process and a thread? Mention memory and scheduling.",
    "Tell me about the history of the bicycle in a few short paragraphs.",
    "How does public-key cryptography let two strangers share a secret over a public channel?",
    "Describe a morning routine that would help a student focus better, with reasons.",
    "Explain what a database index is, how it speeds up reads, and what it costs on writes.",
    "Write a product description for a reusable water bottle that keeps drinks cold for a day.",
    "What causes the seasons on Earth? Correct the common misconception as you go.",
    "List the steps to debug a program that crashes only in production, and explain each.",
    "Explain gradient descent to someone who knows high-school algebra but no calculus.",
    "Describe the rules of chess for a complete beginner, piece by piece.",
    "Why is the sky blue during the day but red at sunset? Keep it physical and precise.",
    "Write a short story opening set on a train crossing a desert at night.",
    "What is garbage collection, and why do some languages choose not to have it?",
    "Explain how vaccines train the immune system, in plain language with one analogy.",
    "Compare renting and buying a home for someone who plans to move in five years.",
    "Describe how a search engine ranks results, from crawling to the final ordering.",
    "Explain what a Raft leader election is and what happens when the leader dies.",
    "Give practical advice for giving a ten-minute technical talk to a mixed audience.",
    "What is the greenhouse effect, and how do scientists measure it over decades?",
    "Write a dialogue between a barista and a customer who cannot decide what to order.",
    "Explain Big-O notation with three examples: constant, linear and quadratic time.",
    "Describe how an LLM inference server batches requests and why that raises throughput.",
    "What makes a good unit test? Give the properties and one bad example for each.",
    "Explain the difference between weather and climate, with an example of each.",
]


# The shared-prefix workload: one long system preamble (about 300 tokens),
# then each of the 32 prompts as the question. A server that reuses the
# preamble's KV prefills only the question; one that does not prefills all of
# it every time. Measures the serving-path prefix cache against llama.cpp's
# own prompt cache.
_RULES = [
    "Answer in plain English and define any term a first-year student might not know.",
    "Prefer short paragraphs and concrete examples over abstract statements.",
    "When a question has a common misconception attached, correct it explicitly.",
    "If a question is ambiguous, state the reading you chose before answering.",
    "Never invent citations, version numbers, statistics or quotations.",
    "When code helps, keep it under fifteen lines and explain what each part does.",
    "Mention the main trade-off whenever you recommend one option over another.",
    "Use metric units, and give imperial equivalents only when they are customary.",
    "Keep safety advice factual and proportionate, without moralizing.",
    "If the honest answer is that nobody knows, say so and say what is known.",
    "Avoid filler openings; start with the substance of the answer.",
    "Write numbers as digits when they are measurements and as words otherwise.",
    "When comparing more than two things, a short list is clearer than prose.",
    "Do not repeat the question back before answering it.",
    "End with one sentence that tells the reader what to try or read next.",
    "Assume the reader is curious and capable, not lazy or careless.",
]
SHARED_PREFIX = (
    "You are the assistant for an online learning platform used by university "
    "students in many countries. Your job is to explain ideas clearly, check the "
    "reasoning behind them, and help the student build an accurate mental model "
    "rather than memorize a phrase. Follow these house rules in every answer:\n"
    + "\n".join(f"{i + 1}. {r}" for i, r in enumerate(_RULES))
    + "\n\nThe student's question follows.\n\nQuestion: "
)
# grounded-edit: a passage (synthetic Python or synthetic meeting notes,
# bench/grounded_edit.py) to hand back with one rename, so most output tokens
# are already in the prompt. The workload prompt-lookup speculation is for;
# run it with --max-tokens 256 (the passages are longer, so every output
# token is copy).
WORKLOADS = {
    "short": PROMPTS,
    "shared-prefix": [SHARED_PREFIX + q for q in PROMPTS],
    "grounded-edit": grounded_edit_prompts(),
} | {
    # shared-prefix with more house rules: about 800 and 1,500 shared tokens
    # (docs/long_prefix_t4.md)
    name: [long_prefix.longer(SHARED_PREFIX, _RULES, n) + q for q in PROMPTS]
    for name, n in long_prefix.EXTRA.items()
}
# rough prompt-token ceilings per workload, for sizing KV and context
PROMPT_TOKENS = {
    "short": 128,
    "shared-prefix": 640,
    "shared-prefix-800": 1152,
    "shared-prefix-1500": 1792,
    "grounded-edit": 512,
}

# vLLM's prompt-lookup speculation (vllm serve --speculative-config), the
# counterpart of nanoserve's spec_cont: draft from an n-gram match in the
# request's own context, verify in one forward. K matches spec_cont's draft
# length (8); vLLM matches the longest n-gram between min and max.
DEFAULT_VLLM_SPEC = (
    '{"method": "ngram", "num_speculative_tokens": 8, '
    '"prompt_lookup_min": 2, "prompt_lookup_max": 4}'
)


# --------------------------------------------------------------------------
# servers
# --------------------------------------------------------------------------
@dataclass
class ServerSpec:
    name: str
    cmd: list[str]
    port: int
    cwd: str = ROOT
    env: dict = field(default_factory=dict)
    # fields added to every request body sent to this server
    request_extra: dict = field(default_factory=dict)


def nanoserve_blocks(args, concurrency: int) -> int:
    """nanoserve's KV pool for a cell, in 16-token blocks per GPU (a
    tensor-parallel rank holds its share of the heads for every block). A
    request needs ceil((prompt+max_tokens)/16) blocks; every slot gets room
    for the workload's longest prompt plus the budget, plus slack for the
    admission gate. vllm_tp_nopc gets the same pool (docs/tp7b_vllm.md)."""
    per_seq = (PROMPT_TOKENS[args.workload] + args.max_tokens + 15) // 16 + 1
    return per_seq * concurrency + 32


def nanoserve_spec(
    args,
    concurrency: int,
    prefix_cache: bool = False,
    tp: int = 1,
    speculative: bool = False,
    prefill_first: bool = False,
    packed: bool = False,
    skip_idle: bool | None = None,
    packed_attn: str = "mask",
    fused_attn: str | None = None,
    graph_prefill: str | None = None,
    gemv_table: str | None = None,
    local_argmax: bool | None = None,
    vocab_head: bool | None = None,
) -> ServerSpec:
    blocks = nanoserve_blocks(args, concurrency)
    engine = args.spec_engine if speculative else args.engine
    cmd = [
        sys.executable,
        "serve.py",
        "--engine",
        engine,
        "--model",
        args.model,
        "--port",
        str(args.nanoserve_port),
        "--max-batch",
        str(concurrency),
        "--num-blocks",
        str(blocks),
        "--max-queue",
        str(4 * concurrency + 8),
    ]
    if args.device:
        cmd += ["--device", args.device]
    if args.dtype:
        cmd += ["--dtype", args.dtype]
    name = f"nanoserve/{engine}"
    if speculative:
        # prompt lookup: --draft-lookup is the n-gram length, --draft-k the
        # longest draft per step (serve.py defaults when unset)
        if args.draft_lookup:
            cmd += ["--draft-lookup", str(args.draft_lookup)]
            name += f"+lookup{args.draft_lookup}"
        if args.draft_k:
            cmd += ["--draft-k", str(args.draft_k)]
            name += f"+k{args.draft_k}"
        if args.spec_lookup:
            cmd += ["--spec-lookup", args.spec_lookup]
            name += f"+{args.spec_lookup}"
    if prefix_cache:
        cmd += ["--prefix-cache"]
        name += "+prefix"
    if prefill_first:
        # NANOSERVE_PREFILL_FIRST (server/engine.py): a burst is admitted
        # without a decode step between its prefills
        name += "+prefill_first"
    # the idle-step skip follows packing unless given on its own
    skip_idle = packed if skip_idle is None else skip_idle
    if packed:
        # NANOSERVE_PACKED_PREFILL and NANOSERVE_SKIP_IDLE_STEP
        # (docs/l4_packed.md)
        # NANOSERVE_PACKED_ATTN=per_prompt: the GEMMs packed, attention per
        # prompt (server/packed_attention.py, docs/l4_pack_attn.md)
        name += (
            "+packed+skip_idle"
            if packed_attn == "mask"
            else (f"+packed_{packed_attn}+skip_idle")
        )
    elif skip_idle:
        # NANOSERVE_SKIP_IDLE_STEP alone: with prefill_first, the engine's
        # default since docs/l4_packed.md#result, unmeasured on a GPU there
        name += "+skip_idle"
    if tp > 1:
        # tensor parallel across tp GPUs (serve.py --tp)
        cmd += ["--tp", str(tp)]
        name += f"+tp{tp}"
    if getattr(args, "quant", None):
        # weight-only int8/int4: compare against a GGUF of the same precision
        # (Q8_0 / Q4_0), not the f16 reference, or the row is not like for like
        cmd += ["--quant", args.quant]
        name += f"+{args.quant}"
    # the rule is set for every nanoserve server, on or off, so one exported
    # into this process cannot turn it on for the server that should be off
    env = {
        "NANOSERVE_PREFILL_FIRST": "1" if prefill_first else "0",
        "NANOSERVE_PACKED_PREFILL": "1" if packed else "0",
        "NANOSERVE_SKIP_IDLE_STEP": "1" if skip_idle else "0",
        "NANOSERVE_PACKED_ATTN": packed_attn,
    }
    if fused_attn is not None:
        # NANOSERVE_FUSED_ATTN for this server alone; unset, the server
        # takes the variable from this process, or the engine's own default
        # (on for the paged fused engines on CUDA, docs/fused_default.md)
        env["NANOSERVE_FUSED_ATTN"] = fused_attn
        name += "+unfused" if fused_attn == "0" else f"+fused{fused_attn}"
    if graph_prefill is not None:
        # NANOSERVE_GRAPH_PREFILL for this server alone; unset, the server
        # takes the variable from this process, or the engine's own default
        # (on for paged_fused_graph and paged_fused_graph_compiled,
        # docs/gprefill_default.md)
        env["NANOSERVE_GRAPH_PREFILL"] = graph_prefill
        name += "+eagerprefill" if graph_prefill == "0" else "+gprefill"
    if gemv_table:
        # the skinny-GEMM dispatch table (server/decode_gemm.py) for this
        # server alone; unset, the server takes the variable from this
        # process (docs/gemv_c1.md's wrapper unsets it, and the scorer reads
        # what each server applied from its info)
        env["NANOSERVE_GEMV_TABLE"] = gemv_table
        name += "+gemv"
    if local_argmax is not None:
        # NANOSERVE_TP_LOCAL_ARGMAX for this server alone (server/tp_argmax.py);
        # unset, the server takes the variable from this process, or its
        # default (on at two ranks)
        env["NANOSERVE_TP_LOCAL_ARGMAX"] = "1" if local_argmax else "0"
        name += "+local_argmax" if local_argmax else "+full_gather"
    if vocab_head is not None:
        # NANOSERVE_TP_VOCAB_HEAD for this server alone (server/tensor_parallel.py);
        # off keeps the LM head replicated on every rank, as before 8658d313
        env["NANOSERVE_TP_VOCAB_HEAD"] = "1" if vocab_head else "0"
        name += "+vocab_head" if vocab_head else "+replicated_head"
    return ServerSpec(name, cmd, args.nanoserve_port, env=env)


def llamacpp_spec(args, concurrency: int) -> ServerSpec:
    # --parallel divides the context among slots; 512 tokens per slot covers
    # the longest prompt plus max_tokens with room to spare
    ctx = max((PROMPT_TOKENS[args.workload] + 384) * concurrency, 2048)
    cmd = [
        args.llama_server,
        "-m",
        args.gguf,
        "--host",
        "127.0.0.1",
        "--port",
        str(args.llama_port),
        "--parallel",
        str(concurrency),
        "--ctx-size",
        str(ctx),
        "--cont-batching",
        "--ignore-eos",
        "--n-gpu-layers",
        "99",
        "--flash-attn",
        "on",
        "--no-webui",
    ]
    # default log verbosity on purpose: the log then records ggml_metal_init,
    # the GPU name and the slot layout, which is the audit trail for "Metal"
    return ServerSpec("llama.cpp/metal", cmd, args.llama_port)


# name suffix of the vLLM row served with the model's generation config
GENCONFIG = "+genconfig"
# vLLM tuned as its own guide says (docs/configuration/optimization.md at
# v0.34.0): "for optimal throughput" more than 8,192 batched tokens, throughput
# mode, and --gpu-memory-utilization left unset
VLLM_TUNED = ("--performance-mode", "throughput", "--max-num-batched-tokens", "16384")


def vllm_spec(
    args,
    concurrency: int,
    speculative: bool = False,
    prefix_cache: bool = True,
    generation_config: str = "vllm",
    tp: int = 1,
    kv_blocks: int | None = None,
    tuned: bool = False,
) -> ServerSpec:
    """vLLM's OpenAI server in its own interpreter (it pins its own torch and
    transformers, so it lives in a separate venv from nanoserve). fp16: the
    T4 has no bf16. --max-num-seqs is the concurrency, like nanoserve's
    --max-batch and llama.cpp's --parallel.

    generation_config "auto" is vLLM's own default and how this file launched
    it before the flag below was added: the server then decodes with the
    model's generation_config.json. That row (vllm/cuda+genconfig) exists to
    measure what those defaults cost vLLM; it is not a row to compare
    nanoserve against."""
    cmd = [
        args.vllm_python,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        args.model,
        "--host",
        "127.0.0.1",
        "--port",
        str(args.vllm_port),
        "--dtype",
        "float16",
        "--max-num-seqs",
        str(concurrency),
        "--max-model-len",
        "2048",
        "--gpu-memory-utilization",
        str(args.vllm_gpu_mem),
        "--seed",
        "0",
        # Without this the server takes its sampling defaults from the
        # model's generation_config.json (vLLM 0.8.0 and later). For
        # Qwen2.5-*-Instruct that file sets repetition_penalty 1.1, which
        # stays on at temperature 0: vLLM then decodes something other than
        # the plain greedy nanoserve runs, and pays for the penalty on every
        # step (bench.served_text_probe is the check that found it).
        "--generation-config",
        generation_config,
    ]
    if tuned:
        i = cmd.index("--gpu-memory-utilization")
        cmd[i : i + 2] = VLLM_TUNED
    if tp > 1:
        # tensor parallel across tp GPUs, as serve.py --tp
        cmd += ["--tensor-parallel-size", str(tp)]
    if kv_blocks is not None:
        # a KV pool of exactly this many 16-token blocks per GPU, nanoserve's
        # for the same cell, instead of what --gpu-memory-utilization leaves
        cmd += ["--block-size", "16", "--num-gpu-blocks-override", str(kv_blocks)]
    if not prefix_cache:
        # vLLM caches prefixes by default, so a prompt it has served before
        # skips most of its prefill; off, every request prefills in full, as
        # nanoserve's spec_graph does
        cmd += ["--no-enable-prefix-caching"]
    # The same thing said in every request: a request's own field overrides a
    # server default, so plain greedy does not rest on the launch flag alone.
    # The genconfig row sends nothing extra: its defaults are what it measures.
    extra = {"repetition_penalty": 1.0} if generation_config == "vllm" else {}
    if speculative:
        # n-gram prompt lookup (vLLM's --speculative-config JSON)
        cmd += ["--speculative-config", args.vllm_spec_config]
        name = "vllm/cuda+ngram" + ("" if prefix_cache else "-nopc")
        return ServerSpec(name, cmd, args.vllm_port, request_extra=extra)
    name = "vllm/cuda" + ("" if generation_config == "vllm" else GENCONFIG)
    name += "+tuned" if tuned else ""
    if tp > 1:
        name += f"+tp{tp}"
    if kv_blocks is not None:
        name += f"+kv{kv_blocks}"
    return ServerSpec(name, cmd, args.vllm_port, request_extra=extra)


def vllm_tp_nopc_spec(args, concurrency: int) -> ServerSpec:
    """vLLM on --tp GPUs with nanoserve's KV pool for the cell and no prefix
    cache: the vLLM arm against nanoserve_default_tp, which has none either
    (docs/tp7b_vllm.md)."""
    spec = vllm_spec(
        args,
        concurrency,
        prefix_cache=False,
        tp=args.tp,
        kv_blocks=nanoserve_blocks(args, concurrency),
    )
    spec.name += "-nopc"
    return spec


SPEC_COUNTER_PREFIXES = ("nanoserve_spec_", "vllm:spec_decode_")


def parse_spec_counters(text: str) -> dict[str, float]:
    """Prometheus text -> {metric name: value} for the speculation counters,
    summed over label sets (vLLM labels each series with the model name).
    Histogram buckets and _created timestamps are dropped."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        if not line.startswith(SPEC_COUNTER_PREFIXES):
            continue
        head, _, val = line.rpartition(" ")
        name = head.split("{", 1)[0].strip()
        if name.endswith(("_bucket", "_created")):
            continue
        try:
            out[name] = out.get(name, 0.0) + float(val)
        except ValueError:
            continue
    return out


def counter_delta(before: dict, after: dict) -> dict[str, float]:
    """after - before per counter (the timed runs only, not the warm-up)."""
    return {k: after[k] - before.get(k, 0.0) for k in sorted(after)}


# pids of the processes this harness owns (itself and the servers it starts),
# so that "foreign" means everything else, by pid rather than by name: Ollama's
# runner is also called llama-server
OUR_PIDS: set[int] = {os.getpid()}


class Server:
    def __init__(self, spec: ServerSpec, log_path: str):
        self.spec = spec
        self.log_path = log_path
        self.proc: subprocess.Popen | None = None
        self.info: dict | None = None
        # seconds from launch until GET /v1/models answered 200
        self.ready_s: float | None = None

    def __enter__(self):
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
        self._log = open(self.log_path, "ab")
        env = dict(os.environ, **self.spec.env)
        self.proc = subprocess.Popen(
            self.spec.cmd,
            cwd=self.spec.cwd,
            stdout=self._log,
            stderr=subprocess.STDOUT,
            env=env,
        )
        OUR_PIDS.add(self.proc.pid)
        self.wait_ready()
        self.info = self.fetch_info()
        return self

    def fetch_info(self) -> dict | None:
        """nanoserve's GET /info: the effective device and dtype, recorded
        per cell (vLLM and llama.cpp answer 404; their precision is in cmd)."""
        try:
            c = http.client.HTTPConnection("127.0.0.1", self.spec.port, timeout=5)
            c.request("GET", "/info")
            r = c.getresponse()
            body = r.read()
            c.close()
            return json.loads(body) if r.status == 200 else None
        except (OSError, ValueError):
            return None

    def spec_counters(self) -> dict[str, float]:
        """The speculation counters of GET /metrics (nanoserve_spec_*,
        vllm:spec_decode_*), summed over label sets. Empty when the server has
        none or the scrape fails."""
        try:
            c = http.client.HTTPConnection("127.0.0.1", self.spec.port, timeout=10)
            c.request("GET", "/metrics")
            r = c.getresponse()
            body = r.read().decode(errors="replace")
            c.close()
        except OSError:
            return {}
        return parse_spec_counters(body) if r.status == 200 else {}

    def wait_ready(self, timeout: float | None = None):
        # a 7B start (model load, inductor compile, graph capture per bucket)
        # can need more than the default; NANOSERVE_READY_TIMEOUT raises it
        if timeout is None:
            timeout = float(os.environ.get("NANOSERVE_READY_TIMEOUT", "600"))
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < timeout:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"{self.spec.name} exited with {self.proc.returncode} before it was ready; see {self.log_path}"
                )
            try:
                c = http.client.HTTPConnection("127.0.0.1", self.spec.port, timeout=2)
                c.request("GET", "/v1/models")
                r = c.getresponse()
                r.read()
                c.close()
                if r.status == 200:
                    self.ready_s = time.perf_counter() - t0
                    return
            except OSError:
                pass
            time.sleep(0.5)
        raise RuntimeError(
            f"{self.spec.name} did not become ready in {timeout}s; see {self.log_path}"
        )

    def __exit__(self, *exc):
        if self.proc:
            OUR_PIDS.discard(self.proc.pid)
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self._log.close()


# --------------------------------------------------------------------------
# client
# --------------------------------------------------------------------------
@dataclass
class Sample:
    idx: int
    prompt_id: int
    t_send: float
    t_first: float | None
    t_end: float
    completion_tokens: int
    prompt_tokens: int | None
    finish_reason: str | None
    error: str | None = None
    # sha1 of the streamed text, so two servers' outputs for the same prompt
    # can be compared (speculation must not change a greedy answer) without
    # storing the text
    text_sha: str | None = None
    # the text itself, kept only with --save-texts (the correctness gate of
    # docs/tp7b_vllm.md compares where two servers' texts part)
    text: str | None = None

    @property
    def ttft(self) -> float:
        return (self.t_first if self.t_first is not None else self.t_end) - self.t_send

    @property
    def tpot(self) -> float | None:
        if self.t_first is None or self.completion_tokens < 2:
            return None
        return (self.t_end - self.t_first) / (self.completion_tokens - 1)


def one_request(
    port: int,
    model: str,
    prompt: str,
    max_tokens: int,
    idx: int,
    prompt_id: int,
    timeout: float,
    extra: dict | None = None,
    keep_text: bool = False,
) -> Sample:
    body = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "ignore_eos": True,
            **(extra or {}),
        }
    )
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    t_send = time.perf_counter()
    t_first = None
    n_pieces = 0
    pieces: list[str] = []
    usage = None
    finish = None
    err = None
    try:
        conn.request(
            "POST", "/v1/completions", body, {"Content-Type": "application/json"}
        )
        resp = conn.getresponse()
        if resp.status != 200:
            err = f"HTTP {resp.status}: {resp.read()[:200]!r}"
        else:
            for raw in resp:
                line = raw.strip()
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    break
                try:
                    obj = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                if obj.get("usage"):
                    usage = obj["usage"]
                for ch in obj.get("choices") or []:
                    text = ch.get("text")
                    if text is None and "delta" in ch:
                        text = ch["delta"].get("content")
                    if text:
                        n_pieces += 1
                        pieces.append(text)
                        if t_first is None:
                            t_first = time.perf_counter()
                    if ch.get("finish_reason"):
                        finish = ch["finish_reason"]
    except (OSError, http.client.HTTPException) as e:
        err = f"{type(e).__name__}: {e}"
    finally:
        t_end = time.perf_counter()
        conn.close()
    ctoks = (
        usage["completion_tokens"]
        if usage and "completion_tokens" in usage
        else n_pieces
    )
    ptoks = usage.get("prompt_tokens") if usage else None
    sha = hashlib.sha1("".join(pieces).encode()).hexdigest() if err is None else None
    text = "".join(pieces) if keep_text and err is None else None
    return Sample(
        idx, prompt_id, t_send, t_first, t_end, ctoks, ptoks, finish, err, sha, text
    )


def closed_loop(
    port: int,
    model: str,
    concurrency: int,
    n_requests: int,
    max_tokens: int,
    timeout: float,
    prompts: list[str] = PROMPTS,
    extra: dict | None = None,
    keep_text: bool = False,
) -> tuple[list[Sample], float]:
    """C workers, each one request at a time, until n_requests are done.
    `extra` is added to every request body (ServerSpec.request_extra)."""
    samples: list[Sample] = []
    lock = threading.Lock()
    counter = {"next": 0}

    def worker():
        while True:
            with lock:
                i = counter["next"]
                if i >= n_requests:
                    return
                counter["next"] = i + 1
            pid = i % len(prompts)
            s = one_request(
                port, model, prompts[pid], max_tokens, i, pid, timeout, extra, keep_text
            )
            with lock:
                samples.append(s)

    t0 = time.perf_counter()
    threads = [threading.Thread(target=worker, daemon=True) for _ in range(concurrency)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0
    samples.sort(key=lambda s: s.idx)
    return samples, wall


# --------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------
@dataclass
class RunResult:
    run: int
    wall: float
    load_1m_before: float
    load_1m_after: float
    foreign_cpu: list  # [(command, %cpu)] of other processes above 20% before the run
    foreign_mem: list  # [(command, MB)] of other processes above 1 GB resident
    swap_used_mb: float  # vm.swapusage before the run
    mem_available_mb: float  # free + inactive pages before the run
    requests: int
    errors: int
    completion_tokens: int
    tokens_per_s: float
    ttft_p50_ms: float
    ttft_p99_ms: float
    tpot_p50_ms: float
    samples: list[dict]
    gpu: dict | None = None  # gpu_state() before the run
    gpu_during: dict | None = None  # GpuWatch.summary() over the run


def own_tree(roots: set[int], pid_ppid: list[tuple[int, int]]) -> set[int]:
    """roots plus every descendant: a server's worker processes are the
    server (vLLM runs its engine in a child, VLLM::EngineCore)."""
    children: dict[int, list[int]] = {}
    for pid, ppid in pid_ppid:
        children.setdefault(ppid, []).append(pid)
    seen, stack = set(roots), list(roots)
    while stack:
        for c in children.get(stack.pop(), []):
            if c not in seen:
                seen.add(c)
                stack.append(c)
    return seen


def gpu_state() -> dict | None:
    """SM clock, temperature and power of GPU 0 before a run (nvidia-smi),
    so a throttling T4 is visible next to its numbers. None without one."""
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=clocks.sm,temperature.gpu,power.draw,clocks_throttle_reasons.active",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        )
        sm, temp, power, reasons = [x.strip() for x in out.splitlines()[0].split(",")]
        return {
            "sm_mhz": float(sm),
            "temp_c": float(temp),
            "power_w": float(power),
            "throttle": reasons,
        }
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


# The bits of nvidia-smi's clocks_throttle_reasons.active: NVML's
# nvmlClocksEventReason* / nvmlClocksThrottleReason* values, as defined in
# NVIDIA's nvml.h (vendored in NVIDIA/go-nvml at gen/nvml/nvml.h).
THROTTLE_REASONS = {
    0x1: "gpu_idle",
    0x2: "applications_clocks",
    0x4: "sw_power_cap",
    0x8: "hw_slowdown",
    0x10: "sync_boost",
    0x20: "sw_thermal",
    0x40: "hw_thermal",
    0x80: "hw_power_brake",
    0x100: "display_clocks",
    0x200: "board_limit",
    0x400: "reliability",
}


def throttle_mask(text: str) -> int | None:
    """The reasons bitmask from nvidia-smi's text ("0x0000000000000004");
    None for anything else ("[N/A]", "Not Supported")."""
    try:
        return int(text, 16) if text.strip().lower().startswith("0x") else None
    except ValueError:
        return None


def throttle_names(mask: int) -> list[str]:
    """The reasons set in `mask`, by name; an unknown bit by its hex value."""
    names = [n for bit, n in THROTTLE_REASONS.items() if mask & bit]
    rest = mask & ~sum(THROTTLE_REASONS)
    return names + ([f"0x{rest:x}"] if rest else [])


class GpuWatch:
    """gpu_state() every `interval` seconds while a run is in flight.

    gpu_state() before a run reads an idle card: a T4 then shows its idle
    clock (585 MHz) and no throttle reason, whatever it does under load.
    Sampled during the run, the SM clock, temperature, power and throttle
    reasons show whether the card slowed while it was measured. Without
    nvidia-smi (and no `read` given) nothing runs and summary() is None."""

    def __init__(self, interval: float = 0.5, read=None):
        self.interval = interval
        self._read = read
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _poll(self) -> None:
        while True:
            s = (self._read or gpu_state)()
            if s:
                # when it was read, on the clock the caller times with
                self.samples.append({**s, "t": time.perf_counter()})
            if self._stop.wait(self.interval):
                return

    def __enter__(self):
        if self._read is not None or shutil.which("nvidia-smi"):
            self._thread = threading.Thread(target=self._poll, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread:
            self._thread.join()

    def summary_between(self, t0: float, t1: float) -> dict | None:
        """summary() of the samples read between t0 and t1 (perf_counter),
        e.g. a run's timed part without the setup before it; None if none
        fell inside."""
        inside = [x for x in self.samples if t0 <= x["t"] <= t1]
        return self.summary(inside) if inside else None

    def summary(self, samples: list[dict] | None = None) -> dict | None:
        s = self.samples if samples is None else samples
        if not s:
            return None
        sm = [x["sm_mhz"] for x in s]
        power = [x["power_w"] for x in s]
        masks = [throttle_mask(x.get("throttle", "")) for x in s]
        known = [m for m in masks if m is not None]
        seen = 0
        for m in known:
            seen |= m
        # idle is not a slowdown: count the samples with any other reason
        slowed = [m for m in known if m & ~0x1]
        return {
            "n": len(s),
            "sm_mhz_min": min(sm),
            "sm_mhz_mean": statistics.fmean(sm),
            "sm_mhz_max": max(sm),
            "temp_c_max": max(x["temp_c"] for x in s),
            "power_w_mean": statistics.fmean(power),
            "power_w_max": max(power),
            "throttle_seen": throttle_names(seen),
            "throttle_share": len(slowed) / len(known) if known else None,
        }


def foreign_processes(
    min_cpu: float = 20.0, min_mem_mb: float = 1024.0, ps_output: str | None = None
) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
    """Other processes above min_cpu percent CPU, and other processes above
    min_mem_mb resident. Recorded before every run: the load average lags a
    minute and says nothing about GPU users such as mediaanalysisd, which
    cost nanoserve a 5x slowdown in one session without pushing load above
    3; and a second model server (an Ollama runner with a 3B model on the
    GPU, 2 GB resident on a 16 GB box) collapsed nanoserve at concurrency 32
    from 295 to 58 tok/s while load stayed under 4. Ours is decided by pid,
    not name: Ollama's runner is also called llama-server. ps_output, the
    text of `ps -Ao pid,ppid,pcpu,rss,comm`, replaces the live table (tests:
    a live table changes between two reads)."""
    if ps_output is None:
        try:
            ps_output = subprocess.check_output(
                ["ps", "-Ao", "pid,ppid,pcpu,rss,comm"], text=True
            )
        except (OSError, subprocess.CalledProcessError):
            return [], []
    out = ps_output
    procs = []
    for line in out.splitlines()[1:]:
        parts = line.strip().split(None, 4)
        if len(parts) != 5:
            continue
        try:
            pid, ppid = int(parts[0]), int(parts[1])
            cpu, rss_kb = float(parts[2]), float(parts[3])
        except ValueError:
            continue
        procs.append((pid, ppid, cpu, rss_kb, parts[4]))
    ours = own_tree(OUR_PIDS, [(p[0], p[1]) for p in procs])
    cpu_hogs, mem_hogs = [], []
    for pid, _, cpu, rss_kb, comm in procs:
        if pid in ours:
            continue
        name = os.path.basename(comm)
        if cpu >= min_cpu:
            cpu_hogs.append((name, cpu))
        if rss_kb / 1024 >= min_mem_mb:
            mem_hogs.append((name, round(rss_kb / 1024)))
    cpu_hogs.sort(key=lambda x: -x[1])
    mem_hogs.sort(key=lambda x: -x[1])
    return cpu_hogs, mem_hogs


def memory_state() -> tuple[float, float]:
    """(swap used MB, available MB = free + inactive pages) on macOS; zeros elsewhere."""
    swap = avail = 0.0
    try:
        out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True)
        # total = 13312.00M  used = 12145.00M  free = 1167.00M  (encrypted)
        swap = float(out.split("used =")[1].split("M")[0])
    except (OSError, subprocess.CalledProcessError, IndexError, ValueError):
        pass
    try:
        out = subprocess.check_output(["vm_stat"], text=True)
        page = float(out.splitlines()[0].split("of ")[1].split()[0])
        pages = 0.0
        for line in out.splitlines()[1:]:
            key, _, val = line.partition(":")
            if key.strip() in ("Pages free", "Pages inactive", "Pages speculative"):
                pages += float(val.strip().rstrip("."))
        avail = pages * page / 2**20
    except (OSError, subprocess.CalledProcessError, IndexError, ValueError):
        pass
    return swap, avail


def memory_free_pct() -> float | None:
    """System-wide free memory percentage: macOS `memory_pressure` (what the
    kernel itself counts as reclaimable), else MemAvailable / MemTotal from
    /proc/meminfo. None when neither is available."""
    try:
        out = subprocess.check_output(["memory_pressure"], text=True, timeout=30)
        for line in out.splitlines():
            if "free percentage" in line:
                return float(line.rsplit(":", 1)[1].strip().rstrip("%"))
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    try:
        info = {}
        with open("/proc/meminfo") as f:
            for line in f:
                k, _, v = line.partition(":")
                info[k] = float(v.split()[0])
        return 100.0 * info["MemAvailable"] / info["MemTotal"]
    except (OSError, KeyError, ValueError, ZeroDivisionError):
        return None


def swapouts_count() -> int | None:
    """Pages swapped out since boot: macOS `vm_stat` "Swapouts", else Linux
    /proc/vmstat pswpout. None when neither is readable."""
    try:
        out = subprocess.check_output(["vm_stat"], text=True, timeout=10)
        for line in out.splitlines():
            if line.startswith("Swapouts:"):
                return int(line.split()[-1].rstrip("."))
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    try:
        with open("/proc/vmstat") as f:
            for line in f:
                k, _, v = line.partition(" ")
                if k == "pswpout":
                    return int(v)
    except (OSError, ValueError):
        pass
    return None


def settle_swapouts(
    window_s: float,
    timeout_s: float,
    label: str,
    read=swapouts_count,
    sleep=time.sleep,
    clock=time.monotonic,
) -> dict:
    """Wait for a window of window_s seconds with no swap-outs, giving up after
    timeout_s (a window starts only before the timeout). A fresh server's load
    can page for a while after it answers; timing it then measures the pager.
    Fails closed when the counter cannot be read."""
    t0 = clock()
    windows: list[int] = []
    while clock() - t0 < timeout_s:
        a = read()
        sleep(window_s)
        b = read()
        if a is None or b is None:
            return {
                "settled": False,
                "reason": "the swap-out counter could not be read",
                "windows": windows,
                "waited_s": round(clock() - t0, 1),
            }
        windows.append(b - a)
        print(
            f"    settle before {label}: swap-outs +{b - a} in {window_s:.0f}s",
            flush=True,
        )
        if b == a:
            return {
                "settled": True,
                "windows": windows,
                "waited_s": round(clock() - t0, 1),
            }
    return {
        "settled": False,
        "reason": f"no {window_s:.0f}s window with 0 swap-outs within {timeout_s:.0f}s",
        "windows": windows,
        "waited_s": round(clock() - t0, 1),
    }


def wait_quiet(
    max_load: float, max_cpu: float, max_mem_mb: float, max_wait: float, label: str
) -> float:
    """Block until the load average is under max_load, no foreign process is
    above max_cpu and none holds max_mem_mb or more, for 10 consecutive
    seconds, or max_wait elapses. Returns the seconds waited. mediaanalysisd
    (Photos), sibling benchmarks and an idle Ollama model all come and go;
    waiting them out is cheaper than throwing a run away."""
    t0 = time.perf_counter()
    quiet_since = None
    while time.perf_counter() - t0 < max_wait:
        load = os.getloadavg()[0]
        cpu_hogs, mem_hogs = foreign_processes()
        busy = [f for f in cpu_hogs if f[1] >= max_cpu] + [
            f for f in mem_hogs if f[1] >= max_mem_mb
        ]
        if load <= max_load and not busy:
            if quiet_since is None:
                quiet_since = time.perf_counter()
            elif time.perf_counter() - quiet_since >= 10:
                return time.perf_counter() - t0
        else:
            if quiet_since is None and time.perf_counter() - t0 < 1:
                print(
                    f"    waiting for a quiet machine before {label}: load {load:.1f} busy {busy}",
                    flush=True,
                )
            quiet_since = None
        time.sleep(2)
    print(
        f"    gave up waiting after {max_wait:.0f}s; running anyway (will be flagged)",
        flush=True,
    )
    return time.perf_counter() - t0


def summarize(
    run: int,
    samples: list[Sample],
    wall: float,
    load_before: float,
    load_after: float,
    foreign: list,
    foreign_mem: list,
    swap_used_mb: float,
    mem_available_mb: float,
) -> RunResult:
    ok = [s for s in samples if s.error is None]
    toks = sum(s.completion_tokens for s in ok)
    ttft = [s.ttft * 1e3 for s in ok]
    tpot = [s.tpot * 1e3 for s in ok if s.tpot is not None]
    return RunResult(
        run=run,
        wall=wall,
        load_1m_before=load_before,
        load_1m_after=load_after,
        foreign_cpu=foreign,
        foreign_mem=foreign_mem,
        swap_used_mb=swap_used_mb,
        mem_available_mb=mem_available_mb,
        requests=len(samples),
        errors=len(samples) - len(ok),
        completion_tokens=toks,
        tokens_per_s=toks / wall if wall > 0 else 0.0,
        ttft_p50_ms=pct(ttft, 50),
        ttft_p99_ms=pct(ttft, 99),
        tpot_p50_ms=pct(tpot, 50),
        samples=[asdict(s) for s in samples],
    )


@dataclass
class Cell:
    server: str
    concurrency: int
    n_requests: int
    runs: list[RunResult]
    cmd: list[str]
    info: dict | None = None
    # speculation counters over the timed runs (GET /metrics after minus before)
    spec: dict | None = None
    # fields added to every request body (ServerSpec.request_extra)
    request_extra: dict | None = None
    # what happened between warmup and run 0: the swap-out settle, and the swap
    # used that the growth abort counts from
    pre_run: dict | None = None
    # seconds the server took to answer GET /v1/models after launch
    ready_s: float | None = None

    def stat(self, key: str) -> tuple[float, float, float]:
        xs = [getattr(r, key) for r in self.runs]
        return statistics.fmean(xs), min(xs), max(xs)

    @property
    def spread_pct(self) -> float:
        """(max - min) / mean of tokens/s across runs, in percent."""
        m, lo, hi = self.stat("tokens_per_s")
        return (hi - lo) / m * 100 if m else 0.0


def fmt_range(m: float, lo: float, hi: float, nd: int = 1) -> str:
    if lo == hi:
        return f"{m:.{nd}f}"
    return f"{m:.{nd}f} ({lo:.{nd}f}–{hi:.{nd}f})"


def verdict(ours: Cell, ref: Cell) -> str:
    """Ratio of mean tokens/s plus whether the min-max ranges overlap."""
    om, olo, ohi = ours.stat("tokens_per_s")
    rm, rlo, rhi = ref.stat("tokens_per_s")
    ratio = om / rm * 100 if rm else 0.0
    overlap = olo <= rhi and rlo <= ohi
    return f"{ratio:.0f}%" + (" (within noise)" if overlap else "")


def render_table(cells: list[Cell], reference: str | None) -> str:
    by_c: dict[int, dict[str, Cell]] = {}
    for c in cells:
        by_c.setdefault(c.concurrency, {})[c.server] = c
    head = "| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms |"
    sep = "|---|---|---|---|---|---|"
    if reference:
        head += " vs reference |"
        sep += "---|"
    rows = [head, sep]
    for C in sorted(by_c):
        ref = by_c[C].get(reference) if reference else None
        for name, cell in sorted(by_c[C].items(), key=lambda kv: kv[0] != reference):
            tps = fmt_range(*cell.stat("tokens_per_s"))
            p50 = fmt_range(*cell.stat("ttft_p50_ms"), 0)
            p99 = fmt_range(*cell.stat("ttft_p99_ms"), 0)
            tpot = fmt_range(*cell.stat("tpot_p50_ms"), 1)
            row = f"| {C} | {name} | {tps} | {p50} | {p99} | {tpot} |"
            if reference:
                row += (
                    (" reference |" if cell is ref else f" {verdict(cell, ref)} |")
                    if ref
                    else " – |"
                )
            rows.append(row)
    return "\n".join(rows)


def trip_reasons(r: RunResult, args) -> list[str]:
    """Why a run counts as contended, naming the process: 'load 5.1',
    'raft_sim 199.6% CPU', 'llama-server 2037 MB resident'."""
    why = []
    if r.load_1m_before > args.max_load:
        why.append(f"load {r.load_1m_before:.1f}")
    why += [
        f"{name} {cpu:.1f}% CPU"
        for name, cpu in r.foreign_cpu
        if cpu >= args.max_foreign_cpu
    ]
    why += [
        f"{name} {mb:.0f} MB resident"
        for name, mb in r.foreign_mem
        if mb >= args.max_foreign_mem_mb
    ]
    return why


def preflight(args) -> str | None:
    """Reason the table must not start at all, or None. A machine that is
    already swapping or hosting another model server cannot give either
    server the whole GPU, and waiting between runs will not fix it."""
    swap_mb, avail_mb = memory_state()
    _, mem_hogs = foreign_processes()
    big = [(n, mb) for n, mb in mem_hogs if mb >= args.refuse_foreign_mem_gb * 1024]
    if big:
        return (
            f"another process holds {args.refuse_foreign_mem_gb:.0f} GB or more resident: "
            f"{big}; stop it (a second model server such as Ollama) and rerun"
        )
    free = memory_free_pct()
    if free is not None and free < args.min_free_pct:
        return (
            f"memory_pressure shows {free:.0f}% free (need {args.min_free_pct:.0f}%); "
            "the machine is short of memory. Quit the large processes and rerun"
        )
    if args.max_swap_gb > 0 and swap_mb > args.max_swap_gb * 1024:
        return (
            f"swap in use is {swap_mb / 1024:.1f} GB (limit {args.max_swap_gb:.0f} GB, "
            f"available memory {avail_mb / 1024:.1f} GB); the machine is already paging. "
            "Quit the large processes, wait for swap to drain, or pass --max-swap-gb 0"
        )
    return None


def best_vs_best(cells: list[Cell]) -> list[str]:
    """Per concurrency, the fastest nanoserve row against the fastest vLLM
    row (by mean tokens/s): the comparison that counts when vLLM is served
    in more than one configuration. Empty without both."""
    by_c: dict[int, list[Cell]] = {}
    for c in cells:
        by_c.setdefault(c.concurrency, []).append(c)
    lines = []
    for C in sorted(by_c):
        ours = [c for c in by_c[C] if c.server.startswith("nanoserve")]
        # vLLM under the model's generation config decodes something else
        refs = [
            c
            for c in by_c[C]
            if c.server.startswith("vllm") and not c.server.endswith(GENCONFIG)
        ]
        if not ours or not refs:
            continue
        o = max(ours, key=lambda c: c.stat("tokens_per_s")[0])
        r = max(refs, key=lambda c: c.stat("tokens_per_s")[0])
        lines.append(
            f"Best against best, concurrency {C}: {o.server} / {r.server} = {verdict(o, r)} "
            "of mean tokens/s."
        )
    return lines


# (draft tokens, accepted tokens) counter names per server family
SPEC_KEYS = (
    ("nanoserve_spec_draft_tokens_total", "nanoserve_spec_accepted_tokens_total"),
    (
        "vllm:spec_decode_num_draft_tokens_total",
        "vllm:spec_decode_num_accepted_tokens_total",
    ),
)


def spec_lines(cells: list[Cell]) -> list[str]:
    """Draft acceptance per speculative cell, over the timed runs: accepted
    over drafted, and the share of output tokens that came from an accepted
    draft (comparable across servers, whose step counters differ)."""
    lines = []
    for c in cells:
        if not c.spec:
            continue
        for dk, ak in SPEC_KEYS:
            if dk in c.spec and ak in c.spec:
                drafted, accepted = c.spec[dk], c.spec[ak]
                out = sum(r.completion_tokens for r in c.runs)
                rate = accepted / drafted * 100 if drafted else 0.0
                share = accepted / out * 100 if out else 0.0
                lines.append(
                    f"Speculation, {c.server} concurrency {c.concurrency}: "
                    f"{accepted:.0f} of {drafted:.0f} drafted tokens accepted ({rate:.1f}%); "
                    f"{share:.1f}% of the {out} output tokens came from accepted drafts."
                )
    return lines


def texts_by_prompt(cell: Cell) -> dict[int, set[str]]:
    """prompt id -> the distinct output-text hashes over every run."""
    out: dict[int, set[str]] = {}
    for r in cell.runs:
        for smp in r.samples:
            sha = smp.get("text_sha")
            if sha and not smp.get("error"):
                out.setdefault(smp["prompt_id"], set()).add(sha)
    return out


def agreement(a: Cell, b: Cell) -> tuple[int, int]:
    """(prompts whose output text was the same on both servers in every run,
    prompts both servers answered)."""
    ta, tb = texts_by_prompt(a), texts_by_prompt(b)
    common = sorted(set(ta) & set(tb))
    same = sum(1 for k in common if len(ta[k]) == 1 and ta[k] == tb[k])
    return same, len(common)


def agreement_lines(cells: list[Cell]) -> list[str]:
    """Greedy output agreement between every pair of servers at the same
    concurrency. Speculation is exact under greedy, so a speculative server
    should match its own non-speculative engine on every prompt; across
    implementations fp16 kernels may differ and a mismatch there is expected."""
    by_c: dict[int, list[Cell]] = {}
    for c in cells:
        if texts_by_prompt(c):
            by_c.setdefault(c.concurrency, []).append(c)
    lines = []
    for C in sorted(by_c):
        row = by_c[C]
        pairs = [
            f"{row[i].server} vs {row[j].server} {'%d/%d' % agreement(row[i], row[j])}"
            for i in range(len(row))
            for j in range(i + 1, len(row))
        ]
        if pairs:
            lines.append(
                f"Output agreement, concurrency {C} (prompts with identical text in every run): "
                + "; ".join(pairs)
                + "."
            )
    return lines


def gpu_lines(cells: list[Cell]) -> list[str]:
    """The GPU as sampled during the runs: the SM clock's range and the
    throttle reasons seen. Nothing when no run was sampled."""
    during = [r.gpu_during for c in cells for r in c.runs if r.gpu_during]
    if not during:
        return []
    seen = sorted({n for d in during for n in d["throttle_seen"]} - {"gpu_idle"})
    slowed = sum(1 for d in during if d["throttle_share"])
    return [
        f"GPU during the runs ({len(during)} sampled): SM clock "
        f"{min(d['sm_mhz_min'] for d in during):.0f} to "
        f"{max(d['sm_mhz_max'] for d in during):.0f} MHz, at most "
        f"{max(d['temp_c_max'] for d in during):.0f} C; "
        + (
            f"a throttle reason other than idle in {slowed} run(s): {', '.join(seen)}."
            if seen
            else "no throttle reason other than idle."
        )
    ]


def render_footer(cells: list[Cell], reference: str | None, runs: int, args) -> str:
    lines = []
    ref_cells = [c for c in cells if c.server == reference]
    if ref_cells:
        worst = max(ref_cells, key=lambda c: c.spread_pct)
        lines.append(
            f"Noise floor: the reference against itself spreads up to {worst.spread_pct:.1f}% of its mean "
            f"tokens/s across {runs} runs (worst cell: concurrency {worst.concurrency}). "
            'A ratio is marked "within noise" when the two servers\' min–max ranges overlap.'
        )
    tok_warn = []
    by_c: dict[int, dict[str, Cell]] = {}
    for c in cells:
        by_c.setdefault(c.concurrency, {})[c.server] = c
    for C, d in by_c.items():
        counts = {
            n: statistics.fmean(r.completion_tokens for r in c.runs)
            for n, c in d.items()
        }
        if len(counts) > 1:
            lo, hi = min(counts.values()), max(counts.values())
            if hi and (hi - lo) / hi > 0.01:
                tok_warn.append(
                    f"concurrency {C}: completion tokens differ across servers by more than 1% ({counts})"
                )
    busy = [
        (c.server, c.concurrency, r.run, r.load_1m_before)
        for c in cells
        for r in c.runs
        if r.load_1m_before > args.max_load
        or any(cpu >= args.max_foreign_cpu for _, cpu in r.foreign_cpu)
        or any(mb >= args.max_foreign_mem_mb for _, mb in r.foreign_mem)
    ]
    if busy:
        worst = max(busy, key=lambda b: b[3])
        lines.append(
            f"CONTENTION: {len(busy)} run(s) started with a 1-minute load average above "
            f"{args.max_load:.0f}, with another process above {args.max_foreign_cpu:.0f}% CPU, "
            f"or with another process holding {args.max_foreign_mem_mb / 1024:.0f} GB or more "
            f"(worst load {worst[3]:.1f} before {worst[0]} concurrency {worst[1]} run {worst[2]}). "
            "Another process was using the machine; these numbers are not a clean measurement "
            "and must not go in the README. Tripped by:"
        )
        for c in cells:
            for r in c.runs:
                why = trip_reasons(r, args)
                if why:
                    lines.append(
                        f"- {c.server} concurrency {c.concurrency} run {r.run}: {'; '.join(why)}"
                    )
    elif all(
        r.load_1m_before == 0 and r.mem_available_mb == 0 for c in cells for r in c.runs
    ):
        # a sandbox (gVisor on Modal) reports a load of 0 and no available
        # memory: that is the readings hidden, not a quiet machine
        lines.append(
            "Machine state unknown: every run read a 1-minute load average of 0 and "
            "0 MB available, which is what a sandbox that hides them reports, so "
            "these files do not show the machine was quiet."
        )
    else:
        lines.append(
            f"Machine was quiet: every run started with a 1-minute load average at or below "
            f"{args.max_load:.0f} (max {max(r.load_1m_before for c in cells for r in c.runs):.1f}) "
            f"and no other process above {args.max_foreign_cpu:.0f}% CPU or holding "
            f"{args.max_foreign_mem_mb / 1024:.0f} GB or more (swap used at most "
            f"{max(r.swap_used_mb for c in cells for r in c.runs) / 1024:.1f} GB)."
        )
    lines += gpu_lines(cells)
    lines += best_vs_best(cells)
    lines += spec_lines(cells)
    lines += agreement_lines(cells)
    errs = sum(r.errors for c in cells for r in c.runs)
    if errs:
        lines.append(
            f"{errs} request(s) errored; they count toward wall time and are excluded from the percentiles."
        )
    if tok_warn:
        lines.append("Token-count check failed: " + "; ".join(tok_warn))
    else:
        lines.append(
            f"Token-count check passed: every run generated max_tokens={args.max_tokens} per request on every server."
        )
    return "\n".join(lines)


# --------------------------------------------------------------------------
# environment
# --------------------------------------------------------------------------
def _sysctl(key: str) -> str | None:
    try:
        return subprocess.check_output(["sysctl", "-n", key], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _first_line(cmd: list[str]) -> str | None:
    try:
        out = subprocess.run(
            cmd, check=False, capture_output=True, text=True, timeout=60
        )
        lines = (out.stdout or out.stderr).strip().splitlines()
        return lines[-1].strip() if lines and out.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def _gpus() -> str | None:
    """Every visible GPU ("2x Tesla T4, 15360 MiB, 580.x" when identical)."""
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    lines = [x.strip() for x in out.splitlines() if x.strip()]
    if not lines:
        return None
    if len(set(lines)) == 1:
        return lines[0] if len(lines) == 1 else f"{len(lines)}x {lines[0]}"
    return "; ".join(lines)


def _meminfo_gb() -> float | None:
    try:
        with open("/proc/meminfo") as f:
            kb = float(f.readline().split()[1])
        return kb / 2**20
    except (OSError, IndexError, ValueError):
        return None


def environment(args) -> dict:
    env = {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "chip": _sysctl("machdep.cpu.brand_string") or platform.processor() or None,
        "cores": _sysctl("hw.ncpu") or os.cpu_count(),
        "memory_gb": (int(_sysctl("hw.memsize") or 0) / 2**30) or _meminfo_gb(),
        "gpu": _gpus() if shutil.which("nvidia-smi") else None,
        "model": args.model,
        "gguf": os.path.basename(args.gguf),
        "max_tokens": args.max_tokens,
        "workload": args.workload,
        "git": None,
        "torch": None,
        "transformers": None,
        "llama_cpp": None,
        "vllm": None,
    }
    from bench.provenance import git_state

    env.update(git_state(ROOT))
    # engine switches read from the environment by the servers this run starts
    env["nanoserve_env"] = {
        k: v for k, v in sorted(os.environ.items()) if k.startswith("NANOSERVE_")
    }
    try:
        import torch
        import transformers

        env["torch"] = torch.__version__
        env["transformers"] = transformers.__version__
    except ImportError:
        pass
    if any(s.startswith("vllm") for s in args.servers):
        env["vllm"] = _first_line(
            [args.vllm_python, "-c", "import vllm; print(vllm.__version__)"]
        )
    if shutil.which(args.llama_server):
        try:
            out = subprocess.run(
                [args.llama_server, "--version"],
                check=False,
                capture_output=True,
                text=True,
                timeout=10,
            )
            env["llama_cpp"] = (out.stdout + out.stderr).strip().splitlines()[0]
        except (OSError, subprocess.TimeoutExpired, IndexError):
            pass
    return env


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def default_requests(concurrency: int) -> int:
    return {1: 8, 8: 32}.get(concurrency, 2 * concurrency)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "--servers",
        nargs="+",
        default=["llamacpp", "nanoserve"],
        type=server_choice,
        help="one of " + ", ".join(SERVERS) + ". nanoserve_spec: nanoserve on "
        "--spec-engine (prompt-lookup speculation); nanoserve_spec@POLICY: the "
        "same at lookup POLICY (e.g. nanoserve_spec@longest2-4), so two policies "
        "run in one session; vllm_ngram: vLLM with --vllm-spec-config; "
        "vllm_genconfig: vLLM decoding with the model's generation_config.json "
        "(its default), to measure what those sampling defaults cost it; "
        "nanoserve_prefix_pf: nanoserve_prefix with NANOSERVE_PREFILL_FIRST=1; "
        "nanoserve_prefix_ps: nanoserve_prefix_pf with NANOSERVE_PACKED_PREFILL=1 "
        "and NANOSERVE_SKIP_IDLE_STEP=1; nanoserve_prefix_default: "
        "nanoserve_prefix_pf with NANOSERVE_SKIP_IDLE_STEP=1 only, the engine's "
        "defaults; nanoserve_prefix_pp: nanoserve_prefix_ps with "
        "NANOSERVE_PACKED_ATTN=per_prompt (packed GEMMs, attention per prompt); "
        "nanoserve_default: nanoserve with the engine's defaults (the rule and the "
        "skip on, packing off) and no prefix cache, as the Mac demo serves; "
        "nanoserve_default_unfused: nanoserve_default with NANOSERVE_FUSED_ATTN=0 "
        "(the default before docs/fused_default.md); nanoserve_default_eager: "
        "nanoserve_default with NANOSERVE_GRAPH_PREFILL=0 (the default before "
        "docs/gprefill_default.md); nanoserve_default_gemv: nanoserve_default "
        "with NANOSERVE_GEMV_TABLE set to the T4 skinny-GEMM table, "
        "results/gemv_dispatch_t4.json (docs/gemv_c1.md)",
    )
    p.add_argument("--concurrency", nargs="+", type=int, default=[1, 8, 32])
    p.add_argument(
        "--runs", type=int, default=3, help="repeats per cell on the warm server"
    )
    p.add_argument(
        "--requests",
        type=int,
        default=None,
        help="requests per run (default 8 / 32 / 2*C)",
    )
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument(
        "--workload",
        default="short",
        choices=sorted(WORKLOADS),
        help="short: 32 short prompts; shared-prefix: the same 32 behind one "
        "~300-token preamble (nanoserve_prefix serves it with --prefix-cache); "
        "shared-prefix-800 and -1500: the same with a longer preamble; "
        "grounded-edit: 32 passages to copy back with one rename (use "
        "--max-tokens 256)",
    )
    p.add_argument("--warmup", type=int, default=4)
    p.add_argument(
        "--warmup-at-concurrency",
        action="store_true",
        help="send the warm-up requests at the cell's concurrency instead of"
        " one at a time, so the first timed run meets no first-time batch"
        " shape (docs/tp7b_vllm.md)",
    )
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--gguf", default=DEFAULT_GGUF)
    p.add_argument("--engine", default="paged", help="nanoserve engine")
    p.add_argument("--device", default=None, help="nanoserve device (default auto)")
    p.add_argument("--dtype", default=None, help="nanoserve dtype override")
    p.add_argument(
        "--quant",
        default=None,
        choices=["int8", "int4"],
        help="nanoserve weight-only quantization (pair with a Q8_0/Q4_0 --gguf)",
    )
    p.add_argument(
        "--spec-engine",
        default="spec_cont",
        help="nanoserve engine of the nanoserve_spec server",
    )
    p.add_argument(
        "--draft-lookup",
        type=int,
        default=0,
        help="nanoserve_spec: n-gram length of the prompt lookup (0 = serve.py default)",
    )
    p.add_argument(
        "--draft-k",
        type=int,
        default=0,
        help="nanoserve_spec: longest draft per step (0 = serve.py default)",
    )
    p.add_argument(
        "--spec-lookup",
        default=None,
        help="nanoserve_spec: prompt-lookup policy passed to serve.py "
        "--spec-lookup (e.g. longest2-4; default: serve.py's)",
    )
    p.add_argument(
        "--vllm-spec-config",
        default=DEFAULT_VLLM_SPEC,
        help="vllm_ngram: the --speculative-config JSON passed to vLLM",
    )
    p.add_argument("--llama-server", default="llama-server")
    p.add_argument("--nanoserve-port", type=int, default=8711)
    p.add_argument("--llama-port", type=int, default=8712)
    p.add_argument(
        "--vllm-python",
        default=sys.executable,
        help="interpreter of the venv vLLM is installed in",
    )
    p.add_argument("--vllm-port", type=int, default=8713)
    p.add_argument("--tp", type=int, default=2, help="GPUs for the nanoserve_tp server")
    p.add_argument(
        "--save-texts",
        action="store_true",
        help="keep each timed request's output text in the result file",
    )
    p.add_argument(
        "--vllm-gpu-mem",
        type=float,
        default=0.85,
        help="vLLM --gpu-memory-utilization",
    )
    p.add_argument(
        "--timeout", type=float, default=600.0, help="per-request client timeout (s)"
    )
    p.add_argument("--out", default=os.path.join(ROOT, "results", "compare.json"))
    p.add_argument("--md", default=os.path.join(ROOT, "results", "compare.md"))
    p.add_argument(
        "--label", default=None, help="tag this nanoserve configuration in the table"
    )
    p.add_argument(
        "--max-load",
        type=float,
        default=4.0,
        help="1-minute load average above which a run is flagged as contended",
    )
    p.add_argument(
        "--max-foreign-cpu",
        type=float,
        default=50.0,
        help="percent CPU of any other process above which a run is flagged as contended",
    )
    p.add_argument(
        "--max-foreign-mem-mb",
        type=float,
        default=1024.0,
        help="resident MB of any other process above which a run is flagged as contended "
        "(catches a second model server sharing the GPU)",
    )
    p.add_argument(
        "--max-swap-gb",
        type=float,
        default=2.0,
        help="refuse to start when swap in use is above this many GB (0 = never "
        "refuse; stale swap from earlier work does not drain without a reboot, so "
        "--min-free-pct and --max-swap-growth-gb are the live memory gates)",
    )
    p.add_argument(
        "--min-free-pct",
        type=float,
        default=30.0,
        help="refuse to start when memory_pressure shows less free memory than this",
    )
    p.add_argument(
        "--max-swap-growth-gb",
        type=float,
        default=1.0,
        help="abort (write nothing) when swap grows by more than this during the table "
        "(0 = never abort)",
    )
    p.add_argument(
        "--refuse-foreign-mem-gb",
        type=float,
        default=4.0,
        help="refuse to start when another process holds this many GB or more resident",
    )
    p.add_argument(
        "--settle-swapouts-s",
        type=float,
        default=0.0,
        help="before each cell's first timed run, wait for a window this long with 0 "
        "swap-outs (0 = no settle)",
    )
    p.add_argument(
        "--settle-timeout-s",
        type=float,
        default=600.0,
        help="give up the settle (abort, exit 4) after this many seconds",
    )
    p.add_argument(
        "--swap-growth-from",
        choices=("session", "cell"),
        default="session",
        help="count --max-swap-growth-gb from the session's start, or from each "
        "cell's first timed run (after its settle)",
    )
    p.add_argument(
        "--wait-quiet",
        type=float,
        default=900.0,
        help="seconds to wait for a quiet machine before each run (0 = never wait)",
    )
    return p.parse_args(argv)


SERVERS = (
    "nanoserve",
    "nanoserve_default",
    "nanoserve_default_unfused",
    "nanoserve_default_eager",
    "nanoserve_default_gemv",
    "nanoserve_prefix",
    "nanoserve_prefix_pf",
    "nanoserve_prefix_ps",
    "nanoserve_prefix_default",
    "nanoserve_prefix_pp",
    "nanoserve_tp",
    "nanoserve_default_tp",
    "nanoserve_default_tp_la",
    "nanoserve_default_tp_fg",
    "nanoserve_default_tp_rep",
    "nanoserve_spec",
    "llamacpp",
    "vllm",
    "vllm_genconfig",
    "vllm_tuned",
    "vllm_ngram",
    "vllm_ngram_nopc",
    "vllm_tp_nopc",
)


# servers whose longest draft per step a --servers entry may set with #kN
DRAFT_K_SERVERS = ("nanoserve_spec", "vllm_ngram", "vllm_ngram_nopc")
DRAFT_K_MAX = 32


def split_draft_k(s: str) -> tuple[str, int | None]:
    """'vllm_ngram#k12' -> ('vllm_ngram', 12); no suffix -> (s, None)."""
    head, hash_, tail = s.partition("#")
    if not hash_:
        return s, None
    if not (tail.startswith("k") and tail[1:].isdigit()):
        raise ValueError(f"draft length suffix {s!r}: want #kN")
    k = int(tail[1:])
    if not 1 <= k <= DRAFT_K_MAX:
        raise ValueError(f"draft length {k} in {s!r}: want 1..{DRAFT_K_MAX}")
    return head, k


def server_base(s: str) -> str:
    """The SERVERS name of a --servers entry, without @POLICY or #kN."""
    return s.partition("#")[0].partition("@")[0]


def server_choice(s: str) -> str:
    """--servers entry: a name from SERVERS, or nanoserve_spec@POLICY with a
    prompt-lookup policy server.spec_draft.parse_lookup accepts. A #kN suffix
    sets the longest draft per step for that server only (nanoserve_spec,
    vllm_ngram, vllm_ngram_nopc), so several draft lengths run in one session:
    nanoserve_spec#k12, nanoserve_spec@earliest2-6#k16, vllm_ngram#k12."""
    try:
        rest, k = split_draft_k(s)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None
    base, at, policy = rest.partition("@")
    if k is not None and base not in DRAFT_K_SERVERS:
        raise argparse.ArgumentTypeError(
            f"only {', '.join(DRAFT_K_SERVERS)} take #kN: {s!r}"
        )
    if base not in SERVERS:
        raise argparse.ArgumentTypeError(f"unknown server {s!r}")
    if at:
        if base != "nanoserve_spec":
            raise argparse.ArgumentTypeError(
                f"only nanoserve_spec takes @POLICY: {s!r}"
            )
        from server.spec_draft import parse_lookup

        try:
            parse_lookup(policy)
        except ValueError as e:
            raise argparse.ArgumentTypeError(str(e)) from None
    return s


def server_spec(which: str, args, C: int):
    """ServerSpec for one --servers entry at concurrency C;
    nanoserve_spec@POLICY overrides --spec-lookup and #kN the longest draft
    per step (--draft-k, or num_speculative_tokens in vLLM's
    --vllm-spec-config) for that server only."""
    rest, k = split_draft_k(which)
    base, _, policy = rest.partition("@")
    over: dict = {}
    if policy:
        over["spec_lookup"] = policy
    if k is not None:
        if base.startswith("vllm"):
            cfg = json.loads(args.vllm_spec_config)
            cfg["num_speculative_tokens"] = k
            over["vllm_spec_config"] = json.dumps(cfg)
        else:
            over["draft_k"] = k
    a = argparse.Namespace(**{**vars(args), **over}) if over else args
    spec = {
        "llamacpp": llamacpp_spec,
        "vllm": vllm_spec,
        "nanoserve": nanoserve_spec,
        "nanoserve_default": lambda a, c: nanoserve_spec(
            a, c, prefill_first=True, skip_idle=True
        ),
        "nanoserve_default_eager": lambda a, c: nanoserve_spec(
            a, c, prefill_first=True, skip_idle=True, graph_prefill="0"
        ),
        "nanoserve_default_unfused": lambda a, c: nanoserve_spec(
            a, c, prefill_first=True, skip_idle=True, fused_attn="0"
        ),
        "nanoserve_default_gemv": lambda a, c: nanoserve_spec(
            a, c, prefill_first=True, skip_idle=True, gemv_table=GEMV_TABLE_T4
        ),
        "nanoserve_prefix": lambda a, c: nanoserve_spec(a, c, prefix_cache=True),
        "nanoserve_prefix_pf": lambda a, c: nanoserve_spec(
            a, c, prefix_cache=True, prefill_first=True
        ),
        "nanoserve_prefix_ps": lambda a, c: nanoserve_spec(
            a, c, prefix_cache=True, prefill_first=True, packed=True
        ),
        "nanoserve_prefix_default": lambda a, c: nanoserve_spec(
            a, c, prefix_cache=True, prefill_first=True, skip_idle=True
        ),
        "nanoserve_prefix_pp": lambda a, c: nanoserve_spec(
            a,
            c,
            prefix_cache=True,
            prefill_first=True,
            packed=True,
            packed_attn="per_prompt",
        ),
        "nanoserve_tp": lambda a, c: nanoserve_spec(a, c, tp=a.tp),
        # the engine's defaults on tp GPUs, the two-GPU arm of
        # nanoserve_default (docs/tp_graph.md)
        "nanoserve_default_tp": lambda a, c: nanoserve_spec(
            a, c, prefill_first=True, skip_idle=True, tp=a.tp
        ),
        # nanoserve_default_tp with the local argmax set on (server/tp_argmax.py,
        # docs/tp_local_argmax_t4.md); at two ranks the default already is
        "nanoserve_default_tp_la": lambda a, c: nanoserve_spec(
            a, c, prefill_first=True, skip_idle=True, tp=a.tp, local_argmax=True
        ),
        # nanoserve_default_tp with the full logits gather, the arm the 7B
        # two-T4 row measured before the local argmax was the default
        # (docs/tp_argmax_alt_t4.md, "The default")
        "nanoserve_default_tp_fg": lambda a, c: nanoserve_spec(
            a, c, prefill_first=True, skip_idle=True, tp=a.tp, local_argmax=False
        ),
        # nanoserve_default_tp with the LM head replicated on every rank, the
        # arm the L4 tensor-parallel rows measured, before the head was split
        # by vocabulary (docs/tp_graph.md, "Since")
        "nanoserve_default_tp_rep": lambda a, c: nanoserve_spec(
            a, c, prefill_first=True, skip_idle=True, tp=a.tp, vocab_head=False
        ),
        "nanoserve_spec": lambda a, c: nanoserve_spec(a, c, speculative=True),
        "vllm_genconfig": lambda a, c: vllm_spec(a, c, generation_config="auto"),
        "vllm_tuned": lambda a, c: vllm_spec(a, c, tuned=True),
        # vLLM on tp GPUs with nanoserve's KV pool and no prefix cache, the
        # vLLM arm against nanoserve_default_tp (docs/tp7b_vllm.md)
        "vllm_tp_nopc": lambda a, c: vllm_tp_nopc_spec(a, c),
        "vllm_ngram": lambda a, c: vllm_spec(a, c, speculative=True),
        "vllm_ngram_nopc": lambda a, c: vllm_spec(
            a, c, speculative=True, prefix_cache=False
        ),
    }[base](a, C)
    if k is not None and base.startswith("vllm"):
        # nanoserve's name already carries +kN (nanoserve_spec)
        spec.name += f"+k{k}"
    return spec


def write_result(path, env, args, reference, cells, complete) -> None:
    """The result JSON. Written after every timed run (complete=False, the
    cell in progress included), so a run cut off partway keeps every finished
    run, then once more at the end."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(
            {
                "environment": env,
                "args": vars(args),
                "reference": reference,
                "complete": complete,
                "cells": [
                    {
                        "server": c.server,
                        "concurrency": c.concurrency,
                        "n_requests": c.n_requests,
                        "cmd": c.cmd,
                        "request_extra": c.request_extra or {},
                        "server_info": c.info,
                        "spec_counters": c.spec,
                        "pre_run": c.pre_run,
                        "ready_s": c.ready_s,
                        "runs": [asdict(r) for r in c.runs],
                    }
                    for c in cells
                ],
            },
            f,
            indent=1,
        )
    os.replace(tmp, path)


def main(argv=None) -> int:
    args = parse_args(argv)
    if "llamacpp" in args.servers:
        if not shutil.which(args.llama_server):
            print(
                f"{args.llama_server} not on PATH (brew install llama.cpp)",
                file=sys.stderr,
            )
            return 2
        if not os.path.exists(args.gguf):
            print(
                f"GGUF not found at {args.gguf}\n  curl -L -o {args.gguf} {GGUF_URL}",
                file=sys.stderr,
            )
            return 2

    env = environment(args)
    env["load_avg_at_start"] = os.getloadavg()
    env["date"] = datetime.datetime.now().astimezone().isoformat(timespec="minutes")
    env["swap_used_mb_at_start"], env["mem_available_mb_at_start"] = memory_state()
    env["foreign_cpu_at_start"], env["foreign_mem_at_start"] = foreign_processes()
    env["memory_free_pct_at_start"] = memory_free_pct()
    print("environment:", json.dumps(env, indent=2))
    reason = preflight(args)
    if reason:
        print(f"REFUSING to start: {reason}", file=sys.stderr)
        return 2
    if env["load_avg_at_start"][0] > args.max_load:
        print(
            f"WARNING: 1-minute load average is {env['load_avg_at_start'][0]:.1f} before any server "
            f"started; the table will be flagged as contended. Quiet the machine first.",
            file=sys.stderr,
        )
    # vLLM when present (the CUDA comparison), else llama.cpp (the Mac one)
    bases = [server_base(s) for s in args.servers]
    first_ngram = next(
        (s for s in args.servers if server_base(s) == "vllm_ngram"), None
    )
    reference = (
        "vllm/cuda"
        if "vllm" in bases
        else server_spec(first_ngram, args, 1).name
        if first_ngram
        else "llama.cpp/metal"
        if "llamacpp" in bases
        else None
    )
    cells: list[Cell] = []
    logdir = os.path.join(ROOT, "results", "compare_logs")

    for which in args.servers:
        for C in args.concurrency:
            spec = server_spec(which, args, C)
            if which == "nanoserve" and args.label:
                spec.name = f"nanoserve/{args.label}"
            n = args.requests or default_requests(C)
            print(
                f"\n=== {spec.name}  concurrency={C}  requests/run={n}  runs={args.runs}"
            )
            print("   ", " ".join(spec.cmd))
            log = os.path.join(
                logdir, f"{which.replace('@', '_').replace('#', '_')}_c{C}.log"
            )
            with Server(spec, log) as srv:
                if args.warmup:
                    closed_loop(
                        spec.port,
                        args.model,
                        C if args.warmup_at_concurrency else 1,
                        args.warmup,
                        args.max_tokens,
                        args.timeout,
                        WORKLOADS[args.workload],
                        spec.request_extra,
                    )
                spec_before = srv.spec_counters()
                runs = []
                pre_run: dict = {}
                for r in range(args.runs):
                    if args.wait_quiet > 0:
                        wait_quiet(
                            args.max_load,
                            args.max_foreign_cpu,
                            args.max_foreign_mem_mb,
                            args.wait_quiet,
                            f"run {r}",
                        )
                    if r == 0:
                        if args.settle_swapouts_s > 0:
                            pre_run["settle"] = settle_swapouts(
                                args.settle_swapouts_s,
                                args.settle_timeout_s,
                                f"{spec.name} c{C}",
                            )
                            if not pre_run["settle"]["settled"]:
                                write_result(
                                    args.out,
                                    env,
                                    args,
                                    reference,
                                    [
                                        *cells,
                                        Cell(
                                            spec.name,
                                            C,
                                            n,
                                            [],
                                            spec.cmd,
                                            request_extra=spec.request_extra,
                                            pre_run=pre_run,
                                        ),
                                    ],
                                    False,
                                )
                                print(
                                    f"ABORTING: {pre_run['settle']['reason']} before "
                                    f"{spec.name} c{C}'s first timed run; no result "
                                    "is written",
                                    file=sys.stderr,
                                )
                                return 4
                        pre_run["swap_growth_base_mb"] = (
                            memory_state()[0]
                            if args.swap_growth_from == "cell"
                            else env["swap_used_mb_at_start"]
                        )
                    load_before = os.getloadavg()[0]
                    foreign, foreign_mem = foreign_processes()
                    swap_mb, avail_mb = memory_state()
                    gpu = gpu_state()
                    with GpuWatch() as watch:
                        samples, wall = closed_loop(
                            spec.port,
                            args.model,
                            C,
                            n,
                            args.max_tokens,
                            args.timeout,
                            WORKLOADS[args.workload],
                            spec.request_extra,
                            args.save_texts,
                        )
                    res = summarize(
                        r,
                        samples,
                        wall,
                        load_before,
                        os.getloadavg()[0],
                        foreign,
                        foreign_mem,
                        swap_mb,
                        avail_mb,
                    )
                    res.gpu = gpu
                    res.gpu_during = watch.summary()
                    runs.append(res)
                    partial = Cell(
                        spec.name,
                        C,
                        n,
                        runs,
                        spec.cmd,
                        request_extra=spec.request_extra,
                        pre_run=pre_run,
                        ready_s=getattr(srv, "ready_s", None),
                    )
                    write_result(
                        args.out, env, args, reference, [*cells, partial], False
                    )
                    grown = memory_state()[0] - pre_run["swap_growth_base_mb"]
                    env["swap_growth_mb_max"] = max(
                        env.get("swap_growth_mb_max", 0.0), grown
                    )
                    if (
                        args.max_swap_growth_gb > 0
                        and grown > args.max_swap_growth_gb * 1024
                    ):
                        print(
                            f"ABORTING: swap grew {grown / 1024:.1f} GB since "
                            + (
                                "this cell's first timed run "
                                if args.swap_growth_from == "cell"
                                else "the start "
                            )
                            + f"(limit {args.max_swap_growth_gb:.1f} GB); the machine is "
                            "paging, so no result is written",
                            file=sys.stderr,
                        )
                        return 3
                    print(
                        f"    run {r}: {res.tokens_per_s:7.1f} tok/s  TTFT p50 {res.ttft_p50_ms:6.0f} ms  "
                        f"p99 {res.ttft_p99_ms:6.0f} ms  TPOT p50 {res.tpot_p50_ms:5.1f} ms  "
                        f"tokens {res.completion_tokens}  errors {res.errors}  wall {wall:.1f}s  "
                        f"load {res.load_1m_before:.1f}->{res.load_1m_after:.1f}"
                        f"  swap {res.swap_used_mb / 1024:.1f}G avail {res.mem_available_mb / 1024:.1f}G"
                        + (f"  foreign {res.foreign_cpu}" if res.foreign_cpu else "")
                        + (f"  resident {res.foreign_mem}" if res.foreign_mem else "")
                    )
                    if res.errors:
                        bad = next(s for s in samples if s.error)
                        print(f"      first error: {bad.error}")
                info = srv.info
                ready_s = getattr(srv, "ready_s", None)
                spec_ctr = counter_delta(spec_before, srv.spec_counters())
            cells.append(
                Cell(
                    spec.name,
                    C,
                    n,
                    runs,
                    spec.cmd,
                    info,
                    spec_ctr or None,
                    spec.request_extra,
                    pre_run,
                    ready_s,
                )
            )

    table = render_table(cells, reference)
    footer = render_footer(cells, reference, args.runs, args)
    print("\n" + table + "\n\n" + footer)

    write_result(args.out, env, args, reference, cells, True)
    with open(args.md, "w") as f:
        f.write(table + "\n\n" + footer + "\n")
    print(f"\nwrote {args.out}\nwrote {args.md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
