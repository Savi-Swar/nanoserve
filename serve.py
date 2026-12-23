"""Run nanoserve as an HTTP inference server.

    python serve.py --engine continuous --port 8000

    curl -s localhost:8000/healthz
    curl -s localhost:8000/metrics
    curl -s -XPOST localhost:8000/generate -d '{"prompt":"The capital of France is","max_tokens":16}'
    curl -N -XPOST localhost:8000/generate -d '{"prompt":"Tell me a story","max_tokens":64,"stream":true}'

SIGTERM / Ctrl-C drains in-flight requests before exiting (graceful shutdown).
Picks CUDA, else MPS (Apple Silicon, fp16), else CPU (fp32). Also speaks the
OpenAI API: POST /v1/completions, POST /v1/chat/completions, GET /v1/models.
"""

import argparse
import signal
import threading
from http.server import ThreadingHTTPServer

import torch

from server.model import ModelRunner
from server.service import InferenceService, make_handler

# engines a --tp server runs: the graphed ones record the all-reduces in
# their CUDA graphs on every rank (server/tensor_parallel.py)
TP_ENGINES = ("paged", "paged_fused", "paged_fused_graph", "paged_fused_graph_compiled")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument(
        "--engine",
        default="continuous",
        # paged_fused / paged_fused_graph: Triton kernel (+ CUDA graphs) on
        # CUDA; elsewhere they fall back to the gather path of `paged`.
        # paged_fused_graph_compiled: the graphs captured over
        # inductor-compiled layers (small ops fused between the GEMMs)
        choices=[
            "continuous",
            "paged",
            "paged_fused",
            "paged_fused_graph",
            "paged_fused_graph_compiled",
            "spec_cont",
            "spec_graph",
            "spec_draft",
        ],
    )
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    p.add_argument("--device", default=None)
    p.add_argument("--max-batch", type=int, default=16)
    p.add_argument(
        "--num-blocks",
        type=int,
        default=8192,
        help="paged: KV block pool size (block_size 16); size it to max_batch",
    )
    p.add_argument(
        "--dtype",
        default=None,
        choices=["float16", "bfloat16", "float32"],
        help="override the weight/KV dtype (default: fp16 on cuda/mps, fp32 on cpu)",
    )
    p.add_argument(
        "--max-queue",
        type=int,
        default=48,
        help="shed load with 503 once pending+active reaches this",
    )
    p.add_argument(
        "--request-timeout",
        type=float,
        default=None,
        help="per-request deadline in seconds; the engine evicts on breach",
    )
    p.add_argument(
        "--drain-timeout",
        type=float,
        default=30.0,
        help="seconds to let in-flight requests finish on shutdown",
    )
    p.add_argument(
        "--log", action="store_true", help="structured per-request lifecycle logs"
    )
    p.add_argument(
        "--prefix-cache",
        action="store_true",
        help="paged: share full KV blocks across requests with the same token "
        "prefix and prefill only the suffix (usage reports cached_tokens)",
    )
    p.add_argument(
        "--quant",
        default=None,
        choices=["int8", "int4", "int8_aten"],
        help="weight-only quantization of the decoder blocks (not token-exact); "
        "int8_aten keeps torch's int8 kernel on CUDA instead of the Triton GEMV",
    )
    p.add_argument(
        "--draft-model",
        default=None,
        help="spec_draft: the draft model (same tokenizer), e.g. "
        "Qwen/Qwen2.5-0.5B-Instruct drafting for Qwen/Qwen2.5-1.5B-Instruct",
    )
    p.add_argument(
        "--draft-k",
        type=int,
        default=None,
        help="spec_draft / spec_cont / spec_graph: longest draft per step "
        "(default 6 / 8 / 8)",
    )
    p.add_argument(
        "--spec-lookup",
        default=None,
        metavar="POLICY",
        help="spec_cont / spec_graph: prompt-lookup policy, recent|earliest|"
        "longest + N or N-M (n-gram lengths tried, longest first), e.g. "
        "longest2-4 (default: earliest2-6, or recent + --draft-lookup when that is set)",
    )
    p.add_argument(
        "--draft-lookup",
        type=int,
        default=0,
        metavar="N",
        help="spec_draft: try prompt lookup on the last N tokens before the draft "
        "model (0 = off); a hit costs no draft forward. spec_cont / spec_graph: "
        "the n-gram "
        "length of its prompt lookup (0 = the engine default, 3)",
    )
    p.add_argument(
        "--public",
        action="store_true",
        help="internet-facing limits (server/public_limits.py): body size, "
        "max_tokens cap, no ignore_eos, per-client and global rate limits",
    )
    p.add_argument(
        "--lora",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="serve a PEFT LoRA adapter as model NAME (repeatable; paged engines)",
    )
    p.add_argument(
        "--max-loras", type=int, default=0, help="adapter slots (default: --lora count)"
    )
    p.add_argument("--max-lora-rank", type=int, default=16)
    p.add_argument(
        "--lora-quant",
        choices=["int8"],
        default=None,
        help="hold adapters as int8 with per-rank scales (lossy; default fp16)",
    )
    p.add_argument(
        "--lora-admin",
        action="store_true",
        help="POST /v1/adapters {name, path} and DELETE /v1/adapters/NAME hot-swap "
        "adapters from local paths (refused with --public)",
    )
    p.add_argument(
        "--trace-file",
        default=None,
        help="write per-request spans as Chrome trace events (open in ui.perfetto.dev)",
    )
    p.add_argument(
        "--tp",
        type=int,
        default=1,
        help="tensor parallel across this many GPUs (server/tensor_parallel.py)",
    )
    p.add_argument(
        "--tp-port", type=int, default=29517, help="rendezvous port for --tp"
    )
    p.add_argument("--public-max-tokens", type=int, default=128)
    p.add_argument("--public-per-client-per-min", type=float, default=20.0)
    p.add_argument("--public-global-per-min", type=float, default=120.0)
    a = p.parse_args()
    if a.public and a.host not in ("127.0.0.1", "::1", "localhost"):
        p.error("--public serves through a local tunnel: keep --host on loopback")
    if a.public and a.lora_admin:
        p.error("--lora-admin loads files from local paths: never with --public")
    loras = {}
    for item in a.lora:
        name, sep, path = item.partition("=")
        if not sep or not name or not path:
            p.error(f"--lora expects NAME=PATH, got {item!r}")
        loras[name] = path
    if a.lora_admin and not (loras or a.max_loras):
        a.max_loras = 8
    if a.engine == "spec_draft" and not a.draft_model:
        p.error("--engine spec_draft needs --draft-model")

    if a.tp > 1:
        if a.engine not in TP_ENGINES:
            p.error(
                "--tp needs --engine "
                + ", ".join(TP_ENGINES[:-1])
                + " or "
                + TP_ENGINES[-1]
            )
        if a.draft_model or a.quant or loras or a.max_loras or a.lora_admin:
            p.error("--tp does not combine with --draft-model, --quant or LoRA yet")
        return _spawn_tp(a, loras)

    print(f"loading {a.model} ...")
    dtype = getattr(torch, a.dtype) if a.dtype else None
    model = ModelRunner(a.model, device=a.device, dtype=dtype, quant=a.quant)
    print(
        f"  device={model.device} dtype={model.dtype}"
        + (f" quant={a.quant}" if a.quant else "")
        + "; warming up ..."
    )
    model.warmup()
    _serve(a, model, loras)


def _spawn_tp(a, loras):
    """One process per GPU; rank 0 serves, the rest replay its batch ops.
    SIGINT/SIGTERM go to rank 0, which drains and then stops the workers."""
    import os

    import torch.multiprocessing as mp

    ctx = mp.spawn(_tp_rank, args=(a, loras), nprocs=a.tp, join=False)
    lead = ctx.processes[0].pid

    def forward(*_):
        try:
            os.kill(lead, signal.SIGTERM)
        except ProcessLookupError:
            pass

    signal.signal(signal.SIGTERM, forward)
    signal.signal(signal.SIGINT, forward)
    while not ctx.join():
        pass


def _tp_rank(rank, a, loras):
    from server.tensor_parallel import (
        close_process,
        init_process,
        load_runner,
        worker_loop,
    )

    cuda = torch.cuda.is_available() and a.device in (None, "cuda")
    if cuda and torch.cuda.device_count() < a.tp:
        raise SystemExit(
            f"--tp {a.tp} needs {a.tp} GPUs, found {torch.cuda.device_count()}"
        )
    group, tp = init_process(rank, a.tp, a.tp_port, "cuda" if cuda else "cpu")
    dtype = getattr(torch, a.dtype) if a.dtype else None
    device = f"cuda:{rank}" if cuda else "cpu"
    if rank == 0:
        print(f"loading {a.model} as {a.tp} tensor-parallel shards on {device}... ")
    model = load_runner(a.model, rank, a.tp, group, tp, device, dtype)
    try:
        if rank:
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            worker_loop(model)
        else:
            _serve(a, model, loras)
            tp.send(("stop",))
    finally:
        close_process(tp)


def _serve(a, model, loras):
    draft = None
    if a.draft_model:
        draft = ModelRunner(a.draft_model, device=a.device, dtype=model.dtype)
        if draft.tokenizer.get_vocab() != model.tokenizer.get_vocab():
            raise SystemExit("--draft-model must share the target's tokenizer")
        draft.warmup()
        print(f"  draft={a.draft_model} (k<={a.draft_k or 6})")
    svc = InferenceService(
        model,
        engine=a.engine,
        max_batch=a.max_batch,
        max_queue=a.max_queue,
        num_blocks=a.num_blocks,
        request_timeout=a.request_timeout,
        log=a.log,
        prefix_cache=a.prefix_cache,
        draft_model=draft,
        draft_k=a.draft_k,
        draft_lookup=a.draft_lookup,
        spec_lookup=a.spec_lookup,
        loras=loras,
        max_loras=a.max_loras,
        max_lora_rank=a.max_lora_rank,
        lora_admin=a.lora_admin,
        trace_file=a.trace_file,
        lora_quant=a.lora_quant,
    )
    # the stdlib default listen backlog is 5: a burst of 32 concurrent
    # connects overflowed it and the kernel reset the extras (measured as
    # 57/64 "connection reset by peer" at concurrency 32). Size it well past
    # the queue limit, since shedding is the service's job, not the kernel's.
    ThreadingHTTPServer.request_queue_size = max(128, 4 * a.max_queue)
    limits = None
    if a.public:
        from server.public_limits import PublicLimits

        limits = PublicLimits(
            max_tokens_cap=a.public_max_tokens,
            per_client_per_min=a.public_per_client_per_min,
            global_per_min=a.public_global_per_min,
        )
        print(f"  public limits: {limits}")
    httpd = ThreadingHTTPServer((a.host, a.port), make_handler(svc, limits))
    httpd.daemon_threads = True

    print(
        f"nanoserve on http://{a.host}:{a.port}  "
        f"(engine={a.engine}, max_batch={a.max_batch}, max_queue={a.max_queue}"
        + (f", timeout={a.request_timeout}s" if a.request_timeout else "")
        + (", prefix_cache" if a.prefix_cache else "")
        + ")"
    )
    print(
        "  POST /generate   POST /generate {stream:true}   GET /metrics   GET /healthz   GET /info"
    )

    # serve in a background thread; the main thread waits for a shutdown signal
    # so it can drain gracefully (httpd.shutdown() must not run on the serving
    # thread).
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    stop.wait()

    print("\nshutting down: draining in-flight requests ...")
    drained = svc.drain(timeout=a.drain_timeout)
    print(f"  drained cleanly: {drained}")
    print("final metrics:\n" + svc.prometheus())
    httpd.shutdown()
    svc.stop()
    print("bye.")


if __name__ == "__main__":
    main()
