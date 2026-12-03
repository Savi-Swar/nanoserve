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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument(
        "--engine",
        default="continuous",
        # paged_fused / paged_fused_graph: Triton kernel (+ CUDA graphs) on
        # CUDA; elsewhere they fall back to the gather path of `paged`
        choices=[
            "continuous",
            "paged",
            "paged_fused",
            "paged_fused_graph",
            "spec_cont",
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
        choices=["int8", "int4"],
        help="weight-only quantization of the decoder blocks (not token-exact)",
    )
    p.add_argument(
        "--draft-model",
        default=None,
        help="spec_draft: the draft model (same tokenizer), e.g. "
        "Qwen/Qwen2.5-0.5B-Instruct drafting for Qwen/Qwen2.5-1.5B-Instruct",
    )
    p.add_argument(
        "--draft-k", type=int, default=6, help="spec_draft: longest draft per step"
    )
    p.add_argument(
        "--public",
        action="store_true",
        help="internet-facing limits (server/public_limits.py): body size, "
        "max_tokens cap, no ignore_eos, per-client and global rate limits",
    )
    p.add_argument("--public-max-tokens", type=int, default=128)
    p.add_argument("--public-per-client-per-min", type=float, default=20.0)
    p.add_argument("--public-global-per-min", type=float, default=120.0)
    a = p.parse_args()
    if a.public and a.host not in ("127.0.0.1", "::1", "localhost"):
        p.error("--public serves through a local tunnel: keep --host on loopback")
    if a.engine == "spec_draft" and not a.draft_model:
        p.error("--engine spec_draft needs --draft-model")

    print(f"loading {a.model} ...")
    dtype = getattr(torch, a.dtype) if a.dtype else None
    model = ModelRunner(a.model, device=a.device, dtype=dtype, quant=a.quant)
    print(
        f"  device={model.device} dtype={model.dtype}"
        + (f" quant={a.quant}" if a.quant else "")
        + "; warming up ..."
    )
    model.warmup()
    draft = None
    if a.draft_model:
        draft = ModelRunner(a.draft_model, device=a.device, dtype=model.dtype)
        if draft.tokenizer.get_vocab() != model.tokenizer.get_vocab():
            raise SystemExit("--draft-model must share the target's tokenizer")
        draft.warmup()
        print(f"  draft={a.draft_model} (k<={a.draft_k})")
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
        "  POST /generate   POST /generate {stream:true}   GET /metrics   GET /healthz"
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
