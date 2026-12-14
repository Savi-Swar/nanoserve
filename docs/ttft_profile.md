# Where time to first token goes at concurrency 1

On short prompts at concurrency 1 a T4 session put nanoserve's time to first
token p50 at 40.2 and 39.0 ms against vLLM's 27.1 and 26.1 (1.48 and 1.50
times vLLM's; the roadmap's target is within 1.10 times,
[fused_default.md](fused_default.md#2026-12-14-the-outcome)). The same
session saved only 0.19 ms a token with the fused attention launch at
concurrency 1, against 1.34 to 1.46 ms at 8 and 32. This is a profile of
both, taken before any change is predicted. It scores nothing.

## What runs

One session, `scripts/t4_ttft_profile.py` at the commit it pins, on a Modal
T4C4 (free credits, $0 spend limit), Qwen2.5-1.5B-Instruct in fp16, vLLM
0.34.0 decoding plain greedy, the short prompts.

1. `bench.ttft_spans`: each arm a fresh server started as `bench.compare`
   starts it at concurrency 1, sent the prompts the scored cell sends (the
   first 8 short prompts, once each to warm up, then 4 times over, one
   request at a time, 128 tokens each: 32 measured requests). Two orders, the second the first
   reversed. Per request the client's clock reads; for nanoserve also the
   server's (`NANOSERVE_TTFT_SPANS`), joined by trace id, so its time to
   first token splits into eight legs (request, submit, queue, prefill,
   KV write, deliver, handler, response; `bench/ttft_spans.py` defines
   each; the server reads the clock before it writes the first piece, so
   the write and flush fall in the response leg). A request whose reads are
   out of order is counted and left out of the legs. For vLLM the means of its own intervals from `/metrics`: the
   frontend's time to first token, queue and prefill.
   - Arms: `nanoserve_default` and `vllm`, the scored servers; and three
     screens, one switch each: the prefill captured in CUDA graphs
     (`NANOSERVE_GRAPH_PREFILL=1`), nanoserve's prefix cache on, and vLLM's
     prefix cache off. Every measured prompt has been served before, as in
     the scored cell, and vLLM caches prefixes by default, so the last two
     say how much of the gap is the cache.
2. `bench.stepprof` at batch 1 and 8, context 80 (a short prompt plus half
   its output), the fused launch off, on, on, off: the decode step with no
   server, for the 0.19 ms.
3. `scripts/vllm_stepprof.py` at batch 1 and 8, contexts 20 and 80, prefix
   cache on and off: vLLM's own first-token time (prefill and one token, no
   server) and its decode step.
4. `bench.admitprof`'s batch-1 admission split (forward, sampling, KV write,
   the rest; GPU kernel time by kind) and batch-1 decode step, with the
   prefill eager and captured.

The per-phase breakdown is committed as JSON beside the raw files, and what
it shows is appended here with the date. A prediction for one change is
written from it and pushed before any scored run.
