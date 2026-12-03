# nanoserve

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Savi-Swar/nanoserve/blob/main/notebooks/nanoserve_gpu.ipynb)

A from-scratch LLM inference server in Python and PyTorch, no custom CUDA. The
model is a stock Qwen2.5-0.5B. The part I built is the scheduler, the layer that
decides how requests share the GPU. The repo then uses it as an audit rig to test
which published inference optimizations actually help on realistic workloads.

![throughput vs load](results/throughput_vs_rate.png)

## Prior results on a T4 (fp16, Kaggle, 2026)

Everything in this section and in "What it found" was measured on a Kaggle
T4 GPU with the 0.5B model and is **not reproduced by the Mac harness above**.
The vLLM comparisons (34% of vLLM on the best 0.5B engine ladder run; 86% of
vLLM on the matched workload at 0.5B, 60% at 3B) and the vLLM bug reports are
from that machine. Treat them as prior measurements on other hardware.

| engine | throughput | vs naive | p99 TTFT |
|---|---|---|---|
| naive | 24.4 tok/s | 1x | 63 s |
| static batching | 126.3 tok/s | 5.2x | 7.3 s |
| continuous batching | 242.8 tok/s | 9.9x | 2.5 s |
| paged KV (gather + SDPA) | 206.0 tok/s | 8.4x | 3.3 s |
| paged KV + triton kernel | 251.7 tok/s | 10.3x | 2.4 s |
| continuous + triton kernel | 262.0 tok/s | 10.7x | 2.2 s |
| **paged + kernel + CUDA graphs** | **578.3 tok/s** | **23.7x** | **0.57 s** |

(one internally consistent T4 run; earlier runs put the pre-graph engines
at 273-287 tok/s, same ladder shape)

The decode attention is a hand-written Triton kernel (online softmax, native
GQA, block-table indexing over the paged pool, split-K flash-decoding): 5-8x
over the PyTorch SDPA path at op level, and it moves the measured decode-
scaling knee from B~4 out beyond the testable range. Capturing the whole
fused decode step in CUDA graphs then removed the launch overhead that
dominated it: the step falls from 34 to 9.4 ms, and the graphed engine more
than doubles the eager one end to end (+88.7% at the 5-run noise floor,
419.8 vs 222.4 tok/s). Details and the instructive failures in
[docs/kernel.md](docs/kernel.md). Best engine reaches 34% of vLLM (1,715
tok/s) and beats vLLM's TTFT p99 on this workload (574 ms vs 966 ms).
Measured as goodput (req/s meeting a 500 ms TTFT / 50 ms TPOT SLO)
continuous sustains roughly 200x naive.

## What it found

- The paged cache's throughput penalty was the attention path, not paging.
  Gather-paged runs 16-19% behind continuous; with the kernel reading the pool
  through the block table directly, paged matches continuous while keeping the
  68%->4% fragmentation win.
- Speculative decoding is a net loss under batching on generic traffic. I built
  speculation inside the continuous batch (token-exact) and measured it drop from
  0.97x to 0.40x as the batch grows on generic prose, while staying a 2-5x win on
  repetitive text. That matches a cost model that predicts the win/loss crossover
  from acceptance rate and the roofline batch size. The usual "2.7x speculative
  decoding" figure is a batch-1, grounded-workload number.
- Static batching has the worst TTFT tail of any engine on the real Azure trace,
  worse than naive, from head-of-line blocking. The synthetic benchmark hid this.
- Paged KV cuts fragmentation from 68% to 4% (3x more sequences per byte) but runs
  about 16% slower than continuous, past the noise floor. It buys capacity, not
  speed.
- 8-bit KV is nearly free (perplexity 27.9 vs 28.7 fp16, half the memory). Prefix
  caching saves 70% of prefill on shared prompts. My naive 4-bit quantizer falls
  apart (perplexity 443).
- A C++ port of the scheduler hot path only claims what a pre-written gate
  licenses: Python overhead is 9.5-15.8% of a decode step on the gather path but
  0.2-3.2% on the fused path, so the C++ story is proven differently - identical
  scheduling decisions by hash over replayed traces, a lock-free allocator whose
  naive CAS loop collapsed ~100x under contention until backoff fixed it, and
  serving token-identical output through the C++ allocator ([docs/cpp.md](docs/cpp.md)).
- The kernel's latency claim survived the noise rule twice: continuous_fused
  p99 inter-token latency 67-70 ms vs continuous 74-77 ms, per-run ranges
  non-overlapping in two independent runs.
- Tail measurement caught two real bugs: a 2-second worst-case inter-token gap
  (Triton JIT compiling a kernel variant inside a request; every variant now
  compiles at engine start, and the re-run measured max falling from 1380 to
  155 ms) and an admission wedge where a request too big to ever fit killed
  the engine thread and starved the queue (now rejected).

- Predictions committed before measurement: a two-bandwidth cost model
  calibrated only on 0.5B predicted the 3B decode step within 5.4% via its
  preregistered two-point fit, while its interval priors were falsified in a
  single consistent direction (the T4 streams weights at 262 GB/s, faster
  than the prior allowed) and its direction claim about vLLM was cleanly
  wrong: matched-workload percent-of-vLLM falls with scale (86% at 0.5B with
  5-run error bars [75%, 100%], 60% at 3B) because what remains at scale is
  kernel quality, not overhead.

- A model bigger than the GPU: Qwen2.5-7B (15.2 GB fp16) does not fit one
  T4, so the runner shards layers and their KV pools across two, token-exact
  through the cut, 116.7 tok/s under continuous batching (8x naive). The 36%
  GPU utilization is the pipeline bubble, and microbatch interleaving failed
  to fill it twice; the diagnostic explains why (the step is 71%
  python-issue-bound on this host, so no issue order or thread can overlap
  it) and hands interleaving a consolation prize: TTFT p99 falls 3.5s to
  0.54s from the doubled admission capacity. Per-stage CUDA graphs then cut
  the decode step to the measured hardware floor for serial stages (~66 ms
  of weight reads), worth 174-180 tok/s at depth 32, 12x naive, token-exact
  and four capture bugs deep (including positions constant-folded by a
  compiled wrapper). The graph-plus-interleave rematch removed every
  software obstacle it found (a 27.7 ms pinned-memory stall among them) and
  still measured parity; the substrate probe explains it: this host
  overlaps raw kernels 1.91x but pipeline chains only 1.21x with
  peer-to-peer disabled, and that window goes to per-round python. The
  interleave's real value, measured twice: TTFT p99 15.3 s to 2.34 s under
  overload ([docs/pp.md](docs/pp.md)).

Method, tables, and the numbers that didn't hold up are in
[docs/writeup.md](docs/writeup.md).

## The audit

Implement published optimizations one at a time in a rig I control, ablate each
in isolation, and measure them on workloads I pick instead of the one each paper
picked for itself. Everything is measured past a noise floor (`make noise`) and
checked token-exact against naive before any speed number.

| optimization | result | `make` |
|---|---|---|
| spec decoding, batch 1 | 2.7x on repetitive text, 1.0x on generic. A workload property, not a method one. | `spec` |
| spec decoding, in the batch | net loss on generic once you batch (0.97x to 0.40x), 2-5x win on grounded. Matches the cost model. | `spec-batched` |
| prefix caching | holds up: 70% of prefill saved on a shared prompt, ~0 without, output identical | `prefix` |
| KV quantization | 8-bit nearly lossless (ppl 27.9 vs 28.7), 4-bit collapses (443) | `kvquant` |
| goodput under SLO | continuous sustains ~200x naive's sustainable load | `goodput` |
| roofline crossover | predicted B* around 39; measured knee at B~4 on a T4 (real overheads pull it ~10x in) | `crossover` |
| scale axis | predicted then measured at 0.5B/1.5B/3B: B* 39→53→82 (matches), generic spec acceptance stays ~1.0, so the batched-generic inversion holds across scale; grounded 4.0 and 8-bit KV stay cheap too | `scale-predict` / `scale` |
| chunked prefill | left out; its payoff is tail latency the noise floor would bury | |

## Running it

```bash
uv sync                  # .venv with torch, transformers, pytest, ruff
make compare             # the benchmark table at the top of this README (needs llama.cpp + make gguf)
make all                 # memory ablation + engine sweep + graphs -> results/
make audit               # spec + prefix + KV-quant ablations
make bench DEVICE=cuda   # the sweep on a GPU
```

`make` with no target lists everything. The full GPU pipeline (ladder, trace,
audit, batched-spec, goodput, vLLM ceiling) is one command,
`python scripts/gpu_run.py`, or the Colab/Kaggle notebook linked above. See
[docs/gpu_run.md](docs/gpu_run.md). There's also a Dockerfile:

```bash
docker build -t nanoserve . && docker run --rm -v $(pwd)/results:/app/results nanoserve
```

## Serving

It runs as an actual HTTP server with a real request lifecycle, not just a
benchmark loop. Concurrent clients land in one shared queue and the continuous
batcher serves them together.

```bash
python serve.py --engine paged --port 8000 --model Qwen/Qwen2.5-1.5B-Instruct --log
# picks CUDA, else MPS (Apple Silicon, fp16), else CPU

# OpenAI-compatible: point any OpenAI client at http://localhost:8000/v1
curl -s localhost:8000/v1/models
curl -s -XPOST localhost:8000/v1/completions -H 'content-type: application/json' \
  -d '{"prompt":"The capital of France is","max_tokens":16}'
curl -sN -XPOST localhost:8000/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"Tell me a story"}],"max_tokens":64,"stream":true}'

# native
curl -s localhost:8000/healthz
curl -s localhost:8000/metrics
curl -s  -XPOST localhost:8000/generate -d '{"prompt":"The capital of France is","max_tokens":16}'
curl -sN -XPOST localhost:8000/generate -d '{"prompt":"Tell me a story","max_tokens":64,"stream":true}'
```

`/v1/completions` and `/v1/chat/completions` follow the OpenAI shapes: JSON
or SSE streaming, `finish_reason`, `usage` (in the final chunk when
`stream_options.include_usage` is set), `data: [DONE]`. Chat requests go
through the model's chat template. The benchmark harness drives nanoserve and
llama.cpp through this endpoint with one client.

- **Backpressure / load shedding** — a request is admitted only while the queue is
  under `--max-queue`; past that it's a 503 instead of an unbounded queue. A 20-way
  burst against a 6-deep queue served 7 and shed 13.
- **Cancellation on disconnect** — `stream:true` streams tokens over SSE; when a
  client hangs up, the engine evicts that sequence from the running batch mid-step
  and returns its KV blocks to the pool. `make cancel-chaos` proves zero block
  leakage across thousands of abort cycles (allocator stress + the real paged engine
  killing a random subset of each batch mid-stream).
- **Timeouts** (`--request-timeout`), **graceful shutdown** (SIGTERM drains
  in-flight work), and **structured per-request logs** (`--log`: `queued →
  scheduled → first_token → finished|cancelled|timeout`, traceable by id).

`/metrics` is Prometheus text:

```
$ curl -s localhost:8000/metrics
nanoserve_requests_accepted_total 5
nanoserve_requests_cancelled_total 4
nanoserve_requests_timed_out_total 0
nanoserve_queue_depth 0
nanoserve_throughput_tokens_per_second 8.8
nanoserve_ttft_p99_ms 464.5
```

## The ladder

Four engines, each a step up from the last:

```
naive           one request at a time             baseline
static batching wait for N, run together          GPU idles when short reqs finish
continuous      evict finished, admit waiting     slot reused right away
paged KV cache  block allocator + free list        3x concurrency per byte
```

Paged stores KV in fixed blocks from a free list, so a sequence grows on demand
instead of reserving room for the longest length it might reach. On 64
length-skewed sequences that drops fragmentation from 68% to 4%. It costs about
16% throughput against the contiguous engine because the per-step block gather is
real work even after vectorizing it. The gain is capacity under memory pressure.

## Correctness

Batched, paged, speculative (single-sequence and in-batch), and prefix-cached
decoding are all checked token-for-token against naive single-sequence decoding
under greedy, including 1-token prompts, permutation across batch positions, block
boundaries, and speculative accept/reject. These change speed and memory, not the
output. Separately, a chaos harness asserts the KV block pool never leaks under
cancellation: every block is always either free or in exactly one sequence, across
thousands of mid-stream abort cycles (`make cancel-chaos`).

```bash
python -m pytest -q                                        # fast tests
RUN_SLOW=1 python -m pytest tests/test_equivalence.py -q    # the token-exactness oracle (loads the model)
```

## Layout

```
server/
  request.py       Request + SamplingParams, latency/SLO properties
  model.py         ModelRunner: prefill / decode / decode_many, sampling
  batched.py       BatchState: left-padded contiguous batched KV
  paged_cache.py   BlockAllocator: free list, block tables, fragmentation metrics
  paged_exec.py    PagedKVStore + PagedBatchState: KV in blocks, vectorized gather
  speculative.py   single-sequence prompt-lookup speculative decoding
  spec_batched.py  speculative decoding inside the continuous batch (paged)
  prefix_cache.py  prefix KV reuse
  kv_quant.py      low-bit KV cache quantization
  engine.py        naive / static / continuous / paged / spec-in-batch engines
  service.py       HTTP service: OpenAI /v1 + native /generate, backpressure, /metrics
serve.py           run it as a server
bench/
  compare.py       THE benchmark: nanoserve vs llama.cpp on this machine -> README table
  workload.py      open-loop Poisson load generator + prompt bank
  trace.py         Azure LLM inference trace replay
  synthetic_trace.py  synthetic long-context (RAG-style) workload
  metrics.py       throughput, TTFT/e2e/queue/TPOT tails, goodput
  gpu.py           nvidia-smi utilization sampler (no-op off CUDA)
  run_bench.py     one engine, one workload -> report
  sweep.py         engine x rate grid -> results/sweep.json
  repeat.py        N-run stats: mean, 95% CI, noise floor
  memory_study.py  KV fragmentation ablation
  cancel_chaos.py  block-leak chaos harness: cancel/abort cycles, zero-leak invariant
  goodput_study.py req/s meeting a TTFT + TPOT SLO
  spec_study.py    speculative decoding tokens/forward (batch 1)
  spec_batched_study.py  spec-in-batch vs continuous
  spec_cost.py     analytical spec speedup / crossover model
  prefix_study.py  prefix caching prefill savings
  kv_quant_study.py  KV quant memory vs perplexity
  trace_compare.py all engines on the real trace
  roofline.py      analytical throughput ceiling + predicted crossover
  crossover_study.py  measured vs predicted decode crossover batch
  scale_predict.py predicted moving crossover across model size (GPU-free)
  scale_study.py   rerun the audit at 0.5B / 1.5B / 3B
  regression.py    perf-regression gate for CI
  plot.py          sweep grid -> PNGs
  vllm_ref.py      vLLM reference ceiling
scripts/gpu_run.py   the whole GPU pipeline -> results/summary.txt
notebooks/           Kaggle/Colab GPU + scale notebooks
DESIGN.md            architecture as it is, the quarter plan, benchmark methodology
docs/                writeup.md, research.md, frontier/, gpu_run.md
tests/               fast tests + a guarded token-exactness oracle
```

On Apple Silicon the server runs fp16 on MPS (token-exact against CPU fp32
greedy on torch 2.15; bf16 is not and stays off). The MPS matmul failure that
once forced CPU is gone. CUDA runs fp16; CPU fp32.

## CI

GitHub Actions installs with uv, lints the files this quarter touched with
ruff, runs `pytest -q` (fast tests, no GPU, including the OpenAI API tests
against a stub service) and a perf-regression gate (`bench.regression
--check`) that fails the build if paged fragmentation or allocator throughput
regresses past a threshold. It uses a deterministic no-model
proxy so CI needs no GPU. Refresh the baseline with `bench.regression --update-baseline`.

## License

MIT, see [LICENSE](LICENSE).
