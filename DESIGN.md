# nanoserve design

This is the architecture as it exists today, what the December 2026 to
February 2027 quarter adds, and how every number in the README is measured.
Written 2026-12-02. The roadmap it answers to is the "1. nanoserve" section of
the 2027 portfolio roadmap: 1B to 3B model, 90% of the reference's tokens/s at
concurrency 8 and 100% at concurrency 1, TTFT p50 within 10%, benchmark table
in the README by 12-04, parity numbers by 02-28.

## 1. What exists today

nanoserve is a from-scratch LLM inference server in Python and PyTorch. The
model is a stock Hugging Face causal LM (Qwen2.5 family); everything around
the forward pass is written here: the scheduler, the KV-cache memory manager,
the batching layers, the HTTP service, and the benchmark rig. There is one
hand-written kernel (Triton decode attention), CUDA only.

### 1.1 Request and model primitives

- `server/request.py`: `Request` (prompt, sampling params, lifecycle
  timestamps: arrival, schedule, first token, finish; status walks
  `queued -> running -> done | cancelled | timeout | rejected`) and
  `SamplingParams` (max_tokens, temperature, top_p, ignore_eos). Latency
  properties (TTFT, queue delay, end-to-end, TPOT) are computed from the
  timestamps, so every engine reports the same way.
- `server/model.py`: `ModelRunner` wraps the HF model and exposes the two
  primitives every engine is built from: `prefill(ids)` and
  `decode(token, cache, pos)`, plus `decode_many` for speculative
  verification. Device is auto-picked (CUDA, else MPS, else CPU); dtype is
  fp16 on CUDA and fp32 elsewhere.

### 1.2 Scheduler

Each engine owns a worker thread that pulls from a thread-safe queue
(`server/engine.py`). The load generator submits on a real wall clock, so
arrival timing is decoupled from scheduling. The engines form a ladder, each
a single scheduling change from the last:

| engine              | scheduling decision                                                                                                         | KV layout                              |
| ------------------- | --------------------------------------------------------------------------------------------------------------------------- | -------------------------------------- |
| `naive`             | one request start to finish                                                                                                 | per-request DynamicCache               |
| `static`            | collect up to N (or wait `max_wait`), run until all finish                                                                  | left-padded contiguous batch           |
| `continuous`        | every decode step: evict finished rows, admit waiting ones up to `max_batch`                                                | left-padded contiguous batch           |
| `paged`             | continuous, but admission gated by the block budget; a request that can never fit is rejected rather than wedging the queue | block pool + per-sequence block tables |
| `paged_fused`       | paged, decode attention reads the pool through the block table (Triton, CUDA)                                               | block pool                             |
| `paged_fused_graph` | fused step captured in CUDA graphs, one per batch bucket                                                                    | block pool                             |
| `paged_fused_cpp`   | fused, block bookkeeping in the C++ allocator (`cpp/`)                                                                      | block pool                             |
| `paged_fused_pp2*`  | two interleaved half-batches for a pipeline-sharded model (2 GPUs)                                                          | block pool per stage                   |
| `spec`, `spec_cont` | prompt-lookup speculative decoding, single-sequence and inside the batch                                                    | contiguous / paged                     |

Continuous batching is iteration-level scheduling (Orca): the batch is
re-decided every decode step. New requests are prefilled as one left-padded
group and merged into the running batch's KV; finished rows are evicted and
their slots reused immediately. There is no chunked prefill: a long prompt
admitted mid-run stalls that step for every running sequence (measured and
documented as the TTFT/TPOT trade-off we chose not to hide).

Request lifecycle features in the scheduler: cancellation (a cancelled row
is evicted mid-step and its blocks returned before the caller is notified),
per-request deadlines (evicted on breach), and admission rejection for
requests larger than the whole pool. A chaos harness (`bench/cancel_chaos.py`)
asserts zero block leakage across thousands of abort cycles.

### 1.3 KV cache

Two substrates behind one `BatchState` interface (`add / step / evict`):

- Contiguous (`server/batched.py`): one DynamicCache for the batch, left-
  padded so the newest token is always in the last column. True per-row
  position ids keep RoPE correct; a mask hides the pad columns. Growth means
  concatenating a column per step; admission means padding the new rows to
  the batch's current length. Fragmentation is the gap between shortest and
  longest sequence (measured 68% on length-skewed workloads).
- Paged (`server/paged_cache.py`, `server/paged_exec.py`): per layer, key and
  value pools of shape `[num_blocks, block_size, n_kv_heads, head_dim]`. A
  sequence holds a block table; token position `p` lives at linear slot
  `table[p // block_size] * block_size + p % block_size`. The allocator is a
  free-list stack with O(1) alloc/free. On admission a sequence reserves its
  whole potential span (prompt + max_tokens) at block granularity, so decode
  never runs out of memory and there is no preemption/recompute path;
  admission control is the backpressure. Fragmentation falls to 4%. On the
  non-fused path each decode step gathers the batch's KV into a contiguous
  tensor with one `index_select` per layer and scatters the new token back;
  that gather is the paged engine's throughput cost against contiguous: 15%
  on the T4 (206.0 against 242.8 tok/s, `results/summary.txt`; an earlier
  T4 run in `docs/writeup.md` measured 16.3%, provisional: its output was
  not committed), and about 6% on CPU in
  `docs/writeup.md`, inside that box's run-to-run noise. The fused path
  (Triton) removes it on CUDA.

Prefix caching started as a study module (`server/prefix_cache.py`): a list
of cached prefixes, longest-common-token-prefix lookup, suffix-only prefill
through `decode_many`, verified token-exact. When this section was written it
was not wired into the serving engines; section 2 item 4 has since added
block-level prefix sharing to the paged engine (`server/prefix_blocks.py`,
`serve.py --prefix-cache`).

KV quantization (`server/kv_quant.py`) is also a study module: 8-bit kept
perplexity (27.9 against 28.7 for fp16, 0.92 top-1 agreement), naive 4-bit
collapses. Not in the serving path.

### 1.4 HTTP API

`serve.py` plus `server/service.py` run an `http.server.ThreadingHTTPServer`
in front of one engine. Endpoints:

- `POST /generate {"prompt", "max_tokens", "stream"}`: JSON reply, or
  server-sent events with one token piece per event when `stream` is true.
- `GET /metrics`: Prometheus text (accepted, completed, shed, cancelled,
  timed out, queue depth, throughput, TTFT p99).
- `GET /healthz`: 200, or 503 while draining.

Behaviours: load shedding with 503 once pending + active reaches
`--max-queue`; a 400, sent before any header, for a request the engine could
never run (longer than the KV pool, an empty prompt, one that is not valid
Unicode, a non-finite temperature); cancellation on client disconnect (the
failed write cancels the request and the engine frees its blocks); bounded per-stream token buffers so
a slow reader is shed instead of stalling the shared batch; per-request
timeouts; graceful drain on SIGTERM; structured per-request lifecycle logs.
Sampling over HTTP is greedy only (temperature is forced to 0). The
OpenAI-compatible `/v1` surface was added later; section 2 describes it.

### 1.5 Benchmark rig

`bench/` holds the open-loop Poisson load generator (`workload.py`), the
Azure trace replay, the metrics (`metrics.py`: throughput, TTFT/e2e/queue
percentiles, TPOT, goodput under an SLO), the N-run noise-floor tool
(`repeat.py`: mean, 95% CI, "distinguishable only if the CIs do not
overlap"), the perf-regression gate CI runs without a model, and a dozen
ablation studies (speculative decoding, prefix caching, KV quant, roofline,
scale, fragmentation). `bench/vllm_ref.py` drives the same workload through
vLLM's `AsyncLLMEngine`; it only runs on Linux/CUDA.

### 1.6 Where the numbers came from

Every absolute number in the README before this quarter came from a Kaggle
T4 (fp16) or from CPU fp32 on a laptop. The 86%-of-vLLM at 0.5B and 60% at
3B figures, and the vLLM scheduler bug report, are T4 results and are kept in
the README labelled as such. Nothing had been measured on this machine
against a reference that runs on this machine. That is what this quarter
fixes first.

## 2. What the December to February quarter adds

The roadmap lists continuous batching, paged KV cache, prefix caching and an
OpenAI-compatible API for this quarter. Two of those already exist (section
1), so the honest list is:

1. **The benchmark harness, on this machine, against a reference that runs
   here** (`bench/compare.py`, section 3). One command produces the README
   table with a noise floor. Done first because hosts read the README before
   the call.
2. **OpenAI-compatible HTTP API**: `POST /v1/completions`,
   `POST /v1/chat/completions` (streaming and not, with `usage`), and
   `GET /v1/models`, so the same client code benchmarks nanoserve and the
   reference, and so anything that speaks OpenAI can point at nanoserve. The
   old `/generate` stays. Added 2026-12-03: `stop` (string or up to four
   strings, OpenAI semantics: cut before the match, never streamed past
   it, `finish_reason: "stop"`), `stop_token_ids` (the vLLM extension),
   `top_p`, and `usage.prompt_tokens_details.cached_tokens`. Parameters
   nanoserve does not implement return 400 instead of being silently
   ignored: `n`/`best_of` above 1, `logprobs`, `top_logprobs`, `echo`,
   `presence_penalty`, `frequency_penalty`, `logit_bias`; `seed` is
   accepted and ignored (greedy is deterministic anyway). Stop strings are
   matched by the service on the decoded text (`server/stops.py`), holding
   back any suffix that could still become a stop so a stream never emits
   text that is later cut; a match ends the request through the engine's
   cancel path with status done, so its KV blocks come back on the next
   scheduling pass. Verified on 0.5B in `tests/test_stop_sequences.py`.
3. **Make the Mac path fast enough to be worth comparing.** Today the Mac
   runs fp32 on CPU because MPS matmul was broken for this model at the time.
   The quarter's first engineering item is to re-establish MPS as the device
   (torch 2.15 on this machine; the README's Layout section records the
   result: fp16 on MPS is token-exact against CPU fp32 greedy, bf16 is not),
   pick the fastest dtype that stays token-exact
   against CPU fp32 greedy, and remove the per-step Python overhead that the
   T4 work already identified (CUDA graphs are not available on MPS, so the
   lever here is fewer, larger ops per step and a fused decode-attention
   path that does not materialize the gather).
4. **Prefix caching in the serving path** (built 2026-12-03,
   `server/prefix_blocks.py`): the paged allocator reference-counts blocks
   and indexes every full block by a chained hash of the token prefix it
   holds, verified against the stored tokens, so a request whose leading
   blocks are already in the pool points its block table at them and
   prefills only the suffix. Unreferenced cached blocks sit in an LRU set
   and are reclaimed only when the free list is empty. Blocks are indexed
   after prefill and again at release, so the next turn of a chat hits on
   this turn's reply. Token-exact against naive on 0.5B
   (`tests/test_prefix_equivalence.py`: shared system prompt, mixed
   hit/miss batches, multi-turn, eviction under pressure). Exposed as
   `serve.py --prefix-cache` (off by default until measured), per-request
   `usage.prompt_tokens_details.cached_tokens` and
   `nanoserve_prefix_*` metrics. Still to measure, in a quiet window: TTFT
   p50 and tokens/s on a shared-prefix workload against llama.cpp's own
   prompt cache; then decide the default. The first attempt (2026-12-03,
   `bench.compare --workload shared-prefix`, about 640-token prompts)
   aborted under the harness's swap-growth gate (swap grew 3.5 GB while
   nanoserve served concurrency 8 with a 424-block pool), so nothing was
   written; the run needs a smaller pool or the 0.5B on this 16 GB box. Not yet on the fused or graphed
   paths.
5. **Admission and prefill at concurrency.** The clean concurrency-8 cell of
   the provisional 08:27 attempt on 2026-12-03 (section 3.5; no result file
   from it is committed, so this cannot be re-derived) put nanoserve's
   TTFT p50 at 573 ms vs 272 ms; that attempt's concurrency-32 cell was
   contended and is not quoted. The paged engine admitted pending
   requests one per `add()` call, a separate batch-1 prefill each, and
   streamed nobody's first token until the whole pass was done: a burst of
   32 arrivals paid 32 serial prefills before any client saw a byte.
   Fixed 2026-12-03 (`PagedContinuousEngine._run`): one scheduling pass
   admits everything that fits the block budget as one batched prefill, the
   budget tallied against each request's whole-span reservation so the
   batch cannot overdraw the pool; the contiguous engine already did this.
   Token-exact, and the rejection and cancel guarantees hold
   (`tests/test_batched_admission.py`, `tests/test_cancel.py`). The
   committed table, measured after this change (2026-12-03 17:48,
   `results/compare.json`), reads 282 vs 271 ms at concurrency 8 and 771 vs
   92 ms at concurrency 32. The two measurements are different sessions, so
   the concurrency-8 drop is consistent with this change but no A/B run
   isolated it. Chunked prefill (prefill
   chunks interleaved with decode steps, so running sequences do not stall
   while a burst is admitted) stays on the list if the TPOT tail at
   concurrency 32 shows the stall past the noise floor.
6. **Structured output: JSON-schema constrained decoding** (built
   2026-12-03, `server/constrained.py`; roadmap row "0 schema violations on
   a 1,000-case suite"). The schema compiles to a character-level pushdown
   automaton: object keys, separators and canonical whitespace (`, ` and
   `: `) are literals, values are their type's grammar (JSON strings with
   escapes and `maxLength`, the JSON number DFA with `integer` disallowing
   fraction and exponent, `enum`/`const` as alternatives, `true`/`false`/
   `null`, arrays with `minItems`/`maxItems`, nested objects). A token is
   allowed when every one of its characters is a valid transition from the
   state the previous one led to, so one token may close a string and start
   the next key; tokens that decode to a partial UTF-8 sequence are never
   allowed, nor are special tokens; EOS is allowed exactly when the document
   is complete (a trailing top-level number may also be extended). Masks
   are computed per automaton state by running the vocabulary through the
   automaton, bucketed by first character so a structural state touches a
   few hundred tokens rather than 151k, cached per schema (string positions
   with more room left than the longest token share one mask), and the
   device-side boolean mask is cached too. The constraint is applied per
   row before sampling in `_sample_batch` and in the naive engine, so it
   composes with batching, paging and prefix caching. API:
   `response_format: {"type": "json_schema", "json_schema": {"schema":
   ...}}`; `json_object` and schema features outside the subset (type
   unions, `anyOf`, `additionalProperties`, enums whose JSON encodings are
   prefixes of one another) return 400 rather than being partially
   honoured. Verified: `tests/test_constrained.py` (random valid instances
   of several schemas accepted, mutations rejected, masks equal brute
   force over a toy vocabulary); `tests/test_constrained_decoding.py`
   (0.5B, every output validates with jsonschema, streaming too). The
   1,000-case suite is `bench/constrained_suite.py` (random nested
   schemas, prose prompts, jsonschema validation of every output,
   constrained vs unconstrained decode rate); the 12-case daytime smoke on
   the 0.5B (CPU, `results/constrained_suite_smoke.json`) gave 0
   violations at 26.0 tok/s constrained vs 29.5 unconstrained, within the
   load-2 noise of a single run; the full suite and the cost on MPS run in
   the next quiet window. Cost model: the first visit to an automaton
   state narrows the sorted vocabulary by the characters the automaton
   forces next (so the 53k space-initial tokens cost one bisect) and
   string bodies come from one vectorised per-context cost vector; later
   visits are a cached boolean `masked_fill`. Profiled on the 0.5B: about
   0.5 ms per step for the mask against a 33 ms step, plus 0.6 s once per
   service to index the vocabulary. The first version charged an
   in-progress `\u` escape zero characters of string room, which let the
   model open an escape at `maxLength` and then, the mask and the
   automaton disagreeing, run unconstrained; the 0.5B oracle caught it
   and the constraint now flags any such disagreement (`broken`) instead
   of going quiet. The first full suite on MPS (1.5B-Instruct, 1,000
   cases, `results/constrained_suite_before_budget.json`) had one
   violation, and it was not a masking bug: case 359 kept extending
   32-digit integers in an unbounded array until `max_tokens` cut the
   document mid-number. A mask that is only locally valid cannot promise a
   complete document under a token budget, so the constraint now knows the
   budget: the automaton computes the length of the shortest completion
   from any state (breadth-first over states, memoized), the masker caches
   per state the shortest completion after each allowed token, and once a
   token would leave more to close than tokens remain, it is masked. Every
   structural character exists as a single token, so stepping along the
   shortest completion always stays within budget: if the schema's
   shortest document fits in `max_tokens`, the output is complete. Tested
   with an adversarial driver that always prefers to extend (digits,
   `[[`, `{"`) at budgets down to the exact minimum
   (`tests/test_constrained.py`). The remaining work is a
   per-token mask for `additionalProperties`/free-form objects, and
   `minLength`/`pattern`, none of which the roadmap row needs. On
   2026-12-23 the row was also met on the served T4 engine
   (`paged_fused_graph`, 8 requests at a time): 0 violations and 0 errors
   over the same 1,000 cases, predicted before one Kaggle session
   (`docs/constrained_t4.md`). The budget matters to benchmarks too: that
   session's A/B rounds gave constrained requests a budget equal to their
   own earlier length, and the budget closed documents early.
7. **Speculative decoding with a draft model, in the serving path** (built
   2026-12-03, `server/spec_draft.py`; roadmap row "1.8x or better on
   greedy generation"). The earlier speculative work used prompt lookup
   (no draft model) and was a study, not a served engine. `spec_draft`
   runs a small same-tokenizer model (Qwen2.5-0.5B-Instruct for the
   1.5B/3B-Instruct targets) with its own KV cache: it proposes k tokens
   greedily, the target verifies them in one forward and keeps the
   longest prefix equal to its own argmax plus its own next token, and
   both caches are cropped to the committed length. k adapts per request
   (one longer after a fully accepted round, halved after a round with
   nothing accepted, between 1 and `--draft-k`). Exact under greedy by
   construction. Sampled and constrained requests decode on the target
   alone on the same worker; speculative sampling with rejection is not
   built. Batch 1, because the roadmap's claim is a low-concurrency
   latency claim; the batched prompt-lookup engine (`spec_cont`) is where
   speculation under load is studied. Verified: fake-model tests check
   the acceptance and cache bookkeeping for perfect, partly wrong and
   useless drafts, EOS, cancel and fallback
   (`tests/test_spec_draft_logic.py`). The 0.5B oracle checks token
   exactness with full acceptance and with forced rejections, and through
   the service with streaming and stop strings (`tests/test_spec_draft.py`).
   Exposed as `serve.py --engine spec_draft --draft-model ...` with
   `nanoserve_spec_*` metrics. Measured by `bench/spec_draft_study.py`
   (plain vs speculative on the same prompts, alternating order, outputs
   must match, code / rewrite / prose groups) in the next quiet window.
   The CPU smoke only checks the plumbing: the 0.5B drafting for itself
   gives 0.72 to 0.75x, as expected when the draft costs as much per
   token as the target. Measured on MPS, 0.5B-Instruct drafting for
   1.5B-Instruct, batch 1, 128 tokens, 5 runs; the committed
   `results/spec_draft.json` is the quiet rerun under the bench lock
   (commit 154bd97, clean tree, 2026-12-03 23:52 local time): code 1.40x
   (1.40 to 1.41, acceptance 0.76, 4.7 tokens per target forward),
   structured rewrites 1.27x, open prose 1.00x (acceptance 0.51), as in
   the README. The roadmap's 1.8x is not reached here.
   The ceiling is the draft's cost: on MPS the 0.5B decodes at about half
   the 1.5B's step time, not the ~1/5 its size suggests, likely because a
   batch-1 step is launch-bound, so even 4.7 tokens per verify buy only
   1.4x. The
   levers are a cheaper draft (n-gram/prompt lookup, or a 2-layer head in
   the EAGLE style) and a GPU where the step is bandwidth-bound. In fp16
   the speculative and plain outputs can part ways on a near-tie: one prose
   prompt of three diverged at token 32 in every run (the k-token verify
   forward rounds differently from k one-token steps). The first run of
   the study aborted on it; the study now records exact rows and the first
   divergence, and `--strict` aborts for CPU fp32 runs, where the oracle
   is exact. First lever built: hybrid drafting (`--draft-lookup N`).
   Prompt lookup on the last N tokens proposes first, at no forward cost and
   up to 10 tokens; the 0.5B runs only on a miss and catches its cache up
   lazily. Exactness and the bookkeeping are tested against fake models
   (`tests/test_spec_draft_logic.py`); the speedup, measured by
   `bench.spec_draft_study --lookup 3 --label hybrid`
   (`results/spec_draft_hybrid.json`), is 1.34x on structured rewrites
   (1.30 to 1.38, clear of plain drafting's 1.24 to 1.29), with code and
   prose within noise of plain drafting. Fixed alongside: `serve.py --engine spec_cont`
   crashed at startup because the engine did not accept the service's
   streaming callbacks; it now streams every committed token and honours
   cancel, deadlines and stop strings.
8. **Weight-only int8 and int4** (built 2026-12-03,
   `server/weight_quant.py`; roadmap row "int8 and int4 weight
   quantization"). Every linear layer in the decoder blocks is replaced by
   a module that keeps integer weights and calls torch's fused weight-only
   matmul (`_weight_int8pack_mm`, `_weight_int4pack_mm[_for_cpu]`, both
   present on CPU and MPS in torch 2.15), so the full-precision weight is
   never rebuilt. int8 is symmetric per output channel. int4 is asymmetric
   per group of 128 input channels. Asymmetric scales were chosen by
   measurement on the 0.5B: perplexity 24.5 against 29.5 for symmetric and
   20.0 unquantized. A per-group clipping search lowered weight error but
   raised perplexity to 42.1, so it is off. Embeddings and the tied LM head
   stay in the model dtype. Not token-exact, so quality is gated rather
   than equal: `tests/test_weight_quant_model.py` holds int8 within 3%
   perplexity and 0.95 top-1 agreement and int4 within 40% and 0.70, and
   checks that paged batching stays token-exact over a quantized model.
   Daytime CPU smoke on the 0.5B (`results/weight_quant_smoke.json`, load
   about 2.5, two repetitions, not README material): int8 50.3 tok/s
   (50.0 to 50.5) against 31.1 (30.7 to 31.5) at batch 1, +0.7%
   perplexity, 0.99 agreement; int4 36.0 (34.5 to 37.4) and +22%
   perplexity. The 0.5B is the hard case for int4. Measured on MPS, 2026-12-03,
   1.5B-Instruct (`results/weight_quant.json`, 2 repetitions): int8 cuts
   the weights from 2944 to 1696 MiB, perplexity 13.365 to 13.358 (0.988
   top-1 agreement), batch-1 decode 24.6 to 36.0 tok/s, but batch 8 drops
   from 158.9 to 148.5: `_weight_int8pack_mm` is a matrix-vector win and
   a matrix-matrix loss on MPS. int4: 1109 MiB, +10.7% perplexity, 0.855
   agreement, 44.2 tok/s at batch 1, 146.3 at batch 8. So weight-only
   quantization here is a single-stream latency tool, not a throughput one.
   The first 3B run finished its first repetition and then ran out of GPU
   memory loading the next fp16 copy on the 16 GB machine, and wrote no
   result file. The fix is one subprocess per (repetition, mode) so each
   load starts from a clean allocator. The rerun with it
   (`results/weight_quant_3b.json`, commit 154bd97, `isolated_loads`)
   gives, as in the README, int8 5886 to 3242 MiB at perplexity 11.340
   against 11.329, and int4 2000 MiB at 13.127 (+15.8%); its speeds are
   not quoted because the machine swapped during the run (8.2 GiB of swap
   in use at the start). `bench.compare --quant` paired with a Q8_0 or Q4_0
   GGUF (so the row is like for like) is still to run. Not built: activation
   quantization, GPTQ/AWQ-style calibration, a quantized LM head.
9. **The scheduler and service under CI** (2026-12-03, from the portfolio
   review). `tests/tiny.py` builds the real `ModelRunner` around a random
   2-layer Qwen2 (hidden 64, byte-level tokenizer, no download), and
   `tests/test_engines_tiny.py` drives the CPU engines and
   `InferenceService` with it on every push. CI also lints and
   format-checks the whole tree, builds the C++ extension so its tests run,
   and runs the model-loading oracles weekly. The tiny tests found three
   bugs, each
   fixed with a test that fails without the fix:
   - Admission could overshoot `--max-queue`: the depth check and the
     enqueue were separate steps, so a burst of concurrent submits all saw
     room. The service now owns an in-flight counter, checked and reserved
     under one lock and released when a request finishes; 20 concurrent
     submits against a limit of 6 admit exactly 6.
   - The gather-path paged step let rows that had finished but were not yet
     evicted keep writing KV and advancing their length, which ran past
     their block reservation (an IndexError at small block sizes). Finished
     rows now neither write nor advance. The fused and graphed CUDA paths
     have the same shape and were not changed or retested here; that needs
     a CUDA box.
   - Streaming emitted U+FFFD when a multi-byte character was split across
     tokens. Trailing replacement characters are now held back until the
     next token completes them, and flushed at finish.

10. **Paged decode attention as a Metal kernel** (2026-12-03,
    `server/kernels/paged_attention_metal.py`; roadmap row "custom attention
    kernel ... Metal on the Mac"). The Mac counterpart of the Triton kernel:
    one decode step's attention read straight from the paged pool through
    the block table, compiled at startup with `torch.mps.compile_shader`.
    One threadgroup per (sequence, query head), four simdgroups of 32
    lanes; simdgroup s takes tokens s, s+4, ...; each lane holds head_dim/32
    elements of q and of the output; q.k is a `simd_sum`; the softmax is the
    online (running max, running sum) form, so K and V are read once; the
    four partials merge through threadgroup memory; fp32 accumulation. GQA
    maps query head h to KV head h / (H / Hkv). The fused paged engine uses
    it on MPS for fp16 decode steps (`NANOSERVE_METAL=0` restores the
    gather + SDPA fallback for A/B runs); prefill is unchanged. Verified
    against dense attention over the same pool (`tests/test_paged_metal.py`:
    GQA, lengths ending mid-block, length 1, scattered block ids, head_dim
    64 and 128) and token-exact against the README's gather engine on
    Qwen2.5-1.5B-Instruct at batch 1, 8 and 32 (`bench/metal_study.py`,
    `results/metal_study.json`, 5 runs, path order rotating). Throughput
    against the gather engine: +3.5% at batch 1 (ranges do not overlap,
    26.14 against 25.25 tok/s), 1.13x at batch 8, 1.20x at batch 32; the same handle path without the kernel (slot gather
    + SDPA per layer) is 0.81 to 0.83x, so the gain is the kernel, not the
    plumbing. The README's comparison table still runs `--engine paged`
    and is re-measured with `paged_fused` in the next quiet window.
11. **Multi-LoRA serving** (2026-12-03, `server/lora.py`; roadmap row "50
    LoRA adapters hot-swapped with under 5% throughput cost"). Each target
    projection (q/k/v/o by default) is wrapped once at startup; adapters
    live in per-projection slot banks (A [S+1, R, in], B [S+1, out, R],
    zero-padded to the bank's max rank, slot 0 all zeros = base model).
    Every row of a batch carries its slot, and the forward adds
    scale * (x A[slot]^T) B[slot]^T with two batched matmuls over gathered
    per-row weights: the BGMV shape from Punica and S-LoRA, in plain torch.
    A batch where every row is on slot 0 skips the adapter math. Hot swap:
    `load()` and `unload()` only queue work; the engine thread applies it
    before its next forward, so slot tensors never change under a running
    forward, and a slot is reused only after every request admitted with
    the old adapter has finished (refcounts). PEFT format in
    (`adapter_config.json`, `adapter_model.safetensors`). The OpenAI
    `model` field picks the adapter and `/v1/models` lists them;
    `serve.py --lora NAME=PATH`, and `--lora-admin` adds
    `POST /v1/adapters` and `DELETE /v1/adapters/NAME` (refused with
    `--public`, since it reads local paths). Paged and fused paged engines;
    not with the prefix cache (a cached block's KV depends on the adapter
    that wrote it) or CUDA graphs. Verified on the tiny model
    (`tests/test_lora.py`): an adapter row reproduces the base model with
    that adapter merged into its weights, token for token, in a batch
    mixing base rows and two adapters, on both decode paths; unload during
    decode keeps the in-flight request's weights; HTTP routing, 404 for an
    unknown model, admin endpoints off unless asked and never on the public
    handler. Throughput cost measured by `bench/lora_study.py`.
12. **Metrics and tracing** (2026-12-03, `server/telemetry.py`). `/metrics`
    is now valid Prometheus exposition (HELP and TYPE on every family;
    checked by a parser in `tests/test_telemetry.py`) and adds cumulative
    histograms for time to first token, time per output token, end-to-end
    latency, queue wait, prompt and output lengths, observed once per
    finished request so the decode loop pays nothing; counters by status
    and finish reason and by adapter; gauges for running rows, free and
    total KV blocks, adapters loaded. The older summary gauges keep their
    names. `serve.py --trace-file trace.json` writes Chrome trace events
    (open in ui.perfetto.dev): one track per request with queued, prefill
    and decode spans, counter tracks for queue depth. A W3C `traceparent`
    request header is joined (its trace id lands on the spans) and echoed
    with this server's span id; a malformed one starts a fresh trace.
13. **Tensor parallel** (2026-12-03, `server/tensor_parallel.py`; roadmap
    row "2-GPU 8B serving at 1.7x single-GPU throughput"). Megatron
    split: q/k/v and gate/up column-parallel, o_proj and down_proj
    row-parallel with one all-reduce each, embeddings replicated, so each
    rank holds 1/N of the layer weights and of the KV heads and computes
    identical logits. The LM head was replicated too until 2026-12-23; it
    is now split by vocabulary, and an all-gather gives every rank the full
    logits (`VocabParallelHead`, `NANOSERVE_TP_VOCAB_HEAD=0` for the old
    form; [docs/tp7b_gap.md](docs/tp7b_gap.md)). HF's Qwen2 modules run unchanged
    on the shards. Only rank 0 serves and schedules: its paged batch state
    broadcasts each operation (init, add, step, evict) over a gloo group,
    and workers replay them, so every all-reduce lines up; each step
    carries rank 0's tokens and a worker that sampled differently adopts
    them and counts a mismatch. Ranks load one at a time, so host memory
    peaks near one full checkpoint. `serve.py --tp N` (paged engines, not
    yet with LoRA, speculation or quantization). Verified on CPU with gloo
    (`tests/test_tensor_parallel.py`: two processes, the tiny model, both
    decode paths, an admission mid-decode, token-exact against the
    unsharded model, zero mismatches). The GPU numbers come from Kaggle's
    two T4s (`bench/tp_check.py` for greedy agreement and
    `bench.compare --servers nanoserve nanoserve_tp`). First measurement,
    2026-12-04, 3B-Instruct on Kaggle's 2xT4 (`results/compare_t4_tp.json`):
    served with `--tp 2` it is 0.74x the single-T4 tokens/s at concurrency 8
    and 0.79x at 32 (TPOT 72.6 against 53.7 ms at 8); TTFT p50 at 32 is
    lower, 335 against 475 ms, consistent with prefill (compute-bound)
    splitting better than decode. A negative
    result against the roadmap's 1.7x, though at 3B: the roadmap row is for
    8B, which these runs do not test. Likely cause, not yet isolated: the
    T4s share PCIe with no NVLink, each step adds 72 all-reduces plus one
    gloo control broadcast, and a 3B decode step on a T4 is launch-bound,
    so the halved weight reads save little while every sync point puts both
    ranks in lockstep with each other's CPU jitter, on a host that also runs
    the HTTP server and the load generator: 4 cores for two ranks, the
    server and the client (`environment.cores`). The same
    session's `tp_check` reported 13/16 rows token-exact and a 1.41x
    speedup (both invalid, see below); a second run with a full-batch
    warm-up and 3 timed runs gave the same, also invalid, 1.42x, which ruled
    out the warm-up explanation I first wrote here. The real cause: its single-GPU baseline was built with
    `device="cuda:0"`, and `pick_dtype` matched only the bare strings
    "cuda" and "mps", so that baseline ran fp32 while the ranks ran fp16.
    Both the speedup and the row agreement compared different precisions,
    so both are invalid; neither is committed. `bench.compare` now records
    each nanoserve server's `GET /info` (device, effective dtype, weight
    dtype, tp) per cell, so the served runs' precision is in the file. `pick_dtype` now keys on the device type
    (`tests/test_model_dtype.py`) and `tp_check` asserts both paths' dtype.
    The served comparison was unaffected (`--device cuda`) and a second
    session reproduced it, 0.75x and 0.80x
    (`results/compare_t4_tp_rerun.json`). The fixed `tp_check` (fp16 both
    paths, clean tree at 1dc0ca0, `results/tp_check.json`) agrees with the
    served numbers: 0.76x at batch 16 (232 against 307 tok/s), 13/16 rows
    identical to the single GPU, first divergence at token 88, 0 control
    mismatches. Next: a per-step breakdown (all-reduce time, control
    broadcast, idle) to say which part of the step the second GPU loses.
14. **Status page** (2026-12-03). The outside probe
    (`.github/workflows/uptime.yml`, every 15 minutes from a GitHub
    runner) now also renders `uptime/STATUS.md` and a 90-day bar SVG on
    the `uptime` branch from the probe log (`bench/uptime.py render`):
    current state, uptime over 24 hours, 7, 30 and 90 days, outages,
    longest outage and the largest gap between probes, so a thin record is
    visible as thin.
    GitHub's schedule is slow to start. The workflow landed on main in
    14406ab (2026-12-03 22:45Z); with no scheduled run by 2026-12-04 04:09Z
    it was disabled and re-enabled (`gh workflow disable/enable`), and there
    was still none at 05:19Z. The first scheduled run fired 2026-12-04
    13:52Z, about 15 hours after it landed and 10 after the re-enable.
    It was the only scheduled run in the first 19 hours, so on 2026-12-04
    the workflow was changed to chain itself: a dispatched run probes every
    15 minutes for 5.5 h, committing each probe, then dispatches the next
    run (separate concurrency groups keep a cron run from displacing a
    pending chained one); the cron stays as a fallback that restarts the
    chain when no chained run is queued or running. That run's probe got no
    answer within 20 s while the server process was up (it had been running
    since about 22:39Z the day before); it stays in the record as a failed
    probe with the cause not established.
    On 2026-12-04 the uptime percentage stopped being a target (it is still
    reported). The endpoint is instead tested by a 72 h soak from outside
    (`bench/soak.py`, `.github/workflows/soak.yml`): a stdlib-only client on
    a GitHub runner sends streamed chat requests as Poisson arrivals at 3 a
    minute (under the per-client limit of 20, so any 429 there is a
    failure), `max_tokens` 32 to keep the Mac's duty cycle low, /healthz
    every minute, and every two hours a burst of 30 one-token requests from
    one client, which must draw some 429s with Retry-After and no 5xx. A
    leg runs 5.7 h (a job's limit is 6), commits its CSV and the rendered
    `STATUS.md` to the `soak` branch, then dispatches the next leg until the
    legs cover 72 h; silences over 5 minutes are gaps, not uptime.
15. **Compiled graph step** (2026-12-04, `server/kernels/graph_step.py`
    `compiled_layers`, engine `paged_fused_graph_compiled`). While the
    CUDA graph is captured, each decoder layer's and the final norm's
    `forward` is swapped for `torch.compile(forward, dynamic=False)`, so the
    graph records inductor's fused Triton kernels; the originals are
    restored afterwards, also on an exception. Dynamo breaks the graph at
    paged attention (a Triton kernel reading the pool through the block
    table), so each layer compiles as the pieces around it.
    `cache_size_limit` is raised to 64 (one entry per layer and batch
    bucket) and `emulate_precision_casts` keeps fp16 rounding where eager
    has it (meant to keep the output token-exact; not ablated). Measured on a
    Kaggle T4 at `cc15c43` against the plain graphed engine in the same
    session (README, "Compiling the graphed step"): 1.06x at batch 8 and
    1.04x at batch 32 direct, about 1.06x and 1.05x served, every row
    token-exact. Costs: the first capture compiles for about a minute.
    Among the remaining small kernels are a concatenation and an indexing
    kernel (56 calls each) that by name look like the rotary concatenation
    and the KV writes next to attention, which compilation cannot reach; a
    fused rotary + KV-write + attention kernel is being tried for them.
16. **Serving loop** (2026-12-04, `server/loopprof.py`, `server/service.py`,
    `server/paged_exec.py`). The served TPOT sat 3.3 ms above the decode
    step at batch 8 and 7.1 ms at batch 32 on the T4, against 0.5 and 2.1
    ms for vLLM, so the loop around the step was timed before changing it:
    `NANOSERVE_LOOP_PROF` splits every pass into admission, eviction, step
    and delivery by batch size and dumps the totals atomically. Two changes
    came out of it. Incremental detokenization keeps per-row decode state
    and decodes only the new tokens, holding back an incomplete UTF-8 tail
    so a stream never emits a split character (`tests/test_detok.py`).
    Overlap splits a step into launch and retire: the engine issues step
    n+1 on the GPU, then retires step n, whose sampled tokens were copied
    into one half of a pinned double buffer, so host bookkeeping runs while
    the GPU works. Step n+1 is not issued on a pass that admits requests
    or is stopping. When a row finishes at step n, step n+1 (which already
    ran that row) is drained at once so the row can be evicted: the
    finished row's extra sample is discarded, the others keep theirs, and
    that pass runs without overlap. Measured on a Kaggle T4,
    commits in sequence in one session (README, "The serving loop"): at
    batch 32 the pass fell from 30.9 to 28.7 ms and served throughput at
    concurrency 32 rose from 963.0 to 1,032.0 tok/s; at concurrency 8 the
    changes are within a few percent. Drift over the session is not
    separated from the changes.
17. **Fused rotary + KV write + paged decode attention** (2026-12-04,
    `server/kernels/fused_rope_attention.py`; roadmap row "custom attention
    kernel", the CUDA half; item 10 is the Metal half). Behind
    `NANOSERVE_FUSED_ATTN` (unset: on for the single-device paged fused
    engines on CUDA, off elsewhere, docs/fused_default.md; it was default 0
    until then). With 1, each eligible attention
    module (Qwen2/Llama/Mistral) takes q/k/v straight from the projections
    and one Triton launch per layer (two with split-K) does rotary on q and
    k, writes k and v into the paged pool, and runs paged decode attention,
    replacing ~13 small kernels per layer (rotary mul/neg/cat/add for q and
    k, two `index_copy_`, `lens + 1`). It stays CUDA-graph capturable and
    works under the compiled graph engine (the launch sits behind
    `torch.compiler.disable`, the same graph break `cache.update` was).
    Measured on a Kaggle T4, Qwen2.5-1.5B shapes, kernel
    `saviturswarup1/nanoserve-attn` version 2 at a832ff7:
    - Exactness: output and both pools bit-identical to the unfused path
      over GQA groups 1, 4, 6 and 7, head_dim 64 and 128, lengths 1 to 4096 ending
      mid-block and on a block edge, scattered block ids, splits 1 and 4;
      graph replay after new lengths/tables equals eager
      (`results/fused_attn_correct.json`). Served greedy output through
      both graph engines, 32 rows x 128 tokens: 32/32 rows token-exact off
      vs on (`results/fused_attn_serve_t4.json`).
    - Attention block per step (28 layers, each variant in one CUDA graph,
      9 interleaved repeats, means including each variant's first-repeat
      outlier, `results/fused_attn_micro_t4_short.json`,
      context 128): batch 8, 2.47 ms (2.10-4.44) unfused against 1.07 ms
      (0.91-1.94) fused, attention alone 0.98; batch 32, 3.87 (3.71-3.95)
      against 2.43 (2.39-2.54), attention alone 2.35. The fused launch
      costs attention plus about 0.1 ms.
    - Decode step (`bench.stepprof`, 20 steps, two runs per flag
      alternating, `results/stepprof_t4_attn_f{0,1,2}_r{1,2}.json`):
      paged_fused_graph batch 8, 19.1/19.8 ms (18.7-23.3) to 18.1/18.2 ms
      (17.8-18.4), 418/404 to 442/439 tok/s, 1238 to 874 kernels per step;
      batch 32, 25.4/26.2 (24.9-27.0) to 24.6/25.1 (24.4-25.8), within
      noise. paged_fused_graph_compiled batch 8, 18.4/18.3 (17.9-19.6) to
      16.6/17.2 (16.5-19.8), ranges overlap through one 19.8 ms step;
      batch 32, 24.3/25.0 (24.1-25.6) to 23.0/23.5 (22.7-23.6), 1315/1282
      to 1389/1364 tok/s, 839 to 419 kernels per step.
    - Long context (`results/fused_attn_micro_t4_longctx.json`, contexts
      512, 2048, 8192 at batch 1 and 8, splits 1 to 32): the fused launch
      is faster than unfused by mean at every point, by 0.9 to 2.5 ms per
      step (ranges overlap at 8192 tokens, batch 8, where a step is
      32-42 ms). The bigger finding is attention itself: it reaches at
      most 59 GB/s of unique KV on a 320 GB/s card, and the graph engine's
      pinned split count of 1 costs 4x at batch 1, 8192 tokens (17.5 ms
      per step at S=1 against 4.3 at S=32). Split chunks are computed from
      the device lengths, so a fixed split count would be graph-safe; not
      done here.
    - What did not win: (a) version 1 (2f3b4b9, `results/*_v1.json`) wrote
      rotary with plain `*` and `+`; Triton 3.9's default FP fusion folded
      them into one fp16 FMA, rotated k came out an ulp off, and
      paged_fused_graph served 26/32 rows token-exact. Fixed with `mul.rn` /
      `add.rn` inline PTX. (b) Version 1 also took the new token from
      registers inside the attention loop (a `tl.where` per tile) instead of
      store + block barrier; that cost 0.3 to 1.2 ms per step over attention
      alone and was slower than unfused at 8192 tokens, batch 8 (44.7 against
      42.8 ms). (c) A GQA-grouped kernel (flag 2: one program per kv head,
      all six query heads per tile, fp32 `tl.dot`) to cut repeated KV reads.
      Attention block: 31.7 ms (31.3-32.4) against the per-head kernel's
      32.3 (31.7-33.4) at its best split, 8192 tokens, batch 8, within
      noise. Each kernel at its best split elsewhere: slower at 2048 and
      8192 tokens batch 1 and at 512 and 2048 batch 8, faster only at 512
      batch 1 (0.556 against 0.579 ms); within noise at 128 tokens. Decode step (stepprof): within noise of
      flag 1 at batch 8 and 32 in both engines. The per-head kernel's repeat
      reads evidently hit L2; the 59 GB/s ceiling is not redundant DRAM
      traffic. Token-exact through both engines too, but its output is not
      bit-identical to the unfused path: 9 of its 10 correctness cases differ,
      by at most 1.2e-4 (the pools are exact).
    - Served end to end (`results/fused_attn_serve_t4.json`, 32 requests
      x 128 tokens through the engine loop, prefill included, 3 runs):
      paged_fused_graph 1031-1051 tok/s off, 1059-1083 with flag 1,
      1100-1110 with flag 2; paged_fused_graph_compiled 1122-1132 off,
      1124-1142 flag 1, 1105-1133 flag 2. The flag-2 graph gain does not
      show in the per-step profile, so it is not claimed.
    - Flag 3 (2026-12-09) serves the grouped kernel on tensor cores
      (`tc=True`: fp16 operands, fp32 accumulation) with 32-token tiles and
      4 warps for grouped-query models, through `served_kernel_args`; models
      without grouping keep the per-head kernel. On an L4 at the 7B shape
      it took 0.207 to 0.434 of the per-head kernel's time in the attention
      bench (`docs/l4_attn_sweep.md`); served end to end it is measured in
      `docs/l4_tc_serve.md`. Not bit-exact against the per-head kernel.
      Below compute capability 8.0 (a T4 is 7.5) Triton 3.9.0 has no
      tensor-core dot: it falls back to FMA and promotes the operands to
      fp32, so on a T4 flag 3 is the grouped kernel with fp32 dots
      (`docs/fused_default.md`, 2026-12-14).
18. **Decode GEMMs: merged projections and a skinny GEMM** (2026-12-04,
    `server/decode_gemm.py`, `server/kernels/skinny_gemm.py`; T4 runs in
    one Kaggle session, `scripts/kaggle_gemv.py`). At batch 8 a graphed
    decode step spent most of its time in 197 cuBLAS GEMMs; vLLM issues 113
    because it merges q/k/v and gate/up. Two changes, both off by default
    (engine kwargs `merge_proj` / `gemv`, or `NANOSERVE_MERGE_PROJ=1` /
    `NANOSERVE_GEMV_TABLE=<table>`):
    - Merging concatenates q/k/v (with biases) and gate/up once at engine
      construction, one copy of the weights, undone on `stop()`. Token-exact
      against unmerged on the tiny CPU model (paged, fused, the engine, the
      env flag, tensor parallel with both ranks merged). Skipped when LoRA
      adapters are loaded (the wrappers would be bypassed; `LoRABank`
      unmerges a merged model), for quantized and pipeline-sharded models.
    - The skinny GEMM is split-K Triton with a fixed-order reduction
      (deterministic), dispatched per (M, N, K) from a table that
      `bench/gemv_bench.py` writes: torch against the best config with 7
      interleaved repeats, CUDA-graph timing, weights rotated past the L2;
      the kernel is used only where its slowest repeat beats torch's
      fastest.

    The floor. Qwen2.5-1.5B reads 3.087 GB of fp16 weights per decode step
    (28 layers plus the tied 151936 x 1536 lm_head): 9.65 ms at the T4's
    320 GB/s spec, 12.73 ms at the 242.6 GB/s (best of 10 runs) a device-to-device copy
    measured in the same session (`results/gemv_bench_t4.json`). The
    measured batch-8 GEMM time, 13.85 ms merged, is 223 GB/s: 92% of what
    the copy reaches. At batch 8 cuBLAS is already near bandwidth, and
    there is little left for any kernel.

    Results (`results/stepprof_t4_gemv.json`, paged_fused_graph, ctx 64,
    3 interleaved repeats of off / merge / merge_gemv; mean, min-max):

    | B   | variant | GEMM ms/step        | GEMM calls | step ms             | tok/s                  |
    | --- | ------- | ------------------- | ---------- | ------------------- | ---------------------- |
    | 8   | off     | 13.99 (13.92-14.04) | 197        | 19.23 (19.12-19.34) | 416.0 (413.6-418.4)    |
    | 8   | merge   | 13.85 (13.83-13.87) | 113        | 19.11 (19.01-19.23) | 418.7 (416.1-420.8)    |
    | 32  | off     | 18.39 (18.34-18.46) | 197        | 26.55 (26.37-26.67) | 1205.3 (1199.9-1213.7) |
    | 32  | merge   | 17.76 (17.55-18.00) | 113        | 25.91 (25.68-26.27) | 1235.1 (1218.0-1246.0) |

    Merging cuts GEMM time 1.0% at batch 8 and 3.4% at batch 32, outside
    the spread at both. The batch-8 step is within noise; the batch-32 step
    is 2.4% faster, outside the spread. Served through the engine
    (`results/gemv_check_t4.json`, 128 greedy tokens per row, 3 interleaved
    runs): batch 8 goes from 385.7 (382.0-389.4) to 389.9 (387.9-392.3)
    tok/s, within noise; batch 32 goes from 1039.6 (1028.4-1045.5) to
    1054.4 (1046.4-1060.3), +1.4%, outside the spread. Every row is
    token-exact against off: 8/8 and 32/32 for merge and merge_gemv on
    paged_fused_graph, and 8/8 on the compiled graph engine.

    What did not win:
    - tl.dot on the T4. Triton 3.9's dot form ran at 11-40 GB/s against
      torch's 91-237 at M >= 8 (`results/gemv_bench_t4_v1.json`): 4.2-13.8x
      slower. The microbench now tries dot tiles only on sm80 and newer.
    - The GEMV form (CUDA cores, fp32 reduction) at M >= 8. It peaks at 136
      GB/s and falls to 12 GB/s at M = 32, where the per-weight FMAs make
      it compute-bound. It wins 17 cells (1.04x to 2.16x), all at M <= 4.
      The largest is the lm_head at M = 1, where cuBLAS reaches 122 GB/s and
      the kernel 263. At batch 8 and 32, merge_gemv is merge: the table
      covers only the 1, 2 and 4 buckets, and the stepprof cells replay the
      full-batch bucket.

    Where the skinny GEMM wins: batch 1 and 2. This was measured in a second
    session against the committed table (`results/stepprof_t4_gemv_small.json`,
    `results/gemv_check_t4_gemv_small.json`, same method):

    | B | variant | GEMM ms/step | step ms | served tok/s |
    |---|---|---|---|---|
    | 1 | off | 13.59 (13.52-13.63) | 18.19 (17.57-19.39) | 55.0 (54.6-55.4) |
    | 1 | merge | 13.29 (13.28-13.29) | 17.26 (17.22-17.29) | 56.0 (55.6-56.3) |
    | 1 | merge_gemv | 12.24 (12.23-12.24) | 16.41 (16.05-17.13) | 60.7 (60.4-60.9) |
    | 2 | off | 13.82 (13.82-13.83) | 17.78 (17.74-17.82) | 108.6 (107.9-109.4) |
    | 2 | merge | 13.46 (13.45-13.47) | 17.52 (17.49-17.56) | 110.0 (109.3-110.7) |
    | 2 | merge_gemv | 12.31 (12.31-12.32) | 16.47 (16.41-16.50) | 116.3 (115.5-117.1) |
    | 4 | off | 13.97 (13.97-13.98) | 18.08 (18.04-18.12) | 210.8 (210.0-211.9) |
    | 4 | merge | 13.59 (13.59-13.60) | 17.83 (17.81-17.86) | 214.2 (213.1-215.5) |
    | 4 | merge_gemv | 13.51 (13.50-13.53) | 17.83 (17.81-17.85) | 214.1 (212.5-215.4) |

    At batch 1, merge plus the table cuts GEMM time 9.9% and serves 10.4%
    more tok/s than off. At batch 2 the gains are 10.9% and 7.1%. Both are
    outside the spread, and every row is token-exact. At batch 4 the
    kernel's cells barely beat cuBLAS, so the step does not move. Merging
    alone is worth 1.8% served at batch 1, 1.3% at batch 2 (within noise)
    and 1.6% at batch 4.
    - The batch-32 GEMMs, 17.76 ms (174 GB/s), are well off the copy floor,
      but nothing here closed that gap. A tensor-core skinny kernel would
      have to come from somewhere other than Triton's sm75 dot, for example
      CUTLASS or a hand-written mma.sync kernel.

Quarter targets, verbatim from the roadmap: on a 1B to 3B model, 90% of the
reference's tokens/s at concurrency 8, 100% at concurrency 1, TTFT p50 within
10% of the reference. The roadmap names vLLM as the reference. vLLM does not
run on macOS, so on this machine the reference is llama.cpp with Metal, and
the vLLM comparison is a later step on a rented GPU (section 3.3). The README
states which reference each row was measured against.

## 3. Benchmark methodology

### 3.1 Fixed choices

| item             | choice                                                                                                                  | why                                                                                                                                                                                                                      |
| ---------------- | ----------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| model            | Qwen2.5-1.5B-Instruct, fp16 weights                                                                                     | 1B to 3B per the roadmap; fits 16 GB alongside a second server; the same safetensors weights for nanoserve and Qwen's official fp16 GGUF for llama.cpp, so the two servers run the same parameters at the same precision |
| machine          | Apple M4 (4 performance + 6 efficiency cores, 10-core GPU), 16 GB unified memory, macOS 27.2.1                          | the only hardware in the room; the whole table is one box so "same hardware" is true by construction                                                                                                                     |
| software         | PyTorch 2.15.0, transformers 5.25.1, llama.cpp build 12774 (Homebrew, Metal), Python 3.13                               | recorded by the harness into the results JSON                                                                                                                                                                            |
| reference, here  | llama.cpp `llama-server` with Metal, `--parallel N` slots, continuous batching on, flash attention auto, `--ignore-eos` | the fastest mature server that runs on a Mac; it is the realistic competitor for a Mac user                                                                                                                              |
| reference, later | vLLM on a rented CUDA GPU (`bench/vllm_ref.py`)                                                                         | the roadmap's named reference; cannot run here. Those rows will say "rented GPU" and carry their own noise floor                                                                                                         |
| protocol         | OpenAI `POST /v1/completions`, `stream: true`, one HTTP client implementation for both servers                          | removes the client as a variable; TTFT is time to the first streamed token as the client sees it                                                                                                                         |
| decoding         | greedy, `max_tokens = 128`, EOS ignored on both servers                                                                 | deterministic token counts, so tokens/s is a property of the server and not of when the model felt like stopping                                                                                                         |
| prompts          | a fixed bank of 32 short chat prompts (20 to 60 tokens), assigned round-robin, seeded                                   | short prompts keep the measurement about decode throughput and scheduling rather than prefill; prefill-heavy workloads are a separate, later table                                                                       |

### 3.2 Procedure

For each server and each concurrency level C in {1, 8, 32}:

1. Start the server cold, wait for `/v1/models` to answer, then send 4
   warm-up requests at concurrency 1 that are not recorded.
2. Run a closed-loop load: C client coroutines, each sending one request at
   a time back to back, until the shared budget of N requests is used
   (N = 8 at C = 1, N = 32 at C = 8, N = 64 at C = 32). Closed loop at fixed
   concurrency is the right shape for "throughput at concurrency C"; the
   open-loop Poisson generator in `bench/workload.py` remains the tool for
   tail-latency-under-overload questions.
3. Record per request: arrival (send) time, first-token time, finish time,
   completion tokens as the server reports them in `usage`.
4. Compute: output tokens/s = total completion tokens / wall time of the
   batch; TTFT p50 and p99 over requests; TPOT p50.
5. Repeat the whole cell R times (R = 3 by default, 5 for the committed
   table) with the same seed. Report the mean and the min to max spread.
6. Noise floor: the spread of the reference server against itself across
   the R runs, as a percentage of its mean, is printed under the table. A
   difference between servers is called a difference only when the two
   min-max ranges do not overlap; otherwise the row says "within noise".
7. The harness writes `results/compare.json` (every per-request sample, the
   software versions, the exact server command lines) and prints the
   Markdown table that goes into the README. The README table is pasted from
   that output and nowhere else.

Things the harness controls that would otherwise bias the result: both
servers get the whole machine. The harness runs them one at a time, never
concurrently, and before every run it waits until, for ten consecutive
seconds, the 1-minute load average is under 4, no other process is above 50%
CPU and no other process holds 1 GB or more of resident memory. It records
the load average, the foreign CPU users, the foreign resident-memory users,
swap in use and available memory with every run, and marks the whole table
CONTENDED if any run still started busy. "Other process" is decided by pid,
not by name, because another local model server's runner is also called `llama-server`. Each of
these checks was learned the hard way: sibling benchmarks pushed the load
average to 404 during one run; a photo-analysis process (a GPU user the
load average barely shows) cut nanoserve from 23 to 4 tok/s at concurrency 1
in another; and a local model server that loaded a 3B model onto the GPU
mid-table (2 GB resident, swap at 12 of 13 GB) collapsed nanoserve at
concurrency 32 from a steady 295 to 58 tok/s run over run while load stayed
under 4. Both servers load the model once per concurrency level; llama.cpp
gets `--parallel C` so its slot count matches the offered concurrency instead
of an arbitrary default; nanoserve gets `--max-batch C` for the same reason;
token counts are compared across servers and the run is flagged if they
differ by more than 1%.

### 3.3 What the table cannot claim

- It is one machine, one model size, one prompt distribution. The
  roadmap's parity claim is about vLLM on a GPU; this table is the Mac proxy
  until the rented-GPU run exists, and the README says so in the row header.
- llama.cpp runs fp16 weights with Metal kernels written in C++. nanoserve
  runs PyTorch ops on MPS or CPU. The gap in the table is likely mostly
  kernel and runtime quality rather than scheduling, but no Mac measurement
  decomposes it yet; the README's step profile ("Where the concurrency-8 gap
  is") does that only for the T4 against vLLM.
- TTFT at concurrency 32 on a closed loop measures queueing inside the
  server plus prefill; it is not the open-loop tail under overload, which
  stays in the Poisson tables.

### 3.4 Running it

```bash
make compare              # both servers, C in {1,8,32}, R=3 -> results/compare.json + table
make compare R=5          # the committed table
python -m bench.compare --servers nanoserve --concurrency 8 --runs 1   # one cell
```

The harness starts and stops the servers itself; it needs `llama-server` on
PATH and the fp16 GGUF under `models/` (the Makefile target fetches it).

### 3.5 Status, 2026-12-03 (provisional, superseded)

Three full-table attempts so far, none clean enough for the README. The
harness flagged every one, each for a cause the previous attempt had not
guarded against: sibling benchmarks and a photo-analysis process (02:00), five hung
browser renderer processes at 100% CPU each (06:13), then a sibling project's simulator at
200% CPU and a local model server that loaded a 3B model onto the GPU (09:40).
The cells that were individually clean in the 08:27 attempt (every run
under load 4, no foreign process above 50% CPU or 1 GB resident) read:
nanoserve/paged 76% of llama.cpp at concurrency 1 (23.9 vs 31.7 tok/s, TTFT
p50 99 vs 45 ms) and 68% at concurrency 8 (140.0 vs 204.5 tok/s, TTFT p50
573 vs 272 ms); the concurrency-32 cell was destroyed by the model server's load and
is unknown (295 tok/s, 53%, in a run that was contended for other reasons).
These were provisional and never went into the README, and no result file
from that attempt is committed, so they are recorded here as history and
cannot be re-derived. The table that
replaced them was measured in the exclusive window on the evening of
2026-12-03 (17:48, `results/compare.json`); its footer says "Machine was
quiet".
