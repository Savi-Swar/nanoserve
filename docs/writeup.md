# nanoserve writeup

> Status: an earlier snapshot. Its tables come from T4 runs before the one in
> `results/summary.txt` (2026-08-31), so its numbers differ from the README's.
> The README's numbers are the committed ones; this file keeps the method and
> the reasoning.

A from-scratch LLM inference server. The model is a stock Qwen2.5-0.5B; the
scheduler and KV-cache memory manager are written by hand in Python/PyTorch with
no custom CUDA. Every throughput step is a scheduling decision, measured on the
same open-loop workload.

> Most tables below are from a CPU dev box (fp32). The absolute fp16 numbers and
> the vLLM ceiling come from one clean run on a T4 (see "GPU results" below). The
> relative ladder between engines is the part I care about, and it holds on both.

## Method

- Load: open-loop Poisson arrivals (exponential inter-arrival gaps). Open loop
  matters because a closed-loop generator throttles itself under overload and
  hides the tail blowups you're trying to measure (coordinated omission).
- Workload: length-skewed outputs (exponential, +/-50% jitter). The skew is
  needed. With fixed output lengths the wasted-slot problem that static batching
  has doesn't show up, and continuous batching's advantage under-reports.
- Metrics: throughput (tok/s), TTFT and end-to-end p50/p90/p99, queue delay, GPU
  util (nvidia-smi sampler). Greedy decoding, so numbers aren't sampling
  variance.
- Correctness: every batched/paged/speculative engine is checked token-for-token
  against naive single-sequence decoding (`tests/test_equivalence.py`),
  including the mid-stream KV-merge, the paged block path, and speculative
  accept/reject. These are optimizations, not approximations.
- Noise floor (`bench/repeat.py`): headline numbers are N runs with a 95% CI, and
  a comparison only counts as a winner if the CIs don't overlap. On this CPU box
  the throughput noise floor is about +/-24%, so any single-run "improvement"
  under ~24% is nothing. This is what lets the audit tell a real effect from a
  lucky run, and it's what dropped the "paged beats continuous" claim below.

## The ladder

| engine | mechanism | throughput (CPU) | TTFT p99 (CPU) |
|---|---|---|---|
| naive | one request at a time | 24 tok/s | ~9,000 ms |
| static | batch N, run until all finish | 34 tok/s | ~3,700 ms |
| continuous | evict finished + admit waiting every step | 41->63 tok/s* | ~200 ms |
| paged | continuous + block-paged KV | 66 tok/s | ~240 ms |

*Continuous throughput rises with offered load (41 tok/s at 4 req/s, 63 tok/s at
10 req/s) while TTFT stays flat. That's the property that defines it. Naive is
flat-saturated around 24 regardless of load, and its TTFT grows as the queue
backs up.

### naive to static
Batching amortizes the memory-bandwidth-bound decode step across sequences (one
weight load, N tokens). But a static batch is locked to its longest member:
short sequences finish and their slots sit idle until the whole batch drains.

### static to continuous
Iteration-level scheduling (Orca, OSDI'22): re-decide the batch every decode
step, evict a finished sequence and admit a queued one right away. No slot idles.
This is the step that matters. TTFT drops roughly 40x because requests stop
waiting behind a full batch.

### continuous to paged
Contiguous KV wastes memory two ways: reserving room for the longest a sequence
might get, and padding to the batch's current longest each step. A paged cache
(vLLM/PagedAttention, SOSP'23) stores KV in fixed blocks from a free list; a
sequence holds a block table and grows on demand. The only waste is the
partially-filled last block (under block_size per sequence).

## GPU results (fp16, T4)

One clean run on a Kaggle T4 (`scripts/gpu_run.py`), fp16, peak throughput per
engine across the rate sweep:

| engine | throughput | TTFT p99 |
|---|---|---|
| naive | 29.1 tok/s | 52,430 ms |
| static | 142.9 tok/s | 7,672 ms |
| continuous | **278.5 tok/s** | **2,012 ms** |
| paged | 237.2 tok/s | 2,628 ms |

Continuous batching is **9.6x** naive throughput on the GPU (a bigger jump than
on CPU, because GPU batching parallelism is much stronger), and it holds the
TTFT tail to ~2 s while naive's open-loop queue blows past 50 s.

Two things this run resolved:

- **The paged speed question, now un-confounded.** The first GPU run measured
  paged at 108.7 tok/s, but that used a pure-Python per-block gather loop — at GPU
  speeds the serial copy, not paging, was the bottleneck. After vectorizing the
  gather (one `index_select` per layer over a flattened block table, still
  token-exact), paged jumps to 237.2, and a 5-run noise-floor comparison
  (`bench/repeat.py`) puts it at **−16.3% vs continuous, past the ±5% floor →
  DISTINGUISHABLE.** (Provisional: that run's output was not committed;
  `results/repeat.json` was later overwritten by the matched-workload runs.
  The committed single-run figure is 15%, 206.0 against 242.8 tok/s in
  `results/summary.txt`.) So the honest answer survives the confound-kill: paged is
  genuinely ~16% slower than the contiguous engine even done right, because the
  per-step block gather is a real (now cheap, but nonzero) cost. Paged's win is
  memory capacity (3x concurrency, below), not speed — confirmed cleanly, not
  assumed. The vectorization mattered (108.7 → 237.2); the finding didn't change.
- **nanoserve's best is 16% of vLLM** (continuous 278.5 vs vLLM 1,708.7 tok/s on
  the same T4). A sixth of a production engine with masked SDPA and no custom
  kernels is a defensible number; the ~6x gap is the fused FlashAttention /
  PagedAttention kernels vLLM has and I don't.

## Goodput

Peak tok/s can mislead: a server can post big throughput while most requests miss
their latency target. Goodput counts only requests meeting *both* a TTFT and a
TPOT (per-output-token) SLO, in req/s (`bench/goodput_study.py`). On the T4 under
a strict **500ms-TTFT / 50ms-TPOT** SLO, sustainable goodput per engine:

| engine | goodput (req/s under SLO) |
|---|---|
| naive | **~0** (misses the SLO on essentially every request) |
| static | 0.5 |
| continuous | **3.9** |
| paged | 3.1 |

In absolutes: continuous sustains **3.9 req/s** under this SLO, naive essentially
**0** (it meets the target on almost no request once its queue builds — p99 TTFT
50+ seconds). The ratio is ~200x, but the absolute is the honest half of the story:
naive doesn't just run 200x slower, it *fails the latency target on nearly every
request*, so its usable capacity is roughly nothing rather than a small number. A
sharper and more honest framing than "9.6x peak throughput." Goodput *rises* with load
for continuous and collapses for naive and static. That's the shape the papers
(vLLM, DistServe) optimize for, and it's the case for iteration-level scheduling
in one table.

## Paged KV fragmentation

Fragmentation on 64 length-skewed sequences, 16-token blocks (`bench.memory_study`):

| KV layout | waste | rel. memory |
|---|---|---|
| reserve-to-max | 69% | 3.1x |
| padded batch | 69% | 3.1x |
| paged | 4% | 1.0x |

The same 256 MiB KV budget holds 42 sequences reserved-to-max vs 128 paged, so
3x more, and concurrency is what caps throughput.

In execution, though, paging adds a per-step cost: every decode step gathers KV
from non-contiguous blocks, the HBM round-trip that real PagedAttention also
pays. With memory to spare it's at best a wash and often slightly slower than the
contiguous engine, and the exact delta is inside CPU run-to-run noise here (see
"Paged vs continuous" below), so I don't quote a number for it. Paging's real
gain is capacity, and that part is deterministic: 3x the concurrent sequences per
byte. It shows up as speed only when memory is the binding constraint.

## Real traffic

Most benchmarks use uniform prompts and fixed output lengths. Real traffic is
heavy-tailed and bursty. Replaying the Azure LLM inference trace
(`bench/trace.py`, 19,366 real requests: context p50=1,020/p99=4,142, output
p50=129/p99=601) instead of synthetic uniform load changes the conclusions.

At natural (sparse) arrival rate (single representative run; the throughput
differences here are within CPU noise, but the TTFT-tail ordering is robust and
reproduces):

| engine | throughput | TTFT p99 |
|---|---|---|
| naive | 9.1 tok/s | 1,254 ms |
| static | 8.7 tok/s | 2,154 ms (worst) |
| continuous | 9.4 tok/s | 647 ms |
| paged | 9.3 tok/s | 633 ms (best) |

Under a 10x arrival burst (overload), naive and static TTFT p99 blow past 10 s
(queues build faster than they drain) while continuous and paged hold it to
about 5-6 s, which is a large and reproducible gap.

The robust takeaway the synthetic sweep missed: continuous batching's advantage
changes shape with load. At sparse arrivals it barely leads on throughput
(there's nothing to batch) but roughly halves the TTFT tail (647 vs 1,254 ms),
which is a latency win. Under burst it turns into the throughput win the textbook
describes. Same optimization, two different value propositions depending on load.

### Paged vs continuous: a result I dropped

An earlier draft claimed paging beat continuous 24.2 vs 21.1 tok/s under burst,
"flipping from a 6% cost to a 15% win." That was one CPU sample. Re-running the
identical config four times, continuous ranged 14.1-22.8 tok/s and paged
19.4-24.2. They overlap completely, and continuous wins half the trials. On this
CPU box the paged-vs-continuous throughput gap is within run-to-run noise, so the
claim doesn't hold and I cut it.

What is robust and deterministic is the paged memory result (69% to 4%
fragmentation, 3x concurrency per byte, above). Whether that concurrency turns
into a throughput win over the contiguous engine is a fair question, but it needs
a quiet GPU to measure, since small throughput deltas are unmeasurable under CPU
variance. Deferred to the GPU run rather than asserted.

## Negative results

- Static batching's tail latency is a net negative on real traffic. On synthetic
  uniform load it was a clean throughput win (34 vs 24 tok/s). On the Azure trace
  it consistently has the worst TTFT p99 of any engine, worse than even naive
  (2,154 vs 1,254 ms at natural load, and the ordering reproduces across runs),
  because it waits to fill a batch and then head-of-line blocks on the longest
  generation while short requests pile up. It buys no throughput at natural load
  to pay for that tail. I kept it as a measured rung of the ladder, but it's not
  something you'd ship.
- Paged KV costs about 6% under uniform load. It's a capacity optimization, not a
  latency one; with memory to spare and no length skew it only adds gather
  overhead. It earns its place under memory pressure or length skew, which is
  where the real trace puts it.

## Audit: which optimizations actually help on real workloads?

Take published inference optimizations, implement each in a rig I control (so I
can ablate one thing at a time, which is hard in a large codebase), and measure
them on workloads I pick rather than the one each paper picked for itself. A
number only counts if it clears the +/-24% noise floor.

### Row 1: speculative decoding (prompt-lookup)

Prompt-lookup decoding (`server/speculative.py`) drafts the next tokens by
finding where the context's last n-gram appeared earlier and proposing what
followed, then verifies the guesses in one forward pass. Exact under greedy
(checked against naive). The deterministic speedup proxy is tokens committed per
forward pass; naive is exactly 1.00.

| prompt class | tokens / forward | draft accept | result |
|---|---|---|---|
| grounded (repetitive) | 2.7x | 92% | big win |
| code (structured) | 2.3x | 52% | real win |
| generic (novel prose) | 1.00x | 0% | no gain |

The published "2-3x" is real for grounded or repetitive output. On generic
generation the draft never matches, acceptance is 0%, and speculation collapses
to naive plus wasted draft compute. The headline number is a property of the
workload, not the technique.

What this means for a real server: conversational traffic (the Azure trace) is
mostly novel prose, i.e. the 0%-acceptance regime. And under continuous batching
it gets worse, not better: batching already makes decode compute-bound, so the
extra draft tokens speculation pushes through each step add compute a saturated
batch has no room for. The prediction (matching vLLM's reported 1.4-1.8x slowdown
at high QPS) is that turning PLD on for a batched conversational server is a net
loss. Measuring that end-to-end needs a batched speculative engine (the
single-sequence version here is the batch-1 baseline) and a quiet GPU, which is
the next step, not something I assert here.

### Row 2: prefix caching (holds up)

Requests sharing a leading prefix (system prompt, few-shot, a document)
recompute that prefix's KV every time under naive serving. `server/prefix_cache.py`
caches it and prefills only each request's novel suffix. It's exact, because the
prefix KV is identical across requests. Deterministic metric: prefill tokens
computed.

| workload | prefill tokens saved | exact |
|---|---|---|
| shared system prompt | 70% (66/220 computed) | yes |
| distinct prefixes | ~0% (212/226) | yes |

This is the one that holds up: a large win where the workload has shared prefixes
(chat, agents, RAG, most production traffic), no cost where it doesn't, and
identical output either way. An audit where everything fails is as suspect as one
where nothing does, so it's worth having a case that survives.

### Row 3: KV quantization

Storing the KV cache in low-bit ints (`server/kv_quant.py`, per-(token,head)
symmetric) shrinks it by 32/bits. Quality is measured two ways: teacher-forced
top-1 agreement with fp16 (fast proxy), and perplexity on a held-out passage
(top-1 can stay high while the distribution rots underneath it). fp16 baseline
perplexity is 28.8.

| bits | mem vs fp16 | top-1 agreement | perplexity (Δ vs fp16) |
|---|---|---|---|
| 8 | 2x | 93% | **27.9 (−0.9)** — no measurable loss |
| 4 | 4x | 50% | 427 (+398) — collapses |
| 2 | 8x | 10% | 2317 (+2288) — destroyed |

Perplexity shows the cliff clearly: 8-bit KV is essentially free (perplexity
doesn't move), while my naive 4-bit quantizer falls apart (15x worse perplexity)
even though top-1 agreement makes 4-bit look merely mediocre at 50%. That's the
concrete version of the "this is a naive quantizer" caveat below. Production
per-channel schemes (KIVI) hold 4-bit; a symmetric per-(token,head) scheme does
not, and perplexity shows how badly.

Two caveats on this row:

- The metric mattered more than the result. My first cut used free-running token
  match and reported "8-bit drifts 48% of tokens," which is wrong: one early flip
  marks every later token different even though the text is fine (a cascade).
  Teacher-forced per-step agreement removes the cascade and gives 93%. Same data,
  opposite conclusion, from the choice of metric alone.
- This is a naive quantizer. Production schemes (KIVI per-channel keys, outlier
  handling, grouping) hold quality much better at 4-bit; my symmetric
  per-(token,head) baseline degrades faster. The point is the shape of the
  tradeoff and that the rig can measure it, not a state-of-the-art quantizer.

### Row 4: chunked prefill (left out)

Sarathi-Serve's chunked prefill is the highest-value scheduling idea left, but
its payoff is a TTFT/TPOT tail effect, and tail latency is exactly what CPU
timing noise (+/-24%) destroys. Implementing it and measuring on a noisy box
would produce numbers I couldn't defend, so I left it for the GPU rather than
rush it.

## Does speculative decoding survive batching?

Row 1 measured speculation at batch 1 and found it workload-dependent. The
sharper question is what happens when you put it *inside* a continuous batch,
because that's how it would actually be deployed — and the folk wisdom ("2-3x
free") quietly assumes batch 1.

I built it: speculative decoding inside the continuous batch
(`server/spec_batched.py`, engine `spec_cont`). Each row drafts from its own
context, one batched forward verifies all rows, and each row commits a *different*
number of tokens — which is why it's built on the paged cache (ragged growth is
free when each row owns its blocks; a contiguous batch cache can't do it). It's
token-exact vs naive (equivalence oracle), so any speedup is real, not an
approximation.

**The prediction.** The cost model (`bench/spec_cost.py`) says speedup =
`(1 + a·g) / (1 + g·min(1, B/B*))` and crosses 1 at **B = a·B\***, where `a` is
draft acceptance and `B*` the roofline crossover (≈39). So: generic prose
(a≈0.05) → net loss at **batch ≥ 2**; grounded/RAG (a≈0.92) → stays a win until
**batch ≥ 37**.

**The measurement** (`bench/spec_batched_study.py`, spec_cont vs plain
continuous, fp16 T4 — spec/continuous throughput ratio):

| batch | generic (spec/cont) | grounded (spec/cont) |
|---|---|---|
| 1 | 0.97 | 4.8x |
| 2 | **0.93** | 5.3x |
| 4 | 0.83 | 5.2x |
| 8 | 0.72 | 4.4x |
| 16 | 0.57 | 3.4x |
| 32 | **0.40** | 2.3x |

The measurement matches the model **to the batch**: the cost model predicted net
loss at batch ≥ 2 on generic prose, and the GPU measures a clean monotonic slide
from 0.97 at B=1 to 0.40 at B=32 — a net loss from B=2 onward, worsening as the
batch gets more compute-bound. Grounded/repetitive traffic stays a 2-5x win
throughout. The consequence for the field: the "2.7x speculative decoding" number
that gets quoted is a **batch-1, grounded-workload** number. On a batched server
serving generic chat (the common case) speculation is a net loss that gets worse
with load, and a ten-line cost model predicts where the line is before you run
anything. The point isn't that speculation is bad. Its headline is just measured
in a regime real servers don't run in.

## Does any of this hold past 0.5B? (scale axis + roofline crossover)

0.5B is a pathological size — its arithmetic-intensity ratios are nothing like a
real deployment — so the first thing a skeptical reviewer asks is whether the
findings survive scale. Two experiments answer it, both free on Kaggle.

The most scale-sensitive claim in the whole repo is the one above: speculative
decoding inverting under batching. Draft-cost-to-target-cost is exactly the ratio
you'd expect to move with model size, so a skeptic points here first. The cost model
answers before any GPU runs, because the crossover has a closed form and the inputs
are all analytical.

**Predicting the moving crossover** (`bench/scale_predict.py` / `make scale-predict`,
GPU-free). The spec win→loss crossover is `B = a·B*`, and the roofline crossover
`B* = W / (S·kv_per_token)` moves with scale — weights grow ~H² (projections, MLP)
while KV per token grows ~H (kv-heads·head-dim, fixed head count under GQA), so
`W/KV ~ H` and B\* *rises*:

| | 0.5B | 1.5B | 3B |
|---|---|---|---|
| params | 0.494B | 1.544B | 3.086B |
| B\* (roofline) | 39.3 | 52.6 | 81.7 |
| spec crossover, generic (a≈0.05) | 2.0 | 2.6 | 4.1 |
| spec crossover, grounded (a≈0.92) | 36 | 48 | 75 |

The prediction is sharper than "it holds": the generic-prose crossover stays in the
**single digits (2 → 3 → 4)** across the whole column — far below any real serving
batch of 16–64 — so "speculation is a net loss on batched generic traffic" doesn't
just survive scale, it holds by a *wider* margin at 3B. The grounded win extends
right (36 → 48 → 75). Predicting a moving crossover at three sizes is a stronger
test than nailing a fixed one once.

**Measuring it** (`bench/scale_study.py` / `make scale` / `notebooks/nanoserve_scale.ipynb`).
Reran on a T4 at all three sizes:

| metric | 0.5B | 1.5B | 3B |
|---|---|---|---|
| spec tok/forward, generic | 1.07 | 1.00 | 1.07 |
| spec tok/forward, grounded | 4.00 | 4.00 | 4.00 |
| prefix prefill saved | 40% | 40% | 40% |
| 8-bit KV perplexity Δ | −0.63 | −0.02 | −0.01 |
| params (measured) | 0.494B | 1.544B | 3.086B |
| B\* | 39.3 | 52.6 | 81.7 |

The prediction held. Generic spec acceptance stays ~1.0 at 1.5B and 3B (0% draft
match doesn't improve with model size), which is the load-bearing input: since the
moving crossover is `a·B*` and both `a` (flat) and `B*` (39 → 53 → 82, matching the
prediction) are confirmed, "speculation is a net loss on batched generic traffic"
holds across scale, not just at 0.5B. Prompt-lookup acceptance being a property of
the text rather than the model is what makes it stable across the column; a
draft-model speculator would move with scale, PLD doesn't. The other rows hold too:
grounded speculation stays 4.0 tok/forward, prefix caching keeps saving 40%, and
8-bit KV gets *cheaper* at scale (Δ shrinks to −0.01 at 3B). The one thing not run
per-size is the full batched spec sweep (higher batches need more GPU than a free
T4); the batch-1 acceptance measured here is what the crossover actually rests on.

**Roofline crossover** (`bench/crossover_study.py` / `make crossover`) tests the
model's one falsifiable claim: decode throughput scales ~linearly with batch up
to `B* = W / (S · kv_per_tok)`, then flattens as KV bandwidth takes over. The
study measures where throughput actually knees and compares it to the prediction.
It only means anything on a GPU (a CPU isn't saturably bandwidth-bound, so the
measured knee there is noise, and the harness prints that caveat). On a T4 at
S=2048 (fp16) the model predicts **B\*≈39**. Measured on a clean T4 (crossover
runs before vLLM now, so nothing is squatting on GPU memory):

| batch | 1 | 4 | 8 | 16 |
|---|---|---|---|---|
| decode tok/s | 29.2 | 116.0 | 148.2 | 132.6 |
| per-step ms | 34.3 | 34.5 | 54.0 | 120.7 |

Scaling is near-perfect to **B=4** (step time flat at ~34 ms, throughput 4x), then
it saturates fast: B=8 gains only 28% for double the batch, and B=16 actually
regresses (132 tok/s while step time doubles to 121 ms). The measured knee is
**B≈4**, roughly 10x below the ideal B\*≈39. Direction as expected but larger than
I'd have guessed: the roofline assumes peak HBM bandwidth and free kernel launches,
and a T4 under pure-Python scheduling delivers neither, so the real knee comes in
far short of the analytical one. The sweep OOMs at B=32 (the B·S·S attention tensor
outgrows the 15 GB card), so `crossover_study` records the batches that fit and
stops rather than losing the run. Takeaway: the model gets the mechanism right
(decode is KV-bandwidth-bound and flattens), but on this hardware the useful number
for sizing a batch is the measured B≈4, not the textbook B\*≈39 — the gap between
the two *is* the finding.

## Predictions first, then two bigger models

The phase-3 prereg discipline, exercised free: a two-bandwidth cost model
for the graphed engine's decode step,

    t_step = W / BW_w + t_o + B * ctx * kv_per_token / BW_kv

was calibrated on 0.5B alone and its predictions for 1.5B and 3B were
committed to git before either model had ever run (commit 8799746). Ten
predictions, judged by rules written down with them: 2 held, 8 falsified,
0 fudged. The falsifications are the useful part.

- The conditional prediction held, and sharply. P2's recipe (fit the
  inseparable pair (BW_w, t_o) exactly on 0.5B plus 1.5B, then predict 3B
  inside 15%) landed at 5.4% error: predicted 29.2 ms, measured 30.8. The
  fit says BW_w = 262 GB/s and t_o = 5.6 ms.
- Every interval prediction missed in the same direction for one reason:
  the prior bracketed t_o at 4 ms and it is really 5.6, which forced the
  bracket's implied weight bandwidth down to 106-184 GB/s when the T4
  actually streams weights at 262 (82% of its 320 peak). Everything
  measured faster than the intervals. One bad prior, ten coupled bands.
- The graph advantage decays with scale, as the mechanism says it must:
  1.71x over the eager engine at 1.5B, 1.38x at 3B. Launch overhead is a
  fixed cost that bigger GEMMs amortize on their own.
- The direction claim was just wrong. Predicted: percent-of-vLLM rises
  with model size. Measured: 81% at 0.5B, 68% at 1.5B, 60% at 3B. What
  separates nanoserve from vLLM at scale is not per-step overhead, which
  shrinks; it is kernel quality, which grows with the GEMMs.

That 81% needed its own honesty pass, because it came from one run of each
system. Rerun properly (five runs per system on the same five workload
seeds, rate 16, 32 requests, 48-token outputs): the graphed engine does
543.8 +/- 29.5 tok/s against vLLM's 631.1 +/- 91.7 (95% Student-t, four
degrees of freedom), a matched-workload ratio of 86% with an interval of
[71%, 106%], so parity is not excluded. vLLM's first run (754.1) sits well
above its other four. An earlier draft of this writeup led with "34% of
vLLM"; that compared nanoserve's 48-token ladder against a vLLM run with
128-token outputs and more requests, so it was not a matched comparison and
is withdrawn. Worth noting in passing: vLLM's run-to-run throughput
variance on this workload is about three times ours.

## Why the cost model nailed it and the roofline missed by 10×

Two predictions in this repo, opposite outcomes. The speculative-decoding cost
model predicted the win→loss crossover batch and matched the GPU to the batch. The
roofline predicted the decode crossover at B\*≈39 and the real knee came in at B≈4,
10x early. That's not luck — it's ratios vs absolutes.

The cost model predicts a **ratio**: speedup = spec throughput / continuous
throughput, both measured on the same hardware in the same run. Every
hardware-specific inefficiency — realized HBM bandwidth below the datasheet, kernel
launch overhead, the cost of scheduling in Python — sits in both the numerator and
the denominator and cancels. What's left is the relative *work*: committed tokens
per step versus draft tokens verified per step, a function of acceptance rate and
batch size and nothing about the machine. So the prediction survives contact with a
real T4.

The roofline predicts an **absolute**: B\* = W / (S·kv_per_token), which is only as
good as its hardware constants. It assumes the GPU reaches peak bandwidth and pays
nothing for launches or Python. A real T4 under pure-Python scheduling does neither,
so the absolute crossover lands far below the analytical one. The model gets the
*mechanism* right (decode is KV-bandwidth-bound and flattens); it just can't say
*where* without constants it doesn't have.

The lesson is cheap to state and easy to forget: predict ratios, not absolutes,
when you can. A ratio cancels the hardware constants you can't measure; an absolute
needs all of them. When the two predictions disagreed about how much to trust them,
the ratio was the one that held.

## The kernel

The gap to vLLM had one dominant owner: decode attention ran as repeat_kv
copies plus unfused SDPA over a contiguous gather, orchestrated from Python.
I wrote it out: a fused decode-attention kernel in Triton (contiguous and
paged variants; the paged one indexes the block pool through the block table
directly, so the per-step gather is gone), with split-K flash-decoding for
small batches and launch parameters swept on the T4 itself.

Measured at T=2048, the contiguous kernel ran 4.8-8.0x over the `repeat_kv` +
SDPA path, copies timed, across B=1-32 at op level. That path copies every key
and value 7 times, and SDPA alone was not timed; that run did not time the
paged one either. A later run did time SDPA with nothing copied
(2027-01-02, docs/kernel_fair_t4.md), and most of the lead went: the contiguous
kernel is 1.49x faster at batch 4, level at 1, 8 and 16, and PyTorch is faster
at 32. In
the ladder, continuous_fused reaches 287 tok/s (10.5x naive, from 9.9x) and
paged_fused erases paging's throughput penalty entirely: 274.5 vs 228.3 for
gather-paged, while keeping the 68%->4% fragmentation win. The sharpest
result is the crossover study: with SDPA the decode curve kneed at B~4; with
the kernel it scales near-linearly to B=16 (162 -> 495 tok/s at B=16, 3.1x)
and no knee is measurable in range. The B~4 knee was never HBM bandwidth; it
was the attention path's own overhead.

Correctness kept the same bar as everything else: a pure-torch mirror of the
tiled algorithm tested against direct attention on CPU, the Triton kernels
allclose against SDPA on GPU (26 cases), and teacher-forced model-level
agreement where any token flip must sit at a provable fp16 tie (measured: one
flip in 192 steps, at a step whose top1-top2 margin was exactly 0.0 —
token-identity across different reduction orders is an invalid oracle, and
finding that is part of the record). Full details and the two instructive
failures (the merge that cost more than the split saved; the tie) are in
docs/kernel.md.

## The C++ hot path

Before porting anything to C++ I wrote down a decision rule: measure the
Python share of a decode step, and only claim an end-to-end tail win if that
share is at least 15%. The measured table was humbling in the right way:
the gather-paged path crosses the line (9.5-15.8%), but the fused path the
kernel work produced had already cut it to 0.2-3.2%. So the port's claims
are scoped to what the gate licenses.

What the C++ pillar actually established, each with its own instrument:

- The boundary costs more than the work. A C++ allocator called per
  operation through pybind11 is slower than the Python it replaces (10.0 vs
  10.7 M ops/s); batched into one crossing it is 2.9x. The scheduler
  therefore crosses the boundary exactly once per decode step.
- Equivalence you can hash. A replay harness drives the Python and C++
  schedulers through identical traces and hashes every decision (admissions
  with block tables, per-step slots, finishes). Hashes match across seeds,
  both sides are deterministic, and the C++ bookkeeping is 1.8-1.9x faster.
  An engine variant then serves real requests through the C++ allocator,
  token-identical to naive.
- Lock-free means progress, not speed. Under contention the textbook
  Treiber stack collapsed ~100x at 8 threads (every failed CAS re-hammers
  the head cache line) while the mutex degraded 3x. Exponential backoff on
  CAS failure restored it: identical uncontended, 5.4x the mutex at 8
  threads. The naive loop stays in the bench so the collapse reproduces.
- Tails measured without lying. Open-loop arrivals, pooled raw inter-token
  gaps, no p99.9 below 100k samples, and a two-engine difference is claimed
  only when per-run p99 ranges don't overlap. First claim to survive the
  rule: the kernel cuts continuous p99 ITL 77.3 to 70.4 ms. The max column
  then caught a real bug: 2s worst gaps from Triton JIT-compiling a kernel
  variant inside a request; fixed by compiling every variant at engine
  construction.
- Storms as a test subject. A seeded harness cancels requests mid-stream
  (gradual, burst, and one-by-one in random order) and reports what the
  storm does to the survivors' tails, then asserts the accounting: every
  block back, every request terminal. Measured on the T4: a 30% disconnect
  storm leaves survivor p99 at baseline (mid-stream eviction is free), but
  burst-aborting 45 requests at once lifted the during-window survivor p99
  from ~98 to 160 ms in one of three seeds - the one storm with a
  signature. 12 of 12 runs passed every invariant. Writing the harness also
  found a wedge before it ran: a request whose reservation exceeds the
  whole pool was force-admitted into an allocator exception that killed the
  engine thread and starved the queue behind it (the same failure class as
  vLLM issue 39734). It is now rejected at admission.

Full detail in docs/cpp.md.

## Serving

The scheduler runs behind an HTTP server (`serve.py`, `server/service.py`), not
just a benchmark harness. Concurrent clients share one queue and the continuous
batcher serves them together. What makes it a server rather than a for-loop is the
request lifecycle:

- **Backpressure / load shedding.** A request is admitted only while the queue is
  under a limit; past it the server returns 503 instead of letting the queue grow
  without bound and blowing every request's latency. A 20-way burst against a
  6-deep queue served 7 and shed 13.
- **Cancellation on disconnect.** `POST /generate {stream:true}` streams tokens over
  SSE. When a client hangs up, the next write fails, the handler cancels the
  request, and the engine evicts that sequence from the running batch *mid-step* and
  returns its KV blocks to the free list. This reaches straight into the allocator
  and scheduler: a cancelled sequence has to come out of a batch that's still
  decoding, and its blocks have to go back without disturbing its neighbours. The
  chaos harness (`bench/cancel_chaos.py`, `make cancel-chaos`) proves it doesn't
  leak: an allocator stress aborts sequences at random points over thousands of
  cycles with a partition invariant checked every step (every block is always either
  free or in exactly one sequence), and the real paged engine kills a random subset
  of each batch mid-stream and reclaims the whole pool. Live, four mid-stream
  disconnects all came back with `queue_depth` at 0.
- **Streaming backpressure.** Each stream has a bounded token buffer; a client that
  reads slower than the model generates overflows it and gets shed, rather than
  back-pressuring the shared batch.
- **Timeouts.** An optional per-request deadline; the engine evicts on breach (same
  path as cancellation). A 0.4 s deadline on a 300-token request returns after 3
  tokens with status `timeout`.
- **Graceful shutdown.** SIGTERM/SIGINT stops admitting, drains in-flight work
  within a bounded timeout, flushes metrics, and exits clean — table stakes for a
  container.
- **Structured logging.** Each request's lifecycle (`queued → scheduled →
  first_token → finished|cancelled|timeout`) is traceable by id, so the system is
  legible from the logs alone.

`GET /metrics` is Prometheus text: accepted / completed / shed / cancelled /
timed-out counts, live queue depth, a draining flag, throughput, and p99 TTFT.

## Out of scope (and why)

Background in `docs/frontier/`. These are left out on purpose, not missed:

- Custom paged-attention CUDA kernel: a microarchitecture-specific, large effort.
  I call `F.scaled_dot_product_attention` (FA2 backend) and own the policy (block
  table, allocator, admission) in Python.
- Speculative decoding as a serving default (EAGLE-3 is SOTA): biggest wins at
  batch 1; can slow down a saturated continuous batch. Orthogonal to this
  project's axis.
- Prefill/decode disaggregation (DistServe, Mooncake): a multi-GPU systems
  problem, out of a single-GPU learning build.

## Reference ceiling

`bench/vllm_ref.py` runs the same open-loop workload through vLLM's
AsyncLLMEngine. On the T4, vLLM does 1,708.7 tok/s vs nanoserve's best of 278.5
(continuous), so nanoserve reaches **16% of vLLM**. That gap is the fused
FlashAttention/PagedAttention kernels vLLM has and I don't; 1/6th of a
production engine with masked SDPA and pure-Python scheduling is the honest
result, and closing it would mean writing the kernel (out of scope).

## Résumé bullets

For a generalist / product SWE screener (same project, no ML jargon — it reads as
scheduling, memory management, concurrency, and testing discipline):

- Built a request scheduler and custom memory allocator for a high-throughput
  serving system: 9.6x throughput over baseline, with a block-based allocator that
  cut memory fragmentation 68% to 4% and tripled concurrent capacity per byte.
  Exposed it as an HTTP service with streaming, backpressure/load shedding, timeouts,
  and graceful shutdown, plus a Prometheus `/metrics` endpoint.
- Implemented request cancellation on client disconnect: a hung-up client is evicted
  from the running batch mid-step and its memory blocks returned to the pool. A
  chaos harness verified zero block leakage across thousands of abort cycles.
- Wrote an adversarial correctness oracle that verified byte-identical output
  across all four implementations and a perf-regression gate in CI; the oracle and
  a run-to-run noise floor together invalidated five of my own first-pass results.

For an ML-infra / systems screener:

- Wrote decode-attention kernels in Triton, contiguous and paged (online
  softmax, native GQA, block-table indexing, split-K flash-decoding with a
  fused merge): at op level the contiguous kernel is 1.49x over PyTorch SDPA
  with nothing copied at batch 4, level at batch 1, 8 and 16, and behind it
  at batch 32. In the engine, the kernels replaced a path that copied keys and
  values,
  moving the measured decode-scaling knee from B~4 to beyond the testable
  range; token-exactness held via a tie-aware oracle. Then captured the whole fused decode step in CUDA graphs (bucketed
  by batch, static buffers, replay-safe as sequences grow): the step fell 34
  to 9.4 ms and the serving ladder jumped from 10.7x to 23.7x naive. In a
  separate matched-workload run (five each) the graphed engine reached 86% of vLLM on the
  same T4, interval [71%, 106%].
- Moved the scheduler's hot path to C++ (lock-free block allocator, one
  pybind crossing per decode step) after a written 15% overhead gate scoped
  what it could claim; proved Python/C++ equivalence by hashing every
  scheduling decision over replayed traces, measured a naive Treiber stack
  collapsing ~100x under contention and fixed it with CAS backoff (5.4x the
  mutex at 8 threads), and found two real bugs with the measurement tools
  themselves: a 2s JIT compile hiding inside inter-token latency and an
  admission wedge that starved the queue behind an unservable request.
- Built an LLM inference server from scratch (Python/PyTorch, no custom CUDA):
  naive to static to continuous batching to a paged KV cache, 9.6x throughput
  over naive at p99 TTFT 2.0s (from 52s), reaching 16% of vLLM on the same T4;
  reframed in goodput (req/s meeting a 500ms/50ms SLO), continuous sustains 3.9 req/s
  vs naive's ~0 (~200x).
- Built speculative decoding *inside* the continuous batch (token-exact) and
  measured that it's a net loss under batching on generic traffic — 3-5x win on
  repetitive text but sliding from 0.97x to 0.40x as the batch grows on generic
  prose — exactly matching a cost model that predicts the win-to-loss crossover
  from acceptance rate and the roofline batch. The quoted "2.7x speculative
  decoding" is a batch-1, grounded-workload number; on a batched generic-chat
  server it's a net loss.
- Audited published optimizations in a controlled rig, verifying each token-exact
  and measuring past the noise floor: prefix caching holds up (70% of prefill
  saved), 8-bit KV is near-lossless (perplexity 27.9 vs 28.7 fp16, 2x memory)
  while my naive 4-bit collapses (443). Cut five first-pass numbers that didn't
  survive scrutiny — including my own "paged beats continuous" (CPU noise) and an
  "8-bit drifts 48%" that was a metric artifact.
- Made correctness a checked property: batched, paged, speculative, and
  prefix-cached decoding are all verified token-for-token against a naive
  baseline (including 1-token prompts, permutation, and block boundaries), so
  every optimization is shown to change speed or memory, not output.

## Open-source contributions

Two fixes sent upstream while working in this space:

- **vLLM — scheduler resource leak on abort** ([#49684](https://github.com/vllm-project/vllm/pull/49684)).
  In the V1 scheduler, `_re_block_ids` snapshots each scheduled request's block IDs;
  it's populated unconditionally for every scheduled request but only freed on the
  token-emitting path in `update_from_output`. A request aborted while in flight hits
  the `if request is None or request.is_finished(): continue` branch before that free,
  and `_free_request` (the common finish/abort funnel) never cleans it up — so it
  leaks one dict entry per aborted-in-flight request, unbounded, when
  `enable_return_routed_experts` is on. The fix frees it in `_free_request`, mirroring
  the adjacent `_inflight_prefills.discard`. This is the same leak-on-abort lifecycle
  as this project's own cancellation work — which is how I knew where to look.
- **vLLM — a one-line bug fix, and nothing more than that** ([#49676](https://github.com/vllm-project/vllm/pull/49676)).
  `smart_resize` in the Keye model raised its aspect-ratio `ValueError` from a string
  literal with a `{...}` expression but no `f` prefix, so the message printed the
  literal braces instead of the computed ratio. A real defect on a real code path, but
  a one-liner — worth being precise about in a repo whose whole point is not
  overstating results.
- **Hugging Face `accelerate`** — a broken code example and two typos in the
  sequence-parallelism guide (a `ParallelismConfig` snippet used
  `sp_seq_length_is_variable: true`, YAML syntax inside a Python call, a
  `SyntaxError` on copy-paste).
  [huggingface/accelerate#4135](https://github.com/huggingface/accelerate/pull/4135).
