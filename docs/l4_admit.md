# Admission on the L4: where the 7B's time to first token goes

## Why

With the tensor-core attention kernel the served 7B ties vLLM's throughput
at concurrency 32 on one L4 ([result](l4_tc_serve.md#result)). It still
trails on time to first token and at concurrency 8. Time to first token
p50, nanoserve against vLLM, means over three runs (vLLM first / nanoserve
first):

| Workload      | Concurrency | nanoserve, ms | vLLM, ms      |
| ------------- | ----------- | ------------- | ------------- |
| shared prefix | 32          | 384.0 / 381.4 | 276.1 / 284.4 |
| short prompts | 32          | 339.9 / 330.2 | 271.5 / 270.1 |
| shared prefix | 8           | 232.0 / 231.7 | 203.2 / 204.2 |
| short prompts | 8           | 214.1 / 211.5 | 181.4 / 180.4 |

At concurrency 8 the throughput ratio is 0.986 to 0.988, with ranges apart.
Each request there takes 7.6 to 7.7 s (time to first token plus 127
times the time per token), so 30 ms of first token is about 0.4% of a
request.

The run files record each request's send and first-token times, so the
admissions can be read off them. The bench's clients send in waves, one
request per client, and every client's request finishes on the same step.
In every one of nanoserve's 72 waves (two workloads, concurrency 8 and 32,
both orders, three runs, every wave), the first tokens came in exactly two
clusters. The first cluster held 1 to 3 requests, the second the rest of
the wave. The engine loop (server/engine.py) explains the pattern if the
first request reaches the engine alone, a few ms ahead of the others: it is
prefilled alone, the batch takes a decode step, and only then are the
requests that arrived during that prefill prefilled together. That is an
inference about arrival: the files record when the clients sent, not when
the server received. In 14 of the 72 waves the first cluster was not the
earliest senders. The decode step at batch 8
takes 58.10 ms ([step profile](../results/l4_tc_serve/stepprof_f3.json),
context 80). A batch-1 step reads the same weights, so the rest of the
burst waits about one such step for nothing. At concurrency 32 on short
prompts, the second cluster lands 325.5 to 355.6 ms after the wave's first
send, and the first request's token at 74.0 to 86.0 ms. Each wave's
second cluster minus its first, minus one 58.10 ms step, gives the batch
prefill of the rest of the wave. Its median is 208 ms at concurrency 32
and 85 ms at 8 on short prompts. On shared prefix it is 231 and 92 ms,
though only the suffix after the cached prefix is computed.

## The change

`NANOSERVE_PREFILL_FIRST=1` (off by default). A pass that admitted requests
goes straight back to admission, without a decode step, when three things
hold:

- more requests arrived during its prefill;
- the batch has room;
- no row in the batch has decoded yet (each holds only its first token).

A row that has started decoding never loses a step, and each skipped step
admits at least one request, so the skips stop when the batch is full
(tests/test_prefill_first.py).

## The run

`scripts/l4_admit.py` runs repro part `admitprof` at the commit it pins:
`bench.admitprof` on one L4 (Modal), with the served engine
(`paged_fused_graph_compiled`, prefix cache, `NANOSERVE_FUSED_ATTN=3`,
`NANOSERVE_GRAPH_PREFILL=1`), in-process, with no HTTP and no vLLM.

- **burst:** short prompts and shared prefix, concurrency 8 and 32, five
  reps. The first request of each burst is sent at t=0 and the rest evenly
  over the next 15 ms; each request generates 16 tokens. Each (workload,
  concurrency) cell starts with one untimed burst at the same concurrency,
  so every prompt is cached and every shape warm before the first timed
  one. Every rep runs both arms, off first in even reps and on first in odd
  ones, so order is not confounded with the rule. Per burst it records each request's time to first
  token (as the service reports it), the prefill batch sizes, and the
  decode steps taken before the whole burst is in the batch.
- **split:** one admission of B = 1, 7 and 31 rows on the miss path (short
  prompts, the batched prefill) and the hit path (shared prefix, cached).
  It records the clean wall time (median of 5), the phases with a sync
  around each, and one profiler pass: GEMM, attention and the rest of GPU
  time.
- **step_b1:** the batch-1 decode step, the step the rule skips.

## Prediction

1. With the rule off, at least 16 of the 20 bursts (four cells, five reps)
   take a decode step before the whole burst is in the batch.
2. With the rule on, none of the 20 bursts takes a decode step before the
   whole burst is in the batch.
3. The batch-1 decode step takes 54 to 62 ms (median).
4. In each of the four cells the rule lowers the burst's time to first
   token p50 by 40 to 70 ms (mean over the five reps), with the min–max
   ranges of the two arms apart.
5. With the rule off, the burst's time to first token p50 (mean over the
   five reps) lands at:
   - short prompts: 290 to 350 ms at concurrency 32, 180 to 230 ms at 8;
   - shared prefix: 330 to 400 ms at concurrency 32, 195 to 250 ms at 8.
     The served p50 includes HTTP; this run does not.
6. On the miss path, one admission takes 45 to 75 ms at B=1, 60 to 110 ms
   at B=7 and 160 to 240 ms at B=31 (median).
7. On the hit path, one admission takes 50 to 85 ms at B=1 and 190 to
   280 ms at B=31, and B=31 takes longer than on the miss path.
8. In both B=31 admissions the forward is at least 75% of the instrumented
   time, and the gather of the cached prefix's KV takes under 10 ms.
9. GEMMs are at least 55% of the GPU time in the B=31 miss admission.
10. The admitprof part ends within 15 minutes of its process start.

What the result decides:

- If items 2 and 4 hold, the next serving run sets
  `NANOSERVE_PREFILL_FIRST=1` against vLLM (concurrency 8 and 32, both
  workloads, both orders), with its own written prediction.
- What items 6 to 9 show about the batched prefill picks the next change
  to the prefill itself. If the forward dominates and the GEMMs dominate
  the forward, the levers are padding (every row is left-padded to the
  longest) and the GEMM shapes. If the gather, the KV write or the rest
  take 20% or more, those come first.

## Limits

- In-process bursts are a replay of the served pattern, not the served
  path. HTTP parsing and delivery are absent. The arrival spread (15 ms) is
  the clients' measured send spread at concurrency 32 (12 to 18 ms), not
  the server's arrival spread, which the runs do not record.
- One service with max batch 32 serves both concurrencies. Its graph
  buckets at batch 8 are the same as a max-batch-8 server's.
- The phase split syncs around every phase, so it perturbs the admission;
  read it next to the clean time.
- One card, one session. The L4 runs at its power limit, as in every
  earlier L4 run.

## Result

Run files: [results/l4_admit/](../results/l4_admit/). One L4 (Modal L4C4,
72 W power limit), commit `566ced7d6b07` with a clean tree, run on
2026-12-10 at 04:19 UTC, after the prediction was merged (`bf35d8d`). The
admitprof part ended 2.6 minutes after its process started; the bench
itself took 142 s, 74 of them loading the model.

<!-- l4-admit-score:start -->
| # | Predicted | Measured | Verdict |
|---|---|---|---|
| 1 | rule off: at least 16 of 20 bursts step before the batch fills | 20 of 20 | hit |
| 2 | rule on: none of 20 bursts steps before the batch fills | 0 of 20 | hit |
| 3 | batch-1 decode step 54 to 62 ms | 56.6 ms (56.5–57.0) | hit |
| 4 | rule lowers p50 by 40 to 70 ms in each cell, ranges apart | 49.4 to 56.7 ms, apart in all 4 | hit |
| 5 | rule-off p50: short 290–350 (c32), 180–230 (c8); shared 330–400 (c32), 195–250 (c8) | 335.9, 199.2; 394.0, 218.2 | hit |
| 6 | miss path: 45–75 ms at B=1, 60–110 at B=7, 160–240 at B=31 | 68.7, 96.8, 247.4 | miss |
| 7 | hit path: 50–85 ms at B=1, 190–280 at B=31, B=31 above the miss path | 75.9, 271.8; 271.8 > 247.4 | hit |
| 8 | B=31: forward at least 75% on both paths, gather under 10 ms | 96.1% and 80.6%; gather 13.3 ms | miss |
| 9 | B=31 miss: GEMMs at least 55% of GPU time | 85.3% | hit |
| 10 | the part ends within 15 minutes | 2.6 minutes | hit |
<!-- l4-admit-score:end -->

Two of ten missed. The batched prefill of 31 short prompts took 247.4 ms
against at most 240, and the gather of 31 cached prefixes took 13.3 ms
against under 10.

### The rule

Time to first token p50 per burst, mean over five reps (min–max), and the
prefill batch sizes the bursts took:

| Workload | Concurrency | Rule off, ms | Rule on, ms | Lower by, ms | Prefills off | Prefills on |
|---|---|---|---|---|---|---|
| short prompts | 8 | 199.2 (198.7–199.8) | 143.7 (142.2–146.3) | 55.5 | [1, 7] | [1, 7] |
| short prompts | 32 | 335.9 (327.2–341.4) | 286.5 (281.2–295.1) | 49.4 | [1, 31], [2, 30] | [1, 31] |
| shared prefix | 8 | 218.2 (217.9–219.1) | 161.5 (160.2–162.5) | 56.7 | [1, 7] | [1, 7] |
| shared prefix | 32 | 394.0 (390.7–398.1) | 337.5 (334.4–345.8) | 56.5 | [1, 31], [2, 30], [4, 28] | [1, 31] |

In-process, the bursts took the same two prefills as the served waves,
and every rule-off burst took one decode step between them. The rule took
that step out of every burst, and time to first token fell by about the
step's 56.6 ms in each cell. The rule-off p50s sit within 5% of the served
ones at concurrency 32 (335.9 against 330.2 and 339.9 served; 394.0
against 381.4 and 384.0), and 5.8% to 7.0% under them at concurrency 8,
where HTTP is a larger share. This is the burst in isolation: what the rule does
to served throughput and to vLLM's lead is the next run's question.

### The batched prefill

One admission of B rows, median of 5 (min–max). Forward, gather, KV write
and the rest are from the pass with a sync around each phase. GPU busy,
GEMM and attention are from the profiler pass.

| Path | B | Admission, ms (min–max) | Forward | Gather | KV write | Rest | GPU busy | GEMM | Attention |
|---|---|---|---|---|---|---|---|---|---|
| miss | 1 | 68.7 (68.5–68.9) | 65.6 | – | 2.4 | 0.9 | 64.5 | 61.2 | 0.2 |
| miss | 7 | 96.8 (95.7–99.3) | 95.6 | – | 3.1 | 1.8 | 89.6 | 78.3 | 1.6 |
| miss | 31 | 247.4 (241.7–258.7) | 236.0 | – | 3.4 | 6.2 | 238.9 | 203.8 | 5.4 |
| hit | 1 | 75.9 (75.8–77.0) | 64.8 | 3.9 | 2.9 | 4.7 | 62.2 | 57.7 | 0.6 |
| hit | 7 | 103.2 (102.4–103.7) | 84.8 | 5.6 | 3.1 | 10.4 | 84.4 | 68.6 | 2.9 |
| hit | 31 | 271.8 (267.6–275.9) | 219.0 | 13.3 | 3.3 | 36.1 | 229.7 | 146.7 | 21.8 |

A fault in the bench: it sorts kernels into GEMM and attention by name,
and the attention kernel (`fmha_cutlassF_…`, PyTorch's memory-efficient
attention) matches its GEMM marker `cutlass`. The bench's own `gemm_ms`
counts attention as GEMM and its `attention_ms` is 0 everywhere. The GEMM
and attention columns above move the `fmha` kernels from one to the
other, using the top twelve kernels the bench kept; item 9 is scored on
the corrected GEMM time (as the bench reported it, 87.6%). The bench now files
attention kernels first (`kernel_kind` in bench/admitprof.py); the
committed run file is as it was measured.

At B=31 the forward is most of an admission on both paths, and GEMMs are
most of the miss path's GPU time. Both paths pad every row on the left to
the longest. On the miss path the 31 prompts hold 515 tokens and the
batch runs 713 rows of them (31 × 23), 27.8% pad. On the hit path the 31
suffixes after the cached blocks hold 368 tokens in 496 rows (31 × 16),
25.8% pad. The hit path spends less on GEMMs (146.7 ms, fewer rows) but
more around them: 42.0 ms in copy kernels (`direct_copy` and
`CatArrayBatchedCopy`, 280 calls, about ten per layer) against 2.7 on the
miss path, 21.8 ms of attention over the cached prefixes, 13.3 ms
of gather and 35.2 ms outside every timed phase. Tokenizing those 31 prompts
takes 8.2 ms on this Mac; what else is in the 35.2 ms is not measured.

### GPU

The card was at its power limit (`sw_power_cap`) in every one of the 103
samples during the bursts and in 16 of the 21 during the split, with the
SM clock at 1,408 MHz on average during the bursts (810 to 1,995).

### What follows

By the rule written with the prediction:

- Items 2 and 4 hold, so the next serving run sets
  `NANOSERVE_PREFILL_FIRST=1` against vLLM, concurrency 8 and 32, both
  workloads, both orders, with its own written prediction.
- The forward dominates the batched prefill (96.1% and 80.6% at B=31) and
  the GEMMs dominate the miss path's GPU time (85.3%). The gather, the KV
  write and the rest (as the table counts them) together are 3.9% of the
  miss admission and 19.4% of the hit one, under the 20% the rule names,
  by 0.6 points on the hit path. That margin is not a clear separation.
  The phase split is one instrumented pass, so the run has no repeat
  spread for the share itself. The clean admission's five reps span
  8.3 ms (267.6 to 275.9). If a span that size sat entirely outside the
  forward, in either direction, the share would be 16.9% to 21.8%, which
  covers 20%. The decision below rests on the rule as written, not on a
  measured gap. So the next change to the
  prefill itself is padding and the GEMM shapes: packing the rows without
  left padding would remove about a quarter of the prefill's rows on
  both paths. The hit path's copies are second.

### Limits

- In-process: no HTTP, and the arrivals are a schedule, not the server's.
- The attention and GEMM columns are corrected from the top twelve
  kernels per admission, not from every kernel. Item 9 holds either way:
  outside the top twelve the miss admission at B=31 has 10.4 ms of
  kernels, and if all of it were attention filed as GEMM the GEMM share
  would still be 80.9%.
- The 8.2 ms tokenizing time is from this Mac, not the L4 host.
- One card, one session, at the card's power limit throughout the bursts.
