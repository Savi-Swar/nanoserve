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
