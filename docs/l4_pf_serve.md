# The prefill-first rule served on the L4, against vLLM

## Why

In-process, `NANOSERVE_PREFILL_FIRST=1` took the decode step out of every
burst's admission and lowered the burst's time to first token p50 by 49.4
to 56.7 ms in every cell, about one batch-1 decode step (56.6 ms)
([admission result](l4_admit.md#result)). The bursts there were a replay
of the served pattern, with no HTTP. This run serves the 7B with the rule
off and on in one session, against vLLM, on the workloads where nanoserve
trails vLLM on time to first token.

The last served session with this engine (tensor-core attention, prefix
cache, captured prefill; [result](l4_tc_serve.md#result)), pooled over its
two orders (six runs per cell): tokens/s and time to first token p50, mean
(min–max), and the median gap between the two clusters of first tokens in
nanoserve's waves:

<!-- pf-baseline:start -->

| Workload      | Concurrency | nanoserve, tok/s    | vLLM, tok/s         | Ratio | nanoserve TTFT, ms  | vLLM TTFT, ms       | Cluster gap, ms |
| ------------- | ----------- | ------------------- | ------------------- | ----- | ------------------- | ------------------- | --------------- |
| shared prefix | 8           | 133.8 (133.5–133.9) | 135.6 (135.0–136.0) | 0.986 | 231.9 (224.0–245.5) | 203.7 (179.6–252.6) | 150.2           |
| shared prefix | 32          | 487.7 (484.6–489.7) | 483.6 (476.2–488.6) | 1.008 | 382.7 (374.6–390.7) | 280.2 (247.5–332.9) | 289.1           |
| short prompts | 8           | 134.9 (134.9–135.0) | 136.6 (136.6–136.6) | 0.988 | 212.8 (211.2–216.2) | 180.9 (180.2–182.1) | 142.8           |
| short prompts | 32          | 495.5 (495.2–495.8) | 495.3 (494.4–495.7) | 1.000 | 335.0 (325.2–340.2) | 270.8 (268.8–274.0) | 266.6           |

<!-- pf-baseline:end -->

Every one of nanoserve's 72 waves there came in two clusters of first
tokens. The gap between them holds the decode step the rule removes. If
the in-process gain carries over, nanoserve's time to first token at
concurrency 8 falls below vLLM's mean, and at 32 the gap to vLLM narrows by
about a step. Throughput moves little: one step of about 7.6 to 8.4 s per
wave is under 1%.

## The change

The code this run pins (`c22773d3a0a9`) adds no engine change. The rule is
the one the admission run measured. It adds:

- `nanoserve_prefix_pf` in `bench.compare`: `nanoserve_prefix` with
  `NANOSERVE_PREFILL_FIRST=1`, named `+prefill_first`. Every nanoserve
  server now sets the flag to 0 or 1, so the rule-off server is off
  whatever the environment says.
- `prefill_first` in `/info`, so each cell of the run file records the
  rule as the server ran it.
- repro parts `short_pf` and `headline_pf`, and their summary
  (tests/test_pf_serve_code.py).

## The run

`scripts/l4_pf_serve.py` runs repro parts `short_pf,headline_pf,summary`
at the commit it pins, on one L4 (Modal):

- Qwen2.5-7B-Instruct served with the tensor-core kernel
  (`NANOSERVE_FUSED_ATTN=3`) and captured prefill, the prefix cache on.
- Three servers per `bench.compare` session: vLLM 0.34.0, nanoserve rule
  off and nanoserve rule on. Each serves concurrency 8 and 32, 3 runs each,
  128 tokens per request, as in the last session.
- Two sessions per workload: `vllm nanoserve_prefix nanoserve_prefix_pf`
  and the reverse. Rule off is in the middle both times and next to rule
  on. Results are pooled over the two orders, six runs per server per cell.
- About 90 minutes on the card, about 1.5 L4-hours.

## Prediction

Rule on and rule off below are nanoserve's two servers in this session,
pooled over both orders (mean, and min–max over six runs). A range is
apart when the two min–max ranges do not overlap.

1. The session matches the last one: rule-off tokens/s within 2% of the
   last session's nanoserve mean in each of the four cells, and time to
   first token p50 within 10%.
2. In each cell, at least 90% of the rule-on waves have two clusters of
   first tokens. The median gap between the clusters (from the first
   cluster's first token to the second's, waves taken in send order) is 40
   to 75 ms below rule off's.
3. In each cell, the rule lowers time to first token p50 by 40 to 75 ms,
   with the ranges apart.
4. In each cell, time per output token p50 with the rule on is within
   0.5% of rule off.
5. In each cell, the rule-on/rule-off tokens/s ratio is 1.003 to 1.012,
   with the ranges apart in at least three of the four cells.
6. Time to first token p50 with the rule on, against vLLM's mean in this
   session:
   - concurrency 8: below vLLM's in both workloads; on short prompts the
     ranges are apart;
   - short prompts at 32: within 25 ms of vLLM's, either side;
   - shared prefix at 32: above vLLM's by 20 to 80 ms.
7. The rule-on/vLLM tokens/s ratio is 0.990 to 0.999 at concurrency 8 and
   1.000 to 1.025 at 32, in both workloads.
8. Every server reports the rule it was given (`prefill_first` in `/info`).
   Every part ends with rc 0, and the run ends within 110 minutes of the
   wrapper's start.

What the result decides:

- If items 3 and 4 hold and the rule-on/rule-off ratio is at least 1.000
  in all four cells, the rule becomes the default in its own PR. That PR
  moves the README's 7B L4 rows to this run's rule-on figures.
- If item 3 fails in a cell, the rule stays opt-in, and the result says
  where it did not carry over and what the waves show.
- Whatever remains of the gap to vLLM's time to first token at
  concurrency 32 goes to the next change the admission run pointed to:
  packing the prefill rows without left padding (26 to 28% of the rows).

## Limits

- One card, one session per order. The comparison with the last session
  (item 1) is across sessions; the rule's effect (items 2 to 5) is within
  one.
- Rule off always runs second, so it is never a session's first or last
  server. Rule on is last in one order and first in the other.
- vLLM's time to first token varied widely in the last session (179.6 to
  252.6 ms on shared prefix at concurrency 8). Item 6 compares against
  means, and only short prompts at 8 is predicted apart.
- The cluster reading (item 2) infers admissions from first-token times;
  the server's arrival times are not recorded.
