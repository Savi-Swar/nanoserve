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

## Result

Run files: [results/l4_pf_serve/](../results/l4_pf_serve/). One L4 (Modal
L4C4), commit `c22773d3a0a9` with a clean tree, every part rc 0. The
first session started at 06:15 UTC on 2026-12-10, after the prediction
was merged (`b4d3b2e`, 06:11 UTC). The four sessions took 20.9 to 24.3
minutes each, 87.7 in all, after 1.7 minutes of setup. The card was at its
power limit (`sw_power_cap`) in all 72 runs.

<!-- pf-score:start -->
| # | Predicted | Measured | Verdict |
|---|---|---|---|
| 1 | rule off within 2% (tokens/s) and 10% (TTFT) of the last session | tokens/s -0.9% to -0.4%; TTFT +4.3% to +10.9% | miss |
| 2 | at least 90% of rule-on waves in two clusters; gap 40–75 ms below rule off | 100% two clusters; gap 49.4 to 59.0 ms lower | hit |
| 3 | TTFT p50 lower by 40–75 ms in each cell, ranges apart | 52.4 to 62.6 ms, apart in all 4 | hit |
| 4 | TPOT p50 within 0.5% of rule off | +0.78% to +0.82% | miss |
| 5 | rule-on/rule-off tokens/s 1.003–1.012, apart in at least 3 cells | 0.9982 to 1.0006, apart in 0 | miss |
| 6 | TTFT against vLLM: below at c8 (short apart); short c32 within 25 ms; shared c32 above by 20–80 ms | c8 -23.0 and -19.3 ms, short apart; short c32 +27.6; shared c32 +83.9 | miss |
| 7 | rule-on/vLLM tokens/s 0.990–0.999 at c8, 1.000–1.025 at c32 | c8 0.986, 0.987; c32 1.009, 1.001 | miss |
| 8 | the rule as given, every part rc 0, within 110 minutes | as given, rc 0, ended within 92 minutes | hit |
<!-- pf-score:end -->

Three of eight hit. The rule did what it does in-process: served time to
first token fell by 52.4 to 62.6 ms per cell, close to the in-process
(49.4 to 56.7 ms) gain, with the ranges apart in every cell. Nothing else
moved the way the prediction said. Request latency and throughput did not
change, and time per output token rose by about 0.8%.

### Time to first token

Time to first token p50, mean over six runs (min–max), ms:

<!-- pf-ttft:start -->
| Workload | Concurrency | Rule off | Rule on | Lower by | vLLM | Rule on − vLLM |
|---|---|---|---|---|---|---|
| shared prefix | 8 | 246.5 (237.9–262.4) | 186.5 (177.9–204.1) | 60.0 | 209.5 (179.4–271.7) | -23.0 |
| shared prefix | 32 | 424.4 (415.7–440.1) | 361.8 (357.8–365.0) | 62.6 | 277.9 (241.2–321.5) | +83.9 |
| short prompts | 8 | 222.0 (218.2–224.5) | 161.6 (158.1–163.3) | 60.4 | 180.9 (180.4–181.8) | -19.3 |
| short prompts | 32 | 355.6 (347.1–364.8) | 303.2 (287.3–315.4) | 52.4 | 275.6 (249.9–287.8) | +27.6 |
<!-- pf-ttft:end -->

At concurrency 8, nanoserve's time to first token is now below vLLM's on
both workloads. On short prompts the ranges are apart. At 32 it still
trails. Rule off was slower in this session than in the last, most on
shared prefix at 32 (+10.9%, the item 1 miss). Against this session's
vLLM, the rule closed 62.6 ms of the 146.5 ms gap there.

### Throughput and time per token

Tokens/s, mean over six runs (min–max), and time per output token p50, ms:

<!-- pf-tps:start -->
| Workload | Concurrency | Rule off | Rule on | vLLM | On/off | On/vLLM | TPOT off | TPOT on |
|---|---|---|---|---|---|---|---|---|
| shared prefix | 8 | 133.0 (132.6–133.2) | 133.1 (132.9–133.3) | 135.0 (134.1–135.5) | 1.0006 | 0.986 | 58.6 | 59.1 |
| shared prefix | 32 | 483.0 (481.0–484.7) | 483.2 (481.0–484.6) | 479.1 (471.9–483.6) | 1.0004 | 1.009 | 63.2 | 63.7 |
| short prompts | 8 | 134.4 (134.3–134.5) | 134.4 (134.3–134.5) | 136.2 (136.1–136.2) | 1.0002 | 0.987 | 58.2 | 58.7 |
| short prompts | 32 | 493.0 (492.1–493.8) | 492.1 (491.1–492.8) | 491.7 (490.3–493.4) | 0.9982 | 1.001 | 62.6 | 63.1 |
<!-- pf-tps:end -->

### Where the step went

The prediction assumed the step the rule removes would come off the end
of each wave. It did not. Time from a wave's last first token to its last
finished request, median over the waves, ms:

<!-- pf-tail:start -->
| Workload | Concurrency | Rule off | Rule on | Longer by | Rule off / 127 | Rule on / 128 |
|---|---|---|---|---|---|---|
| shared prefix | 8 | 7448.6 | 7507.6 | 59.0 | 58.65 | 58.65 |
| shared prefix | 32 | 8028.2 | 8092.8 | 64.7 | 63.21 | 63.23 |
| short prompts | 8 | 7395.6 | 7453.2 | 57.6 | 58.23 | 58.23 |
| short prompts | 32 | 7947.6 | 8015.9 | 68.3 | 62.58 | 62.62 |
<!-- pf-tail:end -->

Every request makes 128 tokens, so the late rows need 127 decode steps
after their first token. Rule off spends 127 step-times there. Rule on
spends 128: the two agree within 0.04 ms in every cell. The rule moves
one step from before the late rows' first token to after it, and the
wave ends when it did. Time to first token falls by that step and time
per output token rises by it (one step over 127 tokens is the 0.8%).

The step is not measured directly; the run records only each request's
send, first-token and end times. The engine loop (server/engine.py)
gives a reading that fits. The served engine overlaps decode steps: it
issues step N+1 before step N's tokens reach the host. When a row
finishes at step N with N+1 in flight, the loop waits for N+1 before it
delivers the finished rows. With the rule off, the first request in each
wave is one token ahead and finishes one step before the rest. The step
in flight then holds the others' last token, and the rule-off wave's
earliest row ends within 18 ms of the wave's last request. With the rule
on, every row finishes on the same step, so the step in flight makes
nothing and the whole wave waits for it.

### What follows

By the rule written with the prediction: item 4 missed, and the
rule-on/rule-off ratio is under 1.000 on short prompts at 32. The rule
stays opt-in.

- The next engine change is the overlapped step in flight when a batch
  finishes: if every row in the batch ends by length on step N, step N+1
  need not be issued. That change has its own prediction: with it, the
  rule should keep its time to first token and give back the step at the
  end, which is what this run's items 4 and 5 assumed.
- The packed prefill (no left padding) is next after that, for what
  remains of the gap to vLLM at concurrency 32.

### Limits

- The one-step reading is from timestamps and the engine code, not a
  trace of the steps.
- Rule-off TTFT was 4.3% to 10.9% above the last session's, so the
  session-to-session comparison is looser than the within-session one.
- The wall time in item 8 is bounded from control's spawn record (06:12
  UTC), the first session's start and the parts' minutes; the weight
  fetch is not timed in the bundle.
- One card, one session per order, at the card's power limit throughout.
