# Weight-only int8 and int4 on the served T4 engine: the prediction

Written on 2026-12-23, before any GPU run for it, and pushed before the
session starts. The text above the first dated addendum is never edited
after the push; a test holds it to its pushed bytes. The scorer
(`bench/weight_quant_t4_summary.py`) and the script
(`scripts/kaggle_weight_quant_t4.py`) are pushed in the same commit and
frozen with it. Every band below is set from committed results only: there
is no GPU profile.

## Why this session

Weight-only int8 and int4 (`server/weight_quant.py`, `serve.py --quant`)
were built and measured on the Mac only
([results/weight_quant.json](../results/weight_quant.json), MPS,
`Qwen/Qwen2.5-1.5B-Instruct`). There, int8 cut the weights from 3,087 MB to
1,779 MB (0.576 of fp16), held perplexity (13.358 against 13.365) and top-1
agreement (0.988 against fp16's own 0.996), and was faster at batch 1 but
slower at batch 8. Nothing measured shows what it does on the engine a T4
serves, `paged_fused_graph`, through torch's CUDA int8 kernel
(`aten._weight_int8pack_mm`).

## From the committed figures to the T4

On a T4 the engine's defaults decode 72.49 tokens/s at concurrency 1
(`results/gemv_c1/summary.json`, the skinny-GEMM table on), so a step takes
13.80 ms. Reading 3,087 MB of weights in it is 224 GB/s on average. Taking
1.5 ms of the step as work that does not scale with the weights
(attention, norms, sampling), the weights stream at 251 GB/s. int8 reads
1,779 MB. If its kernel streams them as fast, a step takes 8.58 ms, 1.61
times the rate; at 75% of that rate, 10.94 ms and 1.26 times; at 55%,
14.38 ms and 0.96 times. Quantized projections also skip the skinny-GEMM
table and the merged projections, so the point estimate takes the middle
case: 1.25 times at concurrency 1, in a band of 0.85 to 1.65.

At concurrency 8 the engine's defaults serve 490.6 tokens/s
(`results/fused_default/summary.json`), a 16.3 ms step for 8 rows. On the
Mac int8 was 0.93 times fp16 at batch 8: a fused int8 kernel that wins as a
matrix-vector product can lose as a matrix-matrix one. If torch's CUDA
kernel reads the weights once for all 8 rows, int8 can still gain; if it
reads them per row, it loses heavily. The point estimate is 0.90 times, in
a band of 0.45 to 1.30.

int4 is not expected to run on a T4 at all. In torch 2.15, the version
pinned here, the CUDA int4 kernels (`aten._convert_weight_to_int4pack`,
`aten._weight_int4pack_mm`) are compiled only for compute capability 8.0
and later, and the matmul takes bfloat16 input, while the engine runs fp16
on CUDA; the T4 is 7.5. So int4 is attempted only in the quality step,
where each mode loads in its own process. If it fails there on this card,
it is recorded as "not run: sm75": not a miss and not a pass, and no item
predicts it. It stays out of the served run, so that a failed int4 kernel
cannot leave an error behind in the process that times fp16 and int8.

## The session

One Kaggle T4 session (`scripts/kaggle_weight_quant_t4.py`) at the commit
that adds this file, in this order:

1. setup: clone at the pinned commit, `uv sync`; the tree must be clean.
2. tests: `tests/test_weight_quant.py`, `tests/test_weight_quant_served.py`
   and `tests/test_engines_tiny.py`. If any fails, the session stops.
3. quality8: `bench.weight_quant_study --modes none int8` on CUDA with
   `Qwen/Qwen2.5-1.5B-Instruct`, `--gen 64`: perplexity on the fixed
   passage, and top-1 agreement teacher-forced on fp16's greedy
   continuation of the 4 prompts.
4. quality4: the same with `--modes none int4`; a failure is recorded.
5. served: `bench.weight_quant_served` with `--device cuda`,
   `--engine paged_fused_graph`, `--modes int8`, `--concurrency 1 8`,
   `--rounds 6`, `--waves 8`, `--max-tokens 128` and `--max-batch 8`. One
   service per arm (fp16 and int8), both alive; at each concurrency one
   untimed warm round, then 6 rounds with the two orders alternating, fp16
   first in round 1; each arm sends 8 x concurrency requests of exactly 128
   tokens (`ignore_eos`); the paired ratio is int8 tok/s over fp16 tok/s in
   the same round.

About 0.4 GPU-hours. The parts' caps (12 + 10 + 10 + 30 minutes) and setup
bound it at about 1.2. It is logged in the GPU ledger before the push.

## The prediction

| item | prediction                                                                                                                                                                                                                                                                                                                                                          |
| ---- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1    | the session runs as written: setup at the pinned commit with a clean tree, the tests pass, the int8 quality run returns rc 0 with the arguments above, the served run returns rc 0 with the arguments above and serves int8, and every round at concurrency 1 and 8 is complete (fp16 and int8 in each, every request done, every arm 8 x concurrency x 128 tokens) |
| 2    | int8's perplexity is 0.99 to 1.01 times fp16's, and its mean top-1 agreement is at least 0.97                                                                                                                                                                                                                                                                       |
| 3    | at concurrency 1, int8 over fp16 tok/s is 0.85 to 1.65 in the mean and in each order (int8 before fp16, int8 after) (point estimate 1.25)                                                                                                                                                                                                                           |
| 4    | at concurrency 8, the same ratio is 0.45 to 1.30 in the mean and in each order (point estimate 0.90)                                                                                                                                                                                                                                                                |
| 5    | the row: met                                                                                                                                                                                                                                                                                                                                                        |

## The rule for the row

- **met**: item 1 holds; int8 passes the quality bar (perplexity at most
  1.03 times fp16's and mean top-1 agreement at least 0.95, the gates in
  `tests/test_weight_quant_model.py`); and at concurrency 1 int8 is faster
  than fp16 in every one of the 6 rounds (the smallest paired ratio above
  1.0), so in both orders;
- **missed**: item 1 holds and the quality bar fails, or some round at
  concurrency 1 has int8 at or below fp16;
- **not called**: item 1 fails.

Items 2 to 4 are predictions of size; they do not decide the row. A met
row is stated with its terms: `Qwen/Qwen2.5-1.5B-Instruct` in fp16 against
weight-only int8 on a T4, the `paged_fused_graph` engine, one request at a
time, at the quality bar above. Concurrency 8 is reported whichever way it
goes and makes no claim either way unless its rounds are all on one side
of 1.0.

The speed bands are part of this prediction and frozen with it. If int8
comes out slower than fp16 at concurrency 1 (the dequantization in
torch's kernel costing more than the bytes it saves), the row is missed
and that is a valid negative result: the outcome says plainly that
weight-only int8 does not speed up decode on this engine and card.

Whichever way it goes, the README names it a 1.5B result on a T4. The
roadmap's row for a 7B to 8B model at concurrency 32 against vLLM stays
open: a 7B model in fp16 does not fit a 16 GB T4, and the Modal spend
limit is $0.

A session that fails in setup or in a step for a reason in the host, not in
the code (no GPU, a quota stop, a network failure), may be rerun once at the
same commit. A dated addendum says so before the rerun's results are read.

## 2026-12-23: the outcome

The session ran at `18e64fe6` on one Kaggle T4 (compute capability 7.5,
torch 2.15.0+cu132) for 33.8 minutes (`results/weight_quant_t4/session/`).
Setup was clean, 47 tests passed, and both quality runs returned rc 0. The
served run did not finish: it loaded both models and then ran into its
30-minute cap (rc 124). The harness wrote its results file only at the
end, so the served run left no figures. Scored by the frozen scorer
(`results/weight_quant_t4/summary.json`), the row is **not called**.

| item | prediction | result | hit |
| ---- | ---------- | ------ | --- |
| 1 | the session runs as written | the served run hit its cap, rc 124, no file | no |
| 2 | int8 perplexity 0.99 to 1.01 times fp16's, top-1 agreement at least 0.97 | 1.0007 times (13.360 against 13.350), agreement 0.984 | yes |
| 3 | at concurrency 1, int8 over fp16 0.85 to 1.65 | no data | no |
| 4 | at concurrency 8, the same 0.45 to 1.30 | no data | no |
| 5 | the row: met | not called | no |

int8 passes the quality bar on CUDA: perplexity 1.0007 times fp16's, and
mean top-1 agreement 0.984 against fp16's own 0.996 on its reference. The
row needed a speed result as well, and the session has none.

**int4: not run: sm75.** The int4 quality run returned rc 0, but it did not
measure int4. Each of the 196 projections failed to convert with "CUDA
error: named symbol not found" (torch 2.15 has no int4 kernel for compute
capability 7.5), `quantize_model` skipped all of them, and the "int4"
model was the fp16 one: the same bytes and the same perplexity, 13.350
(`weight_quant_t4_int4.json`, `quant_report`: 0 layers, 196 skipped). The
frozen scorer's `int4.status` reads "ran" because it looks at the rc only;
the status recorded here is "not run: sm75". int4 decides nothing.

**Why the served run ran out of time (not scored).** The quality step also
times decode in the eager paged engine, at batch 1, one repetition of 5
steps. There, int8 decoded at 14.5 tokens/s and fp16 at 25.1, 0.58 times.
That suggests torch's int8 kernel (`aten._weight_int8pack_mm`) costs more
per step on this card than reading the fp16 weights it replaces, the
opposite of the Mac. The served run decodes about 55,000 tokens per arm over both
concurrencies, about 110,000 in all; at that speed, and slower still at concurrency 8 where the
Mac already lost, the int8 arm alone could take most of the 30 minutes.
That is a likely cause, not a measured one: the served run printed
nothing until its end. The eager figure is one repetition and was not
predicted, so it makes no claim. It points away from the speedup at
concurrency 1 that the row needed.

**What changes.** A served run should write its file and print after every
round, so a cap leaves the rounds it finished; this one did not. The
README names this a 1.5B result on a T4, not called. The roadmap's row for
a 7B to 8B model at concurrency 32 against vLLM stays open: a 7B model in
fp16 does not fit a 16 GB T4, and the Modal spend limit is $0.

## 2026-12-23: session 2, the prediction

Written after session 1's outcome above and pushed before session 2
starts. Session 1 stays the primary result for this row: not called.
Session 2 is a second registered attempt at the same row with a fixed
harness, scored on its own by `bench/weight_quant_t4b_summary.py`, which
is pushed with this addendum and frozen with it, as is the script
(`scripts/kaggle_weight_quant_t4b.py`). The README reports both sessions.

**What was seen before these bands were set.** Session 1's outcome,
including the unscored eager figure: int8 decoded at 14.5 tokens/s and
fp16 at 25.1 at batch 1 in the quality step, 0.58 times. The bands below
were set after seeing it, and are sized from what is expected, not from
what would pass: int8 serving is expected to be slower than fp16 on this
card, so the row is predicted missed.

**Why slower.** torch 2.15's CUDA kernel for `aten._weight_int8pack_mm`
is a plain one: one thread per output element in 16 x 16 blocks, each
thread walking its weight row one byte at a time (neighbouring threads
read rows K bytes apart, so the reads do not coalesce), and the input and
the scales are cast to fp32 on every call and the output cast back. At
batch 1 only 16 of each block's 256 threads have work.

**From session 1's eager figure to the graphed engine.** In the eager
engine an fp16 step took 39.77 ms and an int8 step 69.08 ms, 29.3 ms more.
Part of that is launch cost the CUDA graphs remove: three extra casts on
each of 196 projections, 588 small kernels, about 6 ms at roughly 10 µs
each. The rest, about 23.3 ms, is kernel time the graph keeps. The served
engine's fp16 step at concurrency 1 takes 13.80 ms
(`results/gemv_c1/summary.json`), so an int8 step should take about
37.1 ms: 0.37 times fp16's tokens/s, in a band of 0.25 to 0.60. At
concurrency 8 (fp16 16.3 ms a step) the kernel's per-row work grows
while the weight reads are shared through the cache, so the int8 step
should take about 40 to 65 ms: 0.32 times, in a band of 0.15 to 0.55.

## Session 2

One Kaggle T4 session at the commit that adds this addendum:

1. setup: clone at the pinned commit, `uv sync`; the tree must be clean.
2. tests: `tests/test_weight_quant.py` and
   `tests/test_weight_quant_served.py`. If any fails, the session stops.
3. served: `bench.weight_quant_served` with `--device cuda`,
   `--engine paged_fused_graph`, `--modes int8`, `--concurrency 1 8`,
   `--rounds 6`, `--waves 2`, `--max-tokens 48` and `--max-batch 8`: both
   arms alive, one untimed warm round per concurrency, then 6 rounds with
   the two orders alternating, fp16 first in round 1; each arm sends 2 x
   concurrency requests of exactly 48 tokens per round. The harness now
   rewrites its file and prints a line after every build, warm-up and
   round, and marks the file complete only after the last round.

No quality step (session 1 measured int8's quality, and it held) and no
int4 (not run: sm75; not retried).

**The cap.** If int8 ran no faster than its eager batch-1 rate (14.5
tokens/s) at both concurrencies and fp16 no faster than its eager rate
(25.1), the 6 rounds would take 564 s; with 5 minutes to load both models
and capture the graphs, 14.4 minutes. The served cap is 30 minutes, a
2.1 times margin. With setup and the tests (cap 12 minutes) the session
should take under 0.55 GPU-hours, so the two sessions stay under the 1.2
GPU-hour cap for this row. Before the push the round loop was run end to
end at these settings on the tests' tiny model on CPU, and a run cut off
mid-way was checked to leave the rounds it had finished.

| item | prediction |
| ---- | ---------- |
| 1 | session 2 runs as written: setup at the pinned commit with a clean tree, the tests pass, the served run returns rc 0 with the arguments above, serves int8, marks its file complete, and every round at concurrency 1 and 8 is complete (both arms, every request done, every arm 2 x concurrency x 48 tokens) |
| 2 | at concurrency 1, int8 over fp16 tok/s is 0.25 to 0.60 in the mean and in each order (point estimate 0.37) |
| 3 | at concurrency 8, the same ratio is 0.15 to 0.55 in the mean and in each order (point estimate 0.32) |
| 4 | the row: missed |

## The rule for the row, session 2

- **met**: item 1 holds and at concurrency 1 int8 is faster than fp16 in
  every one of the 6 rounds (the smallest paired ratio above 1.0); the
  quality bar is session 1's, which int8 passed;
- **missed**: item 1 holds and some round at concurrency 1 has int8 at or
  below fp16;
- **not called**: item 1 fails.

Items 2 and 3 are predictions of size; they do not decide the row. A
session 2 that fails in setup or in a step for a reason in the host (no
GPU, a quota stop, a network failure) may be rerun once at the same
commit, with a dated addendum before its results are read. A harness cap
or a harness bug is not a host failure: it is recorded as a miss for this
attempt, and there is no third session.

## 2026-12-23: session 2, the outcome

Session 2 ran at `f2b120eb` on one Kaggle T4 for 8.8 minutes
(`results/weight_quant_t4b/session/`): setup clean, 17 tests passed, and
the served run returned rc 0 with its file complete, 6 rounds at each
concurrency. Scored by its frozen scorer
(`results/weight_quant_t4b/summary.json`), the row is **missed**, as
predicted. Session 1 stays the primary result (not called); this is the
second registered attempt.

| item | prediction | result | hit |
| ---- | ---------- | ------ | --- |
| 1 | session 2 runs as written | as written, complete, 12 of 12 rounds | yes |
| 2 | at concurrency 1, int8 over fp16 0.25 to 0.60 | 0.222 (0.221 to 0.223; int8 first 0.223, after 0.222) | no |
| 3 | at concurrency 8, the same 0.15 to 0.55 | 0.068 (0.067 to 0.069; int8 first 0.068, after 0.067) | no |
| 4 | the row: missed | missed | yes |

One request at a time, int8 decoded at 14.3 tokens/s (14.2 to 14.5 over
the rounds) against fp16's 64.6 (64.1 to 65.3); 8 at a time, 29.8 against
440.4. int8 was slower than fp16 in every round, in both orders, so the
row is missed. The ratios sit below both predicted bands: int8 is 4.5
times slower than fp16 at concurrency 1 and 14.8 times slower at 8.

**This is a negative result.** On a T4, weight-only int8 through torch
2.15's CUDA kernel saves memory (1,779 MB of weights against 3,087 MB)
and costs speed, a lot of it. `serve.py --quant int8` stays a memory
option, off unless asked for; it makes no speed claim on CUDA.

**Where the estimate went wrong.** The bands assumed the CUDA graphs would
take about 6 ms of launch cost out of int8's eager step and keep about
23.3 ms of kernel time. Instead, int8's time per token in the graphed
engine, 69.7 ms at concurrency 1 (from its tokens/s, prefill included),
is no shorter than its eager step in session 1 (69.08 ms): the kernel is the whole cost, and the graphs saved nothing.
At concurrency 8 a step of 8 tokens takes 268.6 ms, 3.9 times the time at
1, where fp16's grows from 15.5 to 18.2 ms; one thread per output element means the kernel's
work grows with the rows, the opposite of a matrix product that reads
the weights once for all of them.

**Session 1, read again (not scored).** At session 2's int8 rates, session
1's served load (about 55,000 tokens per arm) would have needed about 35
minutes for the int8 arm alone, past its 30-minute cap. That fits the
cap as the cause of session 1's failure; it is an estimate from session
2's rates, not a measurement in session 1.

The two sessions ran for 33.8 and 8.8 minutes, about 0.7 GPU-hours
together, under the 1.2 cap for this row. The roadmap's 7B to 8B row at concurrency 32 against vLLM stays
open: a 7B model in fp16 does not fit a 16 GB T4, and the Modal spend
limit is $0.
