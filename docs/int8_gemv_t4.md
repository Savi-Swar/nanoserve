# A Triton int8 decode GEMV for the T4

## Why

[docs/weight_quant_t4.md](weight_quant_t4.md) measured weight-only int8 on
the served T4 engine (`Qwen/Qwen2.5-1.5B-Instruct`, `paged_fused_graph`)
through torch 2.15's `aten._weight_int8pack_mm`. Session 2 found int8
decoding at 0.222 times fp16's tokens/s at concurrency 1 and 0.068 times at 8. Read from torch's source, its CUDA kernel computes one output element per
thread and walks the weight row a byte at a time, which fits those figures.

Decode reads every weight once per step, so an int8 projection should be a
weight stream at about half of fp16's bytes. Session 1 measured the
quantized model at 1,779 MB of weights against fp16's 3,087 MB (the
embedding, shared with the output head, stays fp16). The weight bytes alone
put the ceiling at 3,087 / 1,779 = 1.74 times fp16's tokens/s, if a step
were nothing but weight reads at the same bandwidth. My message to control
proposing this row said 1.6 times; 1.74 is the figure the bytes give, and
this doc and the README use it. A step also does attention, the sampler and
launches, so the real ceiling is lower.

## The kernel

`server/kernels/int8_gemv.py` is `server/kernels/skinny_gemm.py`'s GEMV
form with int8 weights. One program per (block of output columns, K split)
streams its slab of the int8 weight once, K-contiguous, converts it to fp32
in registers, multiplies it by the few input rows (fp16 in, fp32
accumulate) and reduces over K. The per-channel scale factors out of the K
sum, so it is applied once to the accumulator, then the bias. Split-K
partials go through skinny_gemm's fixed-order reduce.

`Int8Linear` (quant mode `int8`) now dispatches through
`int8_gemv.linear`:

- on CUDA with Triton, up to 16 rows run the kernel at the config the table
  gives for the shape (`NANOSERVE_INT8_GEMV_TABLE`), else a default;
- more rows (prefill) dequantize the weight and call `F.linear`;
- CPU, MPS and machines without Triton keep torch's kernel;
- `NANOSERVE_INT8_GEMV=0` turns the kernel path off.

Quant mode `int8_aten` keeps torch's kernel on every device: the path
PR 105 measured. It is the reference arm.

## The correctness gate, before any GPU time

Control's condition: on Triton's CPU interpreter, the kernel matches torch's
`int8pack_mm` within a stated tolerance across shapes, including every
Qwen2.5-1.5B projection shape, odd K and N, and 1 and 8 rows; hand mutants
on the dequant scale, the K-loop bound and the masking are killed.

`tests/test_int8_gemv_interpret.py` runs 22 cases in the interpreter (Linux
only; CI runs it):

- the seven projection shapes (q and o 1536 by 1536; k and v 256 by 1536,
  q, k and v with bias; gate and up 8960 by 1536; down 1536 by 8960) at 1
  and 8 rows;
- odd shapes: 37 by 100, 129 by 257, 1 by 31, 300 by 1000 at 16 rows;
- split-K configs whose splits end inside a block.

The tolerance is a worst-case bound, not a fitted one (`int8_gemv.tolerance`).
Each product of an fp16 input and an int8 weight is exact in fp32. The
error is the fp32 additions (at most BLOCK_K - 1 inside a block in any
order, one per block step, one per split, then the scale and the bias), each
off by at most 2^-24 of the magnitudes it adds, plus the output's rounding
to fp16 (2^-10 of the result is allowed against half an ulp's 2^-11). Against
torch, the bound is the kernel's plus torch's (a sum over K in any order).

Two things make the masks observable. The input is a view into a wider
buffer whose extra columns are NaN, so an unmasked load past K turns outputs
into NaN. The output is a view into a larger buffer filled with a sentinel,
so a store outside it shows.

torch's CPU `int8pack_mm` is not a reference for every shape: with K not a
multiple of 16 its fp16 output is off by 10 to 30% of the result at K = 100,
and NaN in fp32. So the comparison with torch covers the shapes whose K is a
multiple of 16, which are all of the model's. The CUDA test compares against
torch's CUDA kernel on every shape, odd ones included.

### The gate's outcome

The gate passed on Linux runners (Triton 3.9.0's interpreter) on the tree
of 5a2e6b34 (the diff from the pushed 587631f3, applied in the runner; it
was rerun after the row cap and the smaller default configs below):
- all 22 cases inside the bound, the worst at 0.47 of it, which is about
  the fp16 output rounding alone (half an ulp is half the allowed 2^-10);
- the 16 cases whose K is a multiple of 16 inside the kernel's bound plus
  torch's against torch's `int8pack_mm`, the worst at 0.28 of it;
- 17 of 17 hand mutants killed: the scale left off, applied twice, or read
  one channel over; the K loop one block short or starting a block late; a
  split's start offset; the K mask loosened, off by one, or dropped from the
  input load or the weight load; the weight load's N mask dropped; the
  store's N or M mask dropped; the split-K partial's offset; the split
  length; the bias left off; and the accumulator rounded to fp16 after every
  block.

The same runs passed the end-to-end test of the profile's bench in the
interpreter (`test_the_bench_runs_end_to_end_in_the_interpreter`): its real
compile children, the tuning, the three arms, the numerics check and the
table, everything but the CUDA timing.

A first round at f6a2eb4 left three survivors. Two were weight-load masks
whose removal changes no stored value (the extra products meet a masked-off
zero input or land in columns that are not stored); they are killed since
the weight ends at a page with no access. The third set the accumulator's
initial dtype to fp16, which the interpreter promotes back to fp32 at the
first add (compiled Triton would refuse the change in type), so it was
replaced by rounding the accumulator to fp16 after every block.

The runner, its log and the verdicts are in `results/int8_gemv_t4/interpret/`
(`mutants.jsonl` names the offload run of each).

## The profile session (unscored)

One Kaggle T4 session, logged in the ledger as exploration. Its figures may
inform the scored session's bands; the prediction will say which.
`scripts/kaggle_int8_gemv_profile.py` runs, each part under its own cap:

1. **tests** (8 min): `tests/test_int8_gemv.py`, where the CUDA tests run:
   the kernel against torch's CUDA kernel on every model shape and odd
   shapes at 1, 8 and 16 rows, a CUDA-graph replay, the prefill path; and
   the weight-quant tests.
2. **bench** (15 min): `bench/int8_gemv_bench.py`. For every projection
   shape at 1, 4 and 8 rows it times fp16 cuBLAS, torch's int8 kernel and
   the Triton kernel at each candidate config, from DRAM, the three arms in a
   rotating order inside each repeat. It writes the best config per shape as
   a table after every shape.
3. **served** (12 min): `bench/weight_quant_served.py` with that table:
   fp16, int8 (the kernel) and int8_aten (torch's kernel) on
   `paged_fused_graph`, 2 rounds at concurrency 1 and 8.

Expected about 0.35 GPU-hours (setup about 4 minutes, then about 2, 10 and
8); at most about 0.65 if every part runs to its cap. Control's cap for the
row is 1.2 GPU-hours: the profile, one scored session of about 0.5, and the
rest for host failures only.

## 2026-12-23: the first profile session failed on my bug

Kaggle version 1 ran at cba670d9 for about 9 minutes (about 0.2 GPU-hours)
and stopped in its tests part, at the 8-minute cap (rc 124), after 11 tests
had passed: the CPU tests and the kernel against torch's CUDA kernel at 1 and
8 rows on the q shape. The twelfth, the same check at 32 rows, did not
finish: at the default config a program's broadcast product was 32 by 64 by
128 fp32 elements, eight times what the bench allowed itself, and Triton
apparently did not finish compiling it on the T4 within the cap. No bench and
no served figures were written. It was not a host failure.

The fix: the kernel takes at most 16 rows (more go to the dequantize-and-
cuBLAS path), the default config narrows its columns until the tile is at
most 2^14 fp32 elements, half of a 2^15 bound (64 columns up to 2 rows, 32
at 4, 16 at 8, and 16 by 64 at 16), and
the kernel refuses a config over that bound instead of compiling it. The
tests and the interpreter cases use 16 rows where they used 32.

## 2026-12-23: the second profile's outcome (unscored)

Kaggle version 2 ran at 4403abbb for about 10 minutes (the kernel log ends
at 577 s; about 0.16 GPU-hours), every part rc 0, under control's 0.4 cap.
Files: `results/int8_gemv_t4/profile/`.

- **tests:** 52 passed, the CUDA ones included: the kernel inside its bound
  against torch's CUDA kernel on every model shape and the odd shapes at 1,
  8 and 16 rows, the CUDA-graph replay and the prefill path.
- **compile:** 144 (rows, bias, config) jobs, each under a 30 s timeout: 0
  timed out, 0 failed; the median took 1.6 s and the slowest 12.1 s.
- **bench:** every shape's best config passed the numerics check. Summed
  over the 196 projections of a step, the decoder blocks' projections took:

  | rows | fp16 cuBLAS | torch's int8 kernel | the int8 GEMV |
  | ---- | ----------- | ------------------- | ------------- |
  | 1 | 11.1 ms | 61.5 ms | 13.5 ms |
  | 4 | 11.7 ms | 114.1 ms | 37.9 ms |
  | 8 | 11.8 ms | 202.0 ms | 126.9 ms |

  At 1 row the kernel streamed its int8 weights at 32 to 112 GB/s, where
  fp16 cuBLAS read its weights at 142 to 250 GB/s (a device copy ran at
  242). At 8 rows the kernel fell to 6 to 11 GB/s. It is not a weight
  stream: the GEMV form's broadcast multiply and its reduction over each K
  block cost more than the bytes, and that cost grows with the rows.
- **served** (2 rounds, fp16 first in both, so no order split): one request
  at a time, int8 decoded at 40.1 tokens/s against fp16's 64.8, 0.618 times
  (0.617 to 0.620), and torch's kernel at 14.3, 0.220 times; 8 at a time,
  58.3 against 441.0, 0.132 times (0.131 to 0.133), and torch's kernel 0.067
  times.

So the kernel is 2.8 times torch's kernel one request at a time and 2.0
times at 8, and still slower than fp16 at both: far from the 1.74 ceiling.

## The prediction

The scored session, `scripts/kaggle_int8_gemv_t4.py`, runs the kernel at the
profile's table (`results/int8_gemv_t4/table.json`, the best config per shape
at 1, 4 and 8 rows; other row counts take the table's next row count up):
tests, then quality (perplexity and top-1 agreement through the kernel for
decode rows and the dequantize path for prefill), then fp16 against int8 on
`paged_fused_graph`, 6 rounds at concurrency 1 and 8 in both orders, 2 x
concurrency requests of 48 tokens per arm per round.
`bench/int8_gemv_t4_summary.py` scores it.

**These bands were set after the profile, and the profile's figures inform
them:** the served ratios 0.618 at concurrency 1 and 0.132 at 8, and the
bench's step times. The scored session runs the same kernel at the same
table on the same kind of card, so I expect its ratios near the profile's.
The bands allow for another T4 host and for the order split the profile did
not have: about 10% around 0.618, and about 20% around 0.132, where the
tokens/s at 8 depends more on how the requests batch.

| item | prediction |
| ---- | ---------- |
| 1 | the session runs as written: setup, tests, quality and the served A/B rc 0, the served file complete with 6 rounds per concurrency, every round all its tokens, and the Triton kernel ran at the table (its launches above 0, the table loaded) |
| 2 | quality, at session 1's gates: int8 perplexity 0.99 to 1.01 times fp16's, mean top-1 agreement at least 0.97 |
| 3 | at concurrency 1, int8 over fp16 tokens/s 0.56 to 0.68: the mean and each order's mean |
| 4 | at concurrency 8, the same 0.11 to 0.16 |
| 5 | the row: **missed** |

The row is met when item 1 holds, int8's quality is within the committed
bar (perplexity at most 1.03 times fp16's, agreement at least 0.95) and int8
is faster than fp16 in every round at concurrency 1 (the smallest per-round
ratio above 1). Otherwise it is missed; if item 1 fails it is not called.
I predict it missed: at 0.62 times fp16 one request at a time, int8 weight-
only decode through this kernel is a memory option on a T4, not a speed one.

A rerun is allowed for a host failure only (Kaggle never starting the
session, the GPU or the network failing outside the harness). A harness cap
or a harness bug is a recorded miss with no rerun.

The README will report the result against PR 105's figures with torch's
kernel (0.222 times fp16 at concurrency 1, 0.068 at 8) and against the 1.74
ceiling, whatever the outcome.

## 2026-12-23: the outcome: not called, on my bug

The scored session (Kaggle `nanoserve-int8-gemv-t4` version 1, at
5dce0c05, the commit that froze the prediction above) ran about 2 minutes
(its kernel log ends at 112 s; about 0.03 GPU-hours) and stopped after its
tests part: 52 passed, 1 failed. The failure was mine, in a test this row
added: `test_the_file_records_the_int8_gemv_launches` expected the served
file to record 0 int8 GEMV launches on the CPU, but the file recorded the
process's launch counter, and the CUDA tests earlier in the same pytest run
had launched the kernel 27 times. No quality or served figures were taken.

Scored by `bench/int8_gemv_t4_summary.py`
(`results/int8_gemv_t4/summary.json`): item 1 missed (the tests part
failed), items 2 to 4 have no figures, and the row is **not called**, so
item 5 (missed predicted) is not hit either. Under the prediction's rule a
harness bug is a recorded miss with no rerun, and the GPU reserve left in
the row's 1.2 hours is for host failures only, so this session is the row's
scored outcome.

The fix, after the session: the served harness now records the launches in
its own run (the counter less its value when the run starts), and the test
sets the counter to 27 before the run; it fails on the old harness. The
kernel and the scorer are unchanged.

What the row did measure is the unscored profile above: through this kernel
int8 decoded at 0.618 times fp16's tokens/s one request at a time and 0.132
times at 8, against 0.222 and 0.068 with torch's kernel in PR 105's scored
session. That is 2.8 times torch's kernel one request at a time in the same
profile session, still slower than fp16, and far under the 1.74 times the
smaller weights would allow if decode were a pure weight stream. On this
card weight-only int8 stays a memory option.

## 2026-12-23 addendum: a second registered session

Control approved one more scored session for this row, with the row's GPU
total staying at or under 1.2 hours (about 0.36 before it). Session 1's
outcome above stays as written and stays primary: it is not called. Session
2 is a second registered attempt, and the README reports both.

**The only change since the prediction commit (5dce0c05)** is the
`int8_gemv.kernel_calls` field the served harness writes: it now counts the
launches in its own run, the counter less its value when the run starts,
instead of the process's total. The test that failed in session 1,
`test_the_file_records_the_int8_gemv_launches`, now sets the counter to 27
before the run. In the session's served part, its own process, the starting
value is 0, so the field means the same there as before. The kernel, the
scorer (`bench/int8_gemv_t4_summary.py`), the session script and the table
are byte-identical to 5dce0c05's.

**Session 2 is predicted exactly as session 1:** the same items 1 to 5, the
same bands (concurrency 1: 0.56 to 0.68; concurrency 8: 0.11 to 0.16;
quality at session 1's gates), the same rule for the row, and the same row
prediction, **missed**. It is scored by the same scorer at the new commit.

**Before the push, the tests part was run in the exact order and the single
pytest process it uses on Kaggle**, on this Mac (the CUDA tests skip): 27
passed, 26 skipped. It was run again with a pytest plugin that gives every
kernel's process-wide counter the value 27 before any test, as the CUDA
tests leave them on Kaggle; it also passed. With that plugin, 5dce0c05's
harness and test fail exactly as session 1 did (`{'kernel_calls': 27} !=
{'kernel_calls': 0}`). Plugin and logs: `results/int8_gemv_t4/order_check/`.
A grep found no other process-wide counter or state read by the served or
quality parts. The served harness reads only the int8 GEMV's counter and
table; the quality study reads none. The table tests reset the table in a
`finally`.

**No third session.** If session 2 fails on a harness or test bug, it is
recorded as not called. Only a host failure (Kaggle never starting the
session, the GPU or the network failing outside the harness) reruns it.

## 2026-12-23: session 2's outcome (secondary): missed, as predicted

**Session 1's "not called" stays the row's scored outcome.** The frozen
rule allowed a rerun for a host failure only, and session 1 failed on my
bug. Session 2 ran outside that clause, on control's approval given after
session 1. It was registered in the dated addendum above and paid from the
GPU reserve the prediction kept for host failures. Its result is a
secondary registered attempt: it hitting item 5 does not make the frozen
prediction's item 5 hit.

Kaggle `nanoserve-int8-gemv-t4` version 2 ran at fc1be1b1, the addendum's
commit. Its kernel log ends at 374 s, about 0.10 GPU-hours. Every part
returned rc 0: tests 53 passed, quality, then the served A/B. Files are in
`results/int8_gemv_t4/session2/`. It was scored by the unchanged scorer at
`--ref fc1be1b1`, in `results/int8_gemv_t4/summary2.json`:

| item | prediction | session 2 | hit |
| ---- | ---------- | --------- | --- |
| 1 | runs as written | every check holds: 6 rounds per concurrency in alternating orders, every round all its tokens, the kernel launched 2,940 times at the 12-shape table | yes |
| 2 | perplexity 0.99 to 1.01 times fp16's, agreement at least 0.97 | 1.0005 (13.357 against 13.350), agreement 0.984 | yes |
| 3 | concurrency 1: 0.56 to 0.68, the mean and each order | 0.617 (0.612 to 0.621); int8 first 0.618, fp16 first 0.617 | yes |
| 4 | concurrency 8: 0.11 to 0.16 | 0.131 (0.128 to 0.133); int8 first 0.131, fp16 first 0.131 | yes |
| 5 | the row missed | missed: int8 slower than fp16 in every round | yes |

"Session 1's gates" in item 2 means PR 105's weight-quant session 1:
perplexity 0.99 to 1.01 times fp16's and top-1 agreement at least 0.97.
They are the scorer's `PPL_RATIO` and `AGREE`. It does not mean this row's
session 1, which took no quality figures.

One request at a time, int8 through the kernel decoded at 39.2 tokens/s
against fp16's 63.5; 8 at a time, at 56.3 against 429.6. Against PR 105's
scored figures with torch's kernel (0.222 times at concurrency 1, 0.068 at
8), the kernel is faster, still slower than fp16, and far under the 1.74
ceiling. On this card weight-only int8 is a memory option: 1,779 MB of
weights against fp16's 3,087 MB, at quality within the gates.

The quality file records no launch count, so I cannot show from it that its
decode steps ran through the kernel. The served file can, and does.

Correction: the section on the first profile says it ran "about 0.2
GPU-hours". Its kernel log ends at 543 s, which is 0.15. The row's GPU
total by kernel logs is 0.15 + 0.16 + 0.03 + 0.10 = 0.45 hours of the 1.2
cap.
