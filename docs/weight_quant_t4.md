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
