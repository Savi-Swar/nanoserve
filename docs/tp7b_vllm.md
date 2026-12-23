# A 7B model against vLLM on two T4s, at concurrency 32

## Why, and which form of the row

The roadmap's 7B row asks for 90% of vLLM's throughput at concurrency 32 on
one GPU. Its end state asks for parity on a 7B to 8B model "on 1 to 2
GPUs". The one-GPU form cannot run here: Qwen2.5-7B-Instruct is 15.2 GB in
fp16, and a T4 has 16 GB. The cards this project can use without spend
(Kaggle's) are T4s. So this row measures the two-GPU form: both engines
split the model over Kaggle's two T4s with tensor parallelism.

- nanoserve: `serve.py --tp 2` with the engine's defaults for the compiled
  CUDA-graphed engine (`nanoserve_default_tp` in `bench.compare`:
  `paged_fused_graph_compiled`, the captured prefill, the tensor-core
  attention kernel, prefill-first admission and the idle-step skip;
  docs/tp_graph.md).
- vLLM 0.34.0: `--tensor-parallel-size 2` (`vllm_tp_nopc`).

## Like for like

What both arms share:

- **Model and dtype:** the same model at the same pinned revision
  (a09a35458c702b33eeacc393d103063234e8bc28), read by both from one
  downloaded snapshot, in fp16.
- **KV pool:** the same, in 16-token blocks per GPU. nanoserve's pool for
  the cell (`bench.compare.nanoserve_blocks`: room for a 128-token prompt
  plus the 128-token budget for every slot, plus 32 blocks of slack, so 576
  blocks at concurrency 32) is given to vLLM with `--block-size 16
--num-gpu-blocks-override`. That replaces the pool vLLM would size from
  its memory fraction.
- **Prefix cache:** off in both. nanoserve's default arm has none, and vLLM
  is started with `--no-enable-prefix-caching`.
- **Batch:** at most 32 sequences (`--max-batch` and `--max-num-seqs`).
- **Client and prompts:** the same `bench.compare` client, short prompts,
  128 tokens per request with EOS ignored. Greedy at temperature 0, with
  vLLM's own sampling defaults (`--generation-config vllm`,
  `repetition_penalty` 1.0 in every request).
- **Rounds:** both orders.

vLLM keeps its `--max-model-len 2048`. nanoserve has no such flag, and its
limit per request is the block pool. No request here is longer than 256
tokens, so the limit never applies.

## The rehearsal (unscored)

`scripts/kaggle_tp7b_rehearsal.py` runs once before any prediction is
written. It is exploration: it shows whether vLLM's tensor parallel runs on
Kaggle's two T4s, how long each 7B server takes to start, each arm's tok/s,
and how far the two engines' greedy texts agree. Its tests part also runs
the CUDA launch-count test held from the int8 row
(`test_int8linear_launches_the_kernel_once_per_decode_call_on_cuda`).

If vLLM's tensor parallel does not run there, the row is written up as not
measured: vLLM TP=2 on Kaggle 2xT4. There is no hunt for workarounds past
the cap.

## The rehearsal's outcome (unscored, 2026-12-23)

The rehearsal ran at 82cb93982402ea1bb6108e0173f8f6293b71aba8 and took
about 0.36 session hours (2×T4): 1,282 s by the kernel log. Its files are
in `results/tp7b_vllm/rehearsal/`.

- **vLLM's tensor parallel runs on Kaggle's two T4s.** vLLM 0.34.0 used
  NCCL with its custom all-reduce, compiled with torch.compile and captured
  CUDA graphs (piecewise for 11 sizes up to 64 tokens). Its whole startup config is in
  `logs/round_*/vllm_tp_nopc_c32.log`.
- **Setup:** every step rc 0, in 3.0 minutes. Both engines read the model
  at the pinned revision.
- **Tests:** 52 passed, none skipped, including the int8 CUDA launch-count
  test.
- **Start time:** nanoserve was ready in 216 s and 144 s; vLLM in 197 s
  and 103 s. The first load of each round read a cold page cache.
- **Errors:** none. Every run produced 8,192 tokens.

| round | arm | tok/s, run 0 and run 1 | TPOT p50 (ms) |
|---|---|---|---|
| a (nanoserve first) | nanoserve | 520.6, 531.3 | 59.1, 57.9 |
| a | vLLM | 550.5, 617.0 | 49.5, 49.9 |
| b (vLLM first) | vLLM | 555.9, 620.4 | 49.5, 49.5 |
| b | nanoserve | 530.8, 530.0 | 58.0, 58.0 |

**vLLM's first timed run pays a one-time cost.** The rehearsal's warm-up
sent its 8 requests one at a time, as `bench.compare` does by default. So
vLLM met its first 32-sequence batch in timed run 0:
- its last first token came at 1.98 s and 1.95 s, against 0.39 s and
  0.40 s in run 1;
- its TPOT was the same in both runs.

nanoserve's two runs are within 2.1% of each other. With both runs counted,
nanoserve over vLLM is 0.901 and 0.902. Over the second runs alone it is
0.861 and 0.854. That decode gap (58 ms against 49.5 ms a step) is the
steady state.

**Text agreement:** the two engines' greedy texts agree closely.
- 29 of 32 prompts gave the same 128-token text in round a, and 30 of 32 in
  round b.
- Every prompt shares its first 64 characters. The shortest common prefix
  is 343 characters.
- The splits come late. That is what fp16 sums taken in a different order
  (the two engines' all-reduce and kernels) do when they tip a near tie;
  this run does not show the cause.

## The prediction (frozen before the scored session)

Written on 2026-12-23, before `scripts/kaggle_tp7b_vllm.py` runs.
`bench/tp7b_vllm_summary.py` scores it. This text, the script and the
scorer are frozen at the commit that adds them.

### The session

The script runs on Kaggle's two T4s at that commit, with the same setup and
tests part as the rehearsal. Then come four rounds:
- **Order:** round 1 runs nanoserve first, round 2 vLLM first, round 3 as
  round 1, round 4 as round 2.
- **Each round** is one `bench.compare` run over both arms: short prompts,
  concurrency 32, 3 timed runs of 64 requests of 128 tokens.
- **Warm-up:** each arm first gets 64 warm-up requests sent at concurrency
  32 (`--warmup-at-concurrency`, new here). Neither arm's timed runs then
  include a first-time batch shape. The rehearsal showed that cost in vLLM's
  run 0.
- **This change favours vLLM.** On the rehearsal's runs it moves the ratio
  from about 0.90 to about 0.86.

Everything in "Like for like" holds unchanged:
- the same model revision and fp16;
- the same 576-block pool of 16 tokens per GPU;
- no prefix cache;
- at most 32 sequences;
- the same client, prompts, lengths and greedy sampling;
- vLLM's `--max-model-len` 2048 (never reached);
- vLLM 0.34.0, with its config in the committed server logs.

### What is measured

- **R_k:** for round k, nanoserve's mean tok/s over its 3 timed runs
  divided by vLLM's.
- **Validity:** a round counts when both cells have 3 runs, every run has
  no error and 8,192 tokens, and the compare run is complete. The row is
  called only when all four rounds are valid.
- **The correctness gate**, per round, on the texts of each arm's first
  timed run:
  - all 32 prompts answered;
  - at least 24 of 32 give the same text from both engines;
  - at least 30 of 32 share their first 64 characters.

  The rehearsal gave 29 and 30 identical and 32 of 32, so the gate leaves
  room for nondeterminism, not for a wrong engine. It must pass in every
  round.
- **Hit:** the gate passes and every R_k is at least 0.90, so both orders
  are at the target.
- **Miss:** the gate fails in a round, or every R_k is below 0.90.
- **Neither:** any other result is "straddles the target", which is not a
  hit.

### The prediction

The row misses. It is decode-bound: nanoserve's two-GPU step at batch 32 is
about 17% slower than vLLM's.

| # | item | band |
|---|---|---|
| 1 | the verdict | miss |
| 2 | median R_k over the four rounds | 0.83 to 0.89 |
| 3 | mean R_k of the nanoserve-first rounds, and of the vLLM-first rounds | each 0.83 to 0.89 |
| 4 | the correctness gate | passes in every round |
| 5 | nanoserve's mean TPOT p50 | above vLLM's in every round |
| 6 | (max − min) / mean tok/s over a cell's 3 runs | at most 5% in every cell |

**Bands taken from the rehearsal:**
- the ratio band in items 2 and 3, centred on its second runs (0.854 and
  0.861), widened for a different Kaggle host;
- the gate levels;
- item 5, from its TPOTs;
- the warm-up change, which item 6 checks.

### Budget and reruns

- **Session cap:** `SESSION_S` is 1.5 session hours (2×T4), twice a
  pessimistic 0.75. The rehearsal's rounds took 9.9 and 7.3 minutes; each
  scored round adds a run and a 64-request warm-up per arm.
- **Part caps:** 8 minutes for the tests and 18 per round.
- **Row total:** with the rehearsal at most 0.50 session hours (2×T4), the
  row stays within its 2.0.
- **Rerun clause, host failures only:**
  - **What counts:** Kaggle never starts the kernel, a setup step fails for
    the host (the clone, a package or the model download), the host has
    fewer than two GPUs, or Kaggle ends the session before the rounds
    finish with no error from this code in the log.
  - **What follows:** one rerun at the same commit, logged in the ledger.
  - **What does not count:** a slow or wrong result, a failing test, or a
    part reaching its cap.

At the outcome the README row names this the two-GPU form of the 7B row. It
also says the one-GPU form cannot run: 15.2 GB of fp16 weights do not fit a
16 GB T4.

## Addendum (2026-12-23, before the scored session)

Verifier 2's pre-dispatch review found two false sentences above. Nothing
in this addendum changes the scorer, the session script or a band.

- **Page cache (correction).** "The first load of each round read a cold
  page cache" is wrong. Each engine's first load, in round a, read the
  weights cold: vLLM loaded them in 46.1 s in round a and 18.8 s in round
  b, and nanoserve was ready in 216 s, then 144 s. Round b's first load
  (vLLM) was the fastest of the four.
- **The dispatch commit (correction).** The sentences "frozen at the commit
  that adds them" and "runs ... at that commit" name 49c4cd6d. The session
  runs at the head Verifier 2 clears, which adds this addendum and tests
  only.
  - The scorer and the session script there are the same bytes as at
    49c4cd6d. `tests/test_tp7b_vllm.py` pins their sha256.
  - The ledger row and the outcome record the dispatch SHA.
  - The session script's own commit pin is that SHA.
- **A scorer exception means "not called".** A cell whose runs are all at
  0 tok/s, or a cell with no runs, makes the frozen scorer raise instead of
  writing a summary. That reads as "not called", like an invalid round.
- **Checked by hand at the outcome.** The scorer does not read
  `setup.result.json`, and it accepts any `+tp2` nanoserve name and any
  vLLM pool size. The outcome review checks them:
  - the SHA is the dispatch SHA and the tree is clean;
  - vLLM is 0.34.0;
  - the model path holds the pinned revision;
  - there are two GPUs;
  - the nanoserve cell's command has `--tp 2` and the compiled engine, and
    the vLLM cell is `kv576`.
- **Missing from the rehearsal's outcome:**
  - vLLM also captured full CUDA graphs (2 sizes, then 7), alongside the
    11 piecewise sizes.
  - Each engine also disagrees with itself between its two timed runs. Of
    32 prompts, vLLM gave the same text in run 0 and run 1 for 28 (round a)
    and 29 (round b); nanoserve for 31 and 30. The gate's 24 sits below
    both.
- **The budget's margin.**
  - The rehearsal took at most 0.50 session hours (2×T4) by the 5-minute
    polls, and 0.36 by the kernel log.
  - With `SESSION_S` at 1.5, the worst case is 2.0 plus the tens of
    seconds the kernel spends outside `SESSION_S` (boot, the final bundle).
  - By the kernel log, the margin is about 0.14.

## The outcome (2026-12-23)

The scored session ran at the cleared head,
981cf06dc8cb9e1a0c47f98cb4137fd1fcda76b0, and took about 0.55 session hours
(2×T4) by the kernel log (1,965 s). With the rehearsal that makes about 0.91
of the row's 2.0. Its files are in `results/tp7b_vllm/session/`, and
`bench/tp7b_vllm_summary.py` wrote `results/tp7b_vllm/summary.json`. No host
failed, so the rerun clause does not apply.

**The addendum's hand checks all pass.**
- `setup.result.json`:
  - the SHA is the dispatch SHA and the tree is clean;
  - every setup step returned rc 0;
  - vLLM 0.34.0, two Tesla T4s, and the model path holds the pinned
    revision.
- **Tests:** 56 passed.
- **Cells:** in all four rounds the nanoserve cell ran
  `paged_fused_graph_compiled` with `--tp 2` and `--num-blocks 576`, and no
  prefix cache.
- **vLLM:** every cell ran `--tensor-parallel-size 2 --block-size 16
  --num-gpu-blocks-override 576 --no-enable-prefix-caching` on the same
  snapshot. Its log shows the pool overridden from 11,425 blocks to 576.

**The verdict is "straddles the target", which is not a hit.** Round 1
reached the target and the other three fell short of it.

| round | order | nanoserve tok/s (3 runs) | vLLM tok/s (3 runs) | R_k | texts identical | prefix equal |
|---|---|---|---|---|---|---|
| 1 | nanoserve first | 534.0, 525.5, 516.4 | 589.0, 557.7, 560.1 | 0.923 | 27 | 32 |
| 2 | vLLM first | 500.2, 500.4, 512.1 | 586.1, 554.1, 557.8 | 0.891 | 27 | 31 |
| 3 | nanoserve first | 502.9, 499.4, 512.1 | 600.8, 580.0, 550.8 | 0.875 | 27 | 32 |
| 4 | vLLM first | 500.6, 501.5, 513.3 | 602.9, 579.9, 554.4 | 0.872 | 28 | 31 |

- **R_k:** the median is 0.883, and the range is 0.872 to 0.923.
- **By order:** the nanoserve-first rounds average 0.899 and the vLLM-first
  rounds 0.882.
- **Runs:** every run had no error and 8,192 tokens.
- **The gate passes in every round.** Where a prompt shares fewer than 64
  characters (one prompt in rounds 2 and 4), its texts part after 25
  characters.

**The prediction hits 3 of 6 items.**

| # | item | band | result | hit |
|---|---|---|---|---|
| 1 | the verdict | miss | straddles the target | no |
| 2 | median R_k | 0.83 to 0.89 | 0.883 | yes |
| 3 | mean R_k per order | each 0.83 to 0.89 | 0.899 nanoserve first, 0.882 vLLM first | no |
| 4 | the correctness gate | passes in every round | passes (27 to 28 identical, 31 to 32 prefix) | yes |
| 5 | nanoserve's TPOT above vLLM's | every round | 58.6 to 60.9 ms against 53.0 to 54.4 ms | yes |
| 6 | spread over a cell's 3 runs | at most 5% | nanoserve 2.4% to 3.4%; vLLM 5.5% to 8.7% | no |

**What the session shows beyond the score:**
- **vLLM slows within every round.** Its first timed run is the fastest of
  its three: 586.1 to 602.9 tok/s, against 550.8 to 557.7 for the slowest.
  nanoserve's runs stay within 3.4%.
- **Every run in the session was power-capped**, with `sw_power_cap` in
  the throttle reasons and 64.8 to 68.6 W mean power per run on 70 W cards.
  The mean SM clock stayed between 1,108 and 1,162 MHz across vLLM's runs,
  so the clock log does not show why vLLM slows. This session does not show
  the cause.
- **Both engines ran slower than in the rehearsal**, which was a separate
  Kaggle session:
  - vLLM's TPOT p50 was 50.9 to 55.7 ms against 49.5 to 49.9;
  - nanoserve's was 57.7 to 61.4 ms against 57.9 to 59.1;
  - vLLM lost more, so R_k rose from the rehearsal's second-run 0.854 and
    0.861.
- **Round 1 has nanoserve's three fastest runs** (516.4 to 534.0 tok/s).
  Round 1 is the session's first cell. nanoserve's other nine runs are
  499.4 to 513.3.

**For the row:** the two-GPU form of the 7B row is not met on Kaggle's T4s.
- nanoserve serves 0.872 to 0.923 of vLLM's tok/s, with the same KV pool
  and no prefix cache on either side.
- Only one round of four reaches 0.90.
- nanoserve's decode step is the slower one in every round.
- The one-GPU form cannot run on a T4, since 15.2 GB of fp16 weights do not
  fit its 16 GB. On a 24 GB L4, nanoserve already reached 1.01x vLLM on one
  GPU at this model and concurrency, with prefix caching on in both servers.
  That is a different setup from this row.

## Corrections to the outcome (2026-12-23, after Verifier 2's review)

The outcome section above stays as pushed. These notes correct three of
its sentences.

- **Power cap and clocks.** "Every run in the session was power-capped"
  says more than was measured. `bench.compare` samples only GPU 0 (the first
  line of `nvidia-smi`). On GPU 0, the only one sampled:
  - `sw_power_cap` was among the throttle reasons in all 24 runs;
  - mean power was 64.8 to 68.6 W per run;
  - vLLM's mean SM clock was 1,108 to 1,162 MHz.

  GPU 1 was not sampled.
- **Slower than the rehearsal, on average.** "Both engines ran slower than
  in the rehearsal" holds on the means, not run by run.
  - nanoserve's mean TPOT p50 was 60.24 ms against the rehearsal's 58.27
    (+3.4%). Its fastest session run (round 1, run 0: 57.7 ms, 534.0 tok/s)
    beat every rehearsal run.
  - vLLM's mean was 53.67 ms against 49.59 (+8.2%), and all 12 of its
    session runs were slower than all 4 of its rehearsal runs.

  vLLM lost more, so R_k rose.
- **Why one T4 cannot hold the model.** "15.2 GB of fp16 weights do not
  fit its 16 GB" is the wrong arithmetic.
  - The card shows 15,360 MiB (15.0 GiB), and 15.2 GB is 14.2 GiB, so the
    weights alone would fit.
  - What does not fit is the weights plus a KV pool and the CUDA context.
    The 14.2 GiB of weights leave less than 1 GiB of the card. vLLM loaded
    7.16 GiB of weights on each GPU here.

  The same wording appears in "Why, and which form of the row" and in "The
  prediction"; this note covers those too.
