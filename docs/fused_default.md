# The fused attention launch as the default, and short prompts against vLLM

Pre-registration. Everything down to the first dated section below was
pushed before the session it predicts was spawned and is not edited
afterwards; corrections and results are appended under their dates.

## Why

On short prompts against vLLM decoding plain greedy, nanoserve is behind on
the T4. The last measurement (2026-12-08, commit `6ce6717`, Qwen2.5-1.5B,
[summary](../results/plain_t4_summary.json)):

| Concurrency | nanoserve/vLLM tokens/s (vLLM first, nanoserve first)          | Time per token p50, ms | Time to first token p50, ms           |
| ----------- | -------------------------------------------------------------- | ---------------------- | ------------------------------------- |
| 1           | 0.946, 0.965                                                   | 15.33 against 14.59    | 57.9 and 55.5 against 42.6 and 41.6   |
| 8           | 0.883, 0.885                                                   | 17.15 against 15.49    | 133.4 and 136.4 against 74.9 and 80.4 |
| 32          | 0.902 (nanoserve first only; the other order hit its time cap) | 23.34 against 21.40    | 221.8 against 165.5                   |

The roadmap asks for 0.90 at concurrency 8 and 1.00 at concurrency 1 on
this workload, in the configuration the engine starts with. The gap at 8 is
mostly the decode step: 17.15 ms a token against 15.49.

That session ran the engine without the fused attention launch
(`NANOSERVE_FUSED_ATTN`, one Triton launch per layer for rotary, the KV
write and attention, `server/kernels/fused_rope_attention.py`). The launch
has been off unless asked for since 2026-12-04, when its first serving check
was not interleaved and the gain was not claimed. Since then:

- The ablation in [docs/report.md](report.md) ran it interleaved, on the
  same card, model and engine, on shared-prefix prompts: 1.071 times the
  launch-off tokens/s at concurrency 8 and 1.038 at 32, ranges apart and
  the same sign in both blocks ([summary](../results/repro_t4/summary.json)).
  Per row that is 19.05 to 17.80 ms a token at 8 and 28.05 to 27.03 at 32:
  1.26 and 1.03 ms less.
- The attention block alone, captured in a CUDA graph at a 128-token
  context, takes 1.19 ms less per step at batch 8 and 1.32 at batch 32
  ([micro](../results/fused_attn_micro_t4_short.json)). The saving is
  launches, about a dozen small kernels per layer replaced by one, so it
  barely moves with the batch.
- The kernel is bit-exact against the unfused path
  ([kernel checks](../results/fused_attn_correct.json)) and served 32 of 32
  rows token-exact on both graphed engines
  ([serving check](../results/fused_attn_serve_t4.json)).

No T4 run has had the launch on with short prompts. This one does, with the
launch as the default.

## The change

With `NANOSERVE_FUSED_ATTN` unset, the single-device paged fused engines
(`paged_fused`, `paged_fused_cpp`, `paged_fused_graph`,
`paged_fused_graph_compiled`) now turn the per-head kernel on for themselves
when the model is on CUDA and Triton is installed
(`fused_rope_attention.engine_default`). Setting the variable works as
before: `0` turns it off, `1`, `2` or `3` pick a kernel, for every engine
that swaps attention.

Nothing else takes the default:

- `spec_graph` stays unfused. Its virtual rows could read a KV slot before
  the row before them wrote it, so it still refuses the variable when set,
  and its attention swap now takes the fused forward off a model an earlier
  engine left it on.
- The tensor-parallel and two-GPU pipeline engines and the benches that swap
  attention directly (`stepprof`, `spec_check`, `gprefill_check`) follow the
  variable only. No GPU run has checked the launch there.
- Off CUDA nothing changes: on the CPU the forward would run the same math
  by another route, and on MPS the module's own forward runs.

`GET /info` and every `bench.compare` cell now report `fused_attn`, the
flag the model is actually serving with. `scripts/repro_t4.py`'s older parts
that were measured without the launch now set `NANOSERVE_FUSED_ATTN=0`, so
they still run what their results ran.

The public demo on the Mac serves from MPS, where the launch does not run.
It does not pick this commit up until a planned deploy.

## The gate

Exactness is checked on the card, apart from the timing, by
`python -m bench.fused_attn_bench gate`:

- three engines (`paged_fused`, `paged_fused_graph`,
  `paged_fused_graph_compiled`) at max batch 1, 8 and 32, nine cells;
- each cell serves twice the batch in greedy requests of 64, 56, 48 and 40
  tokens by request index, all queued before the worker starts, so the
  second half joins as rows leave at four different steps;
- once with the launch off and once as the engine starts with the variable
  unset;
- a cell passes when every request's tokens match, every request ran its
  full length, the default engine reports flag 1 and the off engine 0, the
  kernel launched in the default arm and not in the off arm.

The gate records no timing. It runs twice: on this pull request's code
before it merges (appended below when it has run), and again as the first
part of the scored session. `tests/test_fused_rope_attention.py` runs on the
card before it each time, and a skipped test fails that part.

In CI, which has no GPU, `tests/test_fused_default.py` runs the same gate on
the tiny model with a CUDA device stood in, through the forward's torch
path, and checks that one wrong token, a default that is not on, or an off
arm that launched each fail it.

## The run

One session, `scripts/t4_fused_default.py` at the commit it pins
(`45d4066e8696`), parts `cuda,fused_gate,short_fd`:

- Host: one Modal T4 container with 4 CPU cores and 16 GB of memory (T4C4),
  free credits under a $0 spend limit. This is the shape the 2026-12-08
  session ran on. If Modal cannot start it within 3 hours of the spawn, or
  the credits run out, a dated addendum here names the fallback (a Kaggle
  T4) before anything is pushed there.
- Qwen2.5-1.5B-Instruct, fp16, `paged_fused_graph_compiled`, vLLM 0.34.0 in
  its own venv decoding plain greedy.
- Short prompts, 128 tokens, concurrency 1, 8 and 32, 3 runs per cell after
  8 warm-up requests.
- Three servers per session: `vllm`; `nanoserve_default`, the engine as it
  starts (prefill-first, the idle-step skip, and now the launch; nothing
  sets `NANOSERVE_FUSED_ATTN`); `nanoserve_default_unfused`, the same with
  `NANOSERVE_FUSED_ATTN=0`.
- Two orders: vLLM, default, launch off; then launch off, default, vLLM. The
  default is in the middle both times.
- No prefix cache and no captured prefill on nanoserve, as on 2026-12-08.

About 70 minutes. Each order is capped at 40 minutes. Scored by
`python -m bench.fused_default_summary`, whose bands are the ones below.

## Prediction

A ratio or difference is given per order; an item is hit only when it holds
in each order.

1. The run is what this section says: one commit with a clean tree, a T4,
   vLLM 0.34.0, every part rc 0, three runs and no failed request in every
   cell, the variable in no environment, `fused_attn` reported as 1 by the
   default server and 0 by the launch-off server in every cell.
2. The kernel tests pass on the card with none skipped, and all nine gate
   cells pass.
3. Tokens/s, default over launch off: 1.04 to 1.11 at concurrency 1, 1.03 to
   1.10 at 8, 1.02 to 1.07 at 32. At 8 the ranges are apart in each order.
4. Tokens/s, launch off over vLLM: 0.93 to 0.98 at 1, 0.87 to 0.92 at 8,
   0.88 to 0.94 at 32.
5. Tokens/s, default over vLLM: 0.98 to 1.07 at 1, 0.91 to 0.98 at 8, 0.91
   to 0.97 at 32.
6. Time per output token p50, default minus launch off: −1.5 to −0.7 ms at
   each concurrency.
7. Time to first token p50 at concurrency 1: the default within 3 ms of
   launch off, and 1.20 to 1.45 times vLLM's.
8. At concurrency 1 the default and launch-off servers return the same text
   for every prompt.
9. The roadmap row for concurrency 8 (0.90) is met in each order. The row
   for time to first token (within 1.10 times vLLM's at concurrency 1) is
   not met.
10. vLLM's tokens/s is within 4% of its 2026-12-08 mean at each concurrency
    and order.

Where the bands come from:

- Item 6 takes the saving per step as 0.7 to 1.5 ms at every batch: around
  the 1.03 to 1.32 ms the ablation and the micro bench measured, wider on
  both sides because neither was at batch 1 or on short prompts.
- Item 3 is that saving over the 2026-12-08 request: 127 steps after a first
  token at 57, 133 and 222 ms, at 15.33, 17.15 and 23.34 ms a step.
- Item 4 is the 2026-12-08 ratios with room on both sides. Prefill-first and
  the idle-step skip became defaults after that session; they move time to
  first token, which is a few percent of a request at most.
- Item 5 is the product of the two, narrowed toward the middle.
- Item 7: the launch runs in decode steps only, and the first token comes
  out of prefill.
- Item 8: the kernel is bit-exact, and at concurrency 1 the batch never
  changes. At 8 and 32 a server's own text varies from run to run with the
  batch each prompt lands in, so no agreement is predicted there; the
  share is reported next to each server's agreement with itself.

No call on the concurrency 1 row (1.00). Item 5's band straddles it. Its
middle is above 1.00, so met is the likelier outcome, but the saving has
never been measured at batch 1.

Not predicted, reported: time to first token at 8 and 32, which
prefill-first and the idle-step skip should have moved since 2026-12-08;
the card's clock and power during each arm.

## What follows

Written before the run:

- If item 2 fails in the scored session, the default goes back to off in
  the pull request that reports it, whatever the timings say.
- If at some concurrency the default is slower than launch off with the
  ranges apart in each order, the same.
- Otherwise the default stays. A gain is claimed at a concurrency only where
  the default is faster with the ranges apart in each order.
- A roadmap row is called met only when it is met in each order by the
  default server: 0.90 at concurrency 8, 1.00 at concurrency 1, time to
  first token within 1.10 times vLLM's at concurrency 1. The README's short
  prompt rows then move to this session's figures.
- A failed or capped part is reported as such. One rerun of the whole
  session is allowed if a part fails for a reason outside the code (the
  host, the network, a cap); both runs are then reported.

## Limits

- One card, one model, one session. The 1.5B shape on a T4 is where launch
  count matters most; nothing here says what the default is worth at 7B.
- The comparison is against vLLM 0.34.0's defaults with plain greedy
  decoding. Neither server is tuned for the other's strengths.
- The gate covers three engines at three batch sizes on short prompts with
  no prefix cache. `paged_fused_cpp` takes the default and is not in it; it
  differs from `paged_fused` in its block allocator only.
- The default is on only where a GPU run has checked the launch. The other
  engines stay opt-in until one has.

## 2026-12-14: the gate's first run before the merge, and the pin moves

Written after the pre-merge gate ran and before the scored session was
spawned. No timing has been taken.

The gate ran on this pull request's code at `45d4066e8696` on a Modal T4C4
(spawned 02:40:13Z, `scripts/t4_fused_default.py` with
`NANOSERVE_FD_MODE=gate`;
[files](../results/fused_default/gate_pr/run1/fused_gate.json)). Every
request in all nine cells came back token for token and at full length (2,
16 and 64 requests per engine), with flag 0 reported by the launch-off
engine and 1 by the default. Both parts still ended rc 1, for two reasons
that are not in the tokens:

1. Six cells failed "the kernel launched in the default arm": both graphed
   engines counted 0 launches. The gate started its count after the engine
   was built. `paged_fused_graph` and `paged_fused_graph_compiled` record
   their decode step into CUDA graphs in the constructor, and a replay runs
   the recorded launch without passing the Python counter, so the count
   could only read 0 there. `paged_fused`, which launches from Python at
   every step, counted 3,304, 3,332 and 3,556. CI could not see this: off
   the GPU the graphed engines run the plain step.
2. 41 of the 42 kernel tests passed. The one that failed is flag 3's
   (`test_tensor_core_serving_warms_and_compiles_fp16_dots`): it expects
   the grouped tensor-core kernel to compile fp16 dots and found fp32. The
   same file fails the same way at main (`c21bff7`) on a T4, where this
   pull request's change is absent
   ([run](../results/fused_default/gate_pr/main_t4/result.json), spawned
   02:50:50Z). Triton 3.9.0 lowers a dot to tensor cores from compute
   capability 8.0 up; below it (a T4 is 7.5) the dot falls back to FMA and
   its operands are promoted to the fp32 result
   (`lib/Dialect/TritonGPU/Transforms/AccelerateMatmul.cpp`). The test had
   only run on an L4. The default is flag 1, the per-head kernel, which has
   no dot.

What changed before the scored session, in two commits after
`45d4066e8696`:

- `bench.fused_attn_bench gate` starts its count before the engine is
  built, so a launch recorded into a graph counts.
  `warm_fused_kernels`' own four launches are compiles, not a forward of
  the model; they are counted apart (`WARM_CALLS`) and left out, so a
  default arm that only compiled the kernel still fails. The off arm fails
  on any launch, a warm-up included. Each cell now also reports the
  launches made while the engine was built.
- Flag 3's test states what each card compiles: fp16 dots from compute
  capability 8.0 up, fp32 below. A new test on the card checks the warm-up
  counts its own launches. DESIGN.md says flag 3 is not a tensor-core
  kernel on a T4.
- No engine runs anything different: the only change under `server/` is
  the warm-up counter.

The pin moves to `d5e5d8a2d8f7`. The scored session runs
`scripts/t4_fused_default.py` at that commit. The ten items, their bands
and the rule under "What follows" stand as written; item 2 is read against
the gate and the test file at the new pin.

This is a change to the gate's pass condition and to one test, made after
seeing a run. What the run showed is in the files above; the tokens matched
in every cell before either change.

The gate's second run, at the new pin, is appended below when it has run.

## 2026-12-14: the gate's second run, at the new pin

Still before the scored session; no timing has been taken.

The gate ran again on a Modal T4C4 at `d5e5d8a2d8f7` (spawned 04:28:06Z,
the same wrapper in gate mode;
[files](../results/fused_default/gate_pr/run2/fused_gate.json)). Both
parts ended rc 0:

- All 43 kernel tests passed, none skipped.
- All nine cells passed. Every request came back token for token and at
  full length, the launch-off engine reported flag 0 and launched nothing,
  and the default reported flag 1.
- `paged_fused` ran the launch from Python 3,304, 3,332 and 3,556 times at
  max batch 1, 8 and 32, none of them while the engine was built.
- Both graphed engines ran it 84, 336 and 504 times, all while the engine
  was built and none after: three forwards of the 28 layers for each of the
  1, 4 and 6 batch sizes they record a graph for. Every decode step they
  served was a replay.
- The warm-up launched 4 times in each default arm and is in none of those
  counts.

This is the exactness check the pull request merges on. The scored session
runs the same two parts first, and item 2 is read from that run.

## 2026-12-14: the verifier's first read, and the pin moves again

Still before the scored session; no timing has been taken.

An independent read of the first push found three things in the code. All
three are changed in the two commits after `d5e5d8a2d8f7`:

1. A pipeline-sharded model took the default. `engine_default` refused a
   tensor-parallel runner but not `ModelRunner(device="pipeline")`, which
   spreads the layers over every card and which the paged fused engines
   accept. That contradicted "Nothing else takes the default" above. It
   now refuses a runner with `pipeline` set. It also refuses a runner with
   LoRA adapters loaded: the forward would apply them, but no GPU run has
   served that pair. Both still follow the variable when it is set.
2. Merging the decode projections (`merge_proj`, `NANOSERVE_MERGE_PROJ=1`)
   leaves a module whose forward something else owns, and the engine
   installs the launch's forward first. So with the launch on, merging
   covers gate/up only and q/k/v stay apart. That was already so with the
   variable at 1; the default now makes it the case for anyone who only
   asks for merging on CUDA. `decode_gemm.apply` now says so in a note, and
   `NANOSERVE_FUSED_ATTN=0` gives the whole merge back. Which of the two is
   faster together has not been measured.
3. Taking the launch's forward off now leaves any other instance-level
   forward on an attention module alone. A test holds that.

The variable set to anything counts as set, the empty string included:
only `1`, `2` and `3` turn the launch on, and no engine default applies.

### Older session scripts

A session script that runs at the current checkout, builds one of the four
engines on CUDA and never sets the variable would, rerun at a commit with
this change, run with the launch on. Its committed results ran with it off.

- Scripts that pin their commit run the code of that commit and need
  nothing: `scripts/t4_vllm_plain.py` (`results/plain_t4_*`),
  `scripts/colab_ttft.py`, `scripts/one_gpu_7b.py` and the seven
  `scripts/l4_*.py`.
- `scripts/repro_t4.py`: its older parts set the variable to 0, as said
  under "The change".
- Three scripts had neither a pin nor the variable. Each now sets
  `NANOSERVE_FUSED_ATTN=0` unless the caller set it:
  - `scripts/kaggle_vllm_compare.py`, whose served phases produced
    `results/compare_t4_vllm_first*.json`,
    `compare_t4_nanoserve_first*.json`, `compare_t4_tp*.json`,
    `compare_t4_fuse_*`, `fusedpc_t4_short_*`, `gprefill_t4_*`,
    `beat_screen_t4_*`, `beat_graph_t4_*` and `loopprof_t4/`. In its
    tensor-parallel phase the one-GPU server would have taken the default
    and the two-GPU one not.
  - `scripts/kaggle_gemv.py`, whose `bench.gemv_check` builds the graphed
    engine with merging on and off: `results/gemv_check_t4.json`,
    `gemv_check_t4_gemv_small.json` and `gemv_check_t4_v1.json`. This is
    the one published result that uses merging on CUDA.
  - `scripts/gpu_run.py`. Its result files carry no commit; by the names
    the script writes, they are `results/repeat.json`, `match.json`,
    `sweep_0.5B.json`, `sweep_1.5B.json`, `sweep_3B.json`,
    `scale_serve.json`, `storm.json`, `storm_cpp.json`,
    `latency_graph.json`, `latency.json` and `summary.txt`.
- The other scripts swap attention directly, serve `spec_graph` only, run
  on a pipeline runner or are vLLM's, and follow the variable as before.

### Which gate run covers which commit

- Run 1 ran `45d4066e8696`, the first pin.
- Run 2 ran `d5e5d8a2d8f7`, the second. From the first pin to it nothing
  an engine runs changed.
- The pin moves again, to `fed90fd8bb57`. From `d5e5d8a2d8f7` to it the
  changes under `server/` are `engine_default`'s two refusals and
  `decode_gemm`'s note. Neither is on the path of a gate cell: one model on
  one card, no adapters, no merging. The three scripts above are the only
  other code that changed.
- Run 3 runs `fed90fd8bb57` and is appended below when it has run. The
  scored session runs `scripts/t4_fused_default.py` at that commit.

The ten items, their bands and the rule under "What follows" still stand
as written.

## 2026-12-14: the gate's third run, at the third pin

Still before the scored session; no timing has been taken.

The gate ran on a Modal T4C4 at `fed90fd8bb57` (spawned 10:07:45Z, the same
wrapper in gate mode;
[files](../results/fused_default/gate_pr/run3/fused_gate.json)). Both
parts ended rc 0, with the same counts as the second run:

- All 43 kernel tests passed, none skipped.
- All nine cells passed, every request token for token and at full length,
  flag 0 and no launch with the launch off, flag 1 by default.
- `paged_fused` ran the launch 3,304, 3,332 and 3,556 times from Python.
  Both graphed engines ran it 84, 336 and 504 times, all while the engine
  was built. The warm-up launched 4 times in each default arm.

This run is on the commit the scored session runs.

## 2026-12-14: the outcome

The scored session ran once, on a Modal T4C4 at `fed90fd8bb57` (spawned
12:56:33Z; the wrapper as it is on main at `bbe1eb9`, unmodified; GPU
`Tesla T4, 15360 MiB, 620.70.10`, vLLM `0.34.0`, clean tree). Every part
ended rc 0 and neither order reached its cap: the parts took 42.3 minutes
after a 1.4 minute setup. No rerun was taken.
[Files](../results/fused_default/session/done.result.json),
[summary](../results/fused_default/summary.md),
[vLLM first](../results/fused_default/session/short_fd_vllm_first.md),
[nanoserve first](../results/fused_default/session/short_fd_nanoserve_first.md).
The summary is `python -m bench.fused_default_summary` as it was at the
pin.

**The default stays, and six of the ten items hit.** The gate passed in the
session, and at no concurrency was the default slower than launch off. The
four misses are items 3, 5, 6 and 7: the launch saved far less at
concurrency 1 than predicted, and time to first token came out further
from vLLM's than predicted.

Tokens/s, mean of 3 runs, vLLM first then nanoserve first:

| Concurrency | vLLM | default | launch off | default / off | default / vLLM | off / vLLM |
|---|---|---|---|---|---|---|
| 1 | 68.2, 68.2 | 66.2, 66.3 | 65.4, 65.4 | 1.013, 1.014 | 0.971, 0.973 | 0.959, 0.959 |
| 8 | 506.1, 504.7 | 490.6, 491.7 | 452.8, 453.5 | 1.083, 1.084 | 0.969, 0.974 | 0.895, 0.899 |
| 32 | 1,442.3, 1,443.0 | 1,389.0, 1,374.1 | 1,309.5, 1,312.2 | 1.061, 1.047 | 0.963, 0.952 | 0.908, 0.909 |

In all six cells the default's runs are apart from launch off's and from
vLLM's: faster than launch off, slower than vLLM.

### Item by item

1. Hit. One commit, clean, on a T4 with vLLM 0.34.0; every part rc 0; three
   runs and no failed request for each server in each of the six cells; the
   variable in no environment; `fused_attn` reported as 1 by the default
   server and 0 by the launch-off server in every cell.
2. Hit in the session, and not as first pre-registered. In the session all
   43 kernel tests passed with none skipped and all nine gate cells passed,
   with the third run's counts. At the first pin (`45d4066e8696`) this item
   failed: 41 of 42 kernel tests passed and six of nine gate cells failed.
   It held only after the gate's launch count and one test were changed on
   seeing that run, and the pin moved twice, to `d5e5d8a2d8f7` and then to
   `fed90fd8bb57`, before the session ran. The tokens matched in every cell
   of every run, the first included. Both graphed engines again counted 84,
   336 and 504 launches, all while the engine was built and none after.
   That a replay executes the recorded launch is inference, from the tokens
   and from the timings below; no file counts a launch inside a replay.
3. Miss. Default over launch off was 1.013 and 1.014 at concurrency 1,
   below the band (1.04 to 1.11). It was in band at 8 (1.083 and 1.084,
   ranges apart in each order) and at 32 (1.061 and 1.047).
4. Hit. Launch off over vLLM: 0.959 and 0.959 at 1, 0.895 and 0.899 at 8,
   0.908 and 0.909 at 32.
5. Miss. Default over vLLM was 0.971 and 0.973 at concurrency 1, below the
   band (0.98 to 1.07). In band at 8 (0.969 and 0.974) and at 32 (0.963 and
   0.952).
6. Miss. Time per output token p50, default minus launch off: −0.19 and
   −0.19 ms at concurrency 1, against −1.5 to −0.7. In band at 8 (−1.34 and
   −1.35) and at 32 (−1.46 and −1.38).
7. Miss. At concurrency 1 the default's time to first token p50 was within
   3 ms of launch off (0.6 ms above it and 0.1 ms below: 40.2 against 39.6,
   39.0 against 39.1). It was 1.48 and 1.50 times vLLM's (27.1 and 26.1
   ms), above the band (1.20 to 1.45).
8. Hit. At concurrency 1 the default and launch-off servers returned the
   same text for 8 of 8 prompts in each order.
9. Hit. The concurrency 8 row is met in each order (0.969 and 0.974 against
   0.90). The time to first token row is not (1.48 and 1.50 against 1.10).
10. Hit. vLLM's tokens/s over its 2026-12-08 mean: 1.013 and 1.034 at 1,
    1.013 and 1.015 at 8, 1.017 and 1.021 at 32.

### What follows, by the rule

- The default stays: item 2 held in the scored session and the default was
  slower than launch off nowhere.
- A gain is claimed at all three concurrencies, each with the ranges apart
  in each order: 1.3% and 1.4% at 1, 8.3% and 8.4% at 8, 6.1% and 4.7% at
  32.
- The roadmap row for concurrency 8 (0.90 of vLLM) is met, at 0.969 and
  0.974. With the launch off it is not, at 0.895 and 0.899: the launch is
  what meets it.
- The row for concurrency 1 (1.00) is not met: 0.971 and 0.973, vLLM ahead
  with the ranges apart in each order. The prediction made no call here and
  said met was the likelier outcome; it was not.
- The time to first token row (within 1.10 times vLLM's at concurrency 1)
  is not met: 1.48 and 1.50.
- The README's short prompt rows move to this session's figures.

### What the prediction got wrong

- **The saving at batch 1.** Items 3, 5 and 6 miss at concurrency 1 only,
  and for one reason: the launch saved 0.19 ms a token there, where the
  band took 0.7 to 1.5 ms at every batch. The prediction said the saving
  had never been measured at batch 1 and still gave it the band of batch 8
  and 32. At 8 and 32 it saved 1.34 to 1.46 ms, inside the band. No step
  profile was taken at batch 1, so these files do not say where the rest of
  the predicted saving went.
- **Time to first token against vLLM.** The band for the ratio came from
  2026-12-08, when it was 1.36 and 1.34. Here both servers' first token
  came sooner, by about the same number of milliseconds: nanoserve's fell
  from 57.9 and 55.5 ms to 40.2 and 39.0, vLLM's from 42.6 and 41.6 to 27.1
  and 26.1. The gap went from 15.2 and 13.9 ms to 13.1 and 12.9, and the
  ratio rose because vLLM's own figure fell. vLLM's version did not change
  between the sessions. The driver did (`620.70.06` then, `620.70.10`
  now), and the container reported 20 CPUs here and 4 on 2026-12-08;
  whether either is the cause is not measured.

### Reported, not predicted

- Time to first token p50 at 8: 80.9 and 79.8 ms for the default, 82.8 and
  81.1 with the launch off, 49.9 and 54.1 for vLLM. At 32: 159.6 and 176.2,
  161.7 and 159.6, 112.8 and 126.4. On 2026-12-08 nanoserve's was 133.4 and
  136.4 ms at 8, and vLLM's 74.9 and 80.4. Both fell, so the fall is not
  all prefill-first and the idle-step skip.
- At concurrency 32 with nanoserve first, the default's first run was slow:
  1,344.3 tokens/s with a time to first token of 209.4 ms, against 1,389.6
  and 1,388.4 in its other two runs. That is the 3.3% spread in that cell
  and the reason its ratios are lower than the other order's. Its slowest
  run is still above launch off's fastest (1,315.2).
- The card was at its power cap in every run of every arm (`sw_power_cap`
  in 3 of 3 runs for each server in each cell). The mean clock per arm was
  1,096 to 1,330 MHz against the card's 1,590, at 65.6 to 68.4 W and at
  most 40.0 °C. In every cell the launch-off arm ran at the highest mean
  clock and vLLM at the lowest, so the clock did not favour the default
  over launch off.
- At 8 and 32 no server repeats its own text on every prompt (23 to 30 of
  32 prompts the same across a server's own runs), as expected; the default
  and launch off agree on 25 and 27 of 32 at 8 and on 22 and 22 at 32.

### Limits of this outcome

- One session on one card, three runs per cell. The noise basis is each
  cell's spread across its runs: at most 0.43% except the one cell above.
- The card was power-capped throughout. Nothing here says how the three
  servers compare with power headroom.
- Time to first token is not comparable with 2026-12-08: both servers'
  moved together and the container's CPU count differed.
- The gain is for `paged_fused_graph_compiled` on short prompts at the 1.5B
  shape. `paged_fused_cpp` takes the default and is still in no gate.
- At concurrency 1 the engine is 0.35 and 0.33 ms a token behind vLLM with
  the launch on (14.87 and 14.86 ms against 14.52 and 14.53), and 0.54 and
  0.52 with it off.

## 2026-12-14: a correction to the outcome, the CPU counts

Written after the outcome merged (`74897bc`). No figure, verdict or row
changes.

The outcome says the container "reported 20 CPUs here and 4 on
2026-12-08", and its limits say "the container's CPU count differed". The
two numbers are different measures, and they do not show a different
container:

- The 4 is the `nproc` command, which `scripts/t4_vllm_plain.py` ran on
  2026-12-08.
- The 20 is `os.cpu_count()`, which `scripts/repro_t4.py` records in its
  setup file. This session did not run `nproc`.
- By one measure, the `cores` field `bench.compare` writes
  (`os.cpu_count()`), both sessions report 20, in all six compare files of
  2026-12-08 and in both of this session's.
- Both sessions were asked of Modal as the same shape, 4 CPU cores and 16
  GB (T4C4). The 2026-12-08 session file names it. This session's request
  is in the spawn tool and the GPU ledger, both outside this repository, so
  no file here records it.

What the files do show as different between the two sessions: the host's
memory (211.9 GB then, 335.9 GB now) and the driver (`620.70.06`,
`620.70.10`). They ran on different machines.

Item 1 stays a hit. Its list is the commit, the card, vLLM's version, the
return codes, the runs and the flags; the host's shape is not in it. The
run section names 4 CPU cores and 16 GB, and no file of this session
records how many cores the container was limited to.

The CPU count is withdrawn as something the files point at. Why both
servers' first token came sooner than on 2026-12-08 is still not measured.

## 2026-12-14: two labels in the correction, and what is recorded now

Written after the correction merged (`181ae37`). No figure, verdict or row
changes.

- "The 2026-12-08 session file names it" is true of the shape's name and
  its CPUs only. That file says "4 CPUs (T4C4)"; the 16 GB is in this
  doc's run section, not in that file.
- "They ran on different machines" is inference, from the host memory and
  the driver differing. No file records a machine.
- From this date `scripts/repro_t4.py` records what the `nproc` command
  prints (`nproc_cmd`) next to `os.cpu_count()` (`nproc`), so a later
  session can be set beside either earlier one by the same measure.
