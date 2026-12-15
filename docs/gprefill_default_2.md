# The captured prefill as the default: the second prediction, with a new gate

Pre-registration. Everything down to the first dated section below was
pushed before the session it predicts was spawned and is not edited
afterwards; corrections and results are appended under their dates.

## Why a second one: the gate was changed after it failed

The first prediction ([gprefill_default.md](gprefill_default.md)) made the
captured prefill the graphed engines' default and gated it token for token
against the eager path, the variable at 0. That gate failed on the pull
request's head: 1 of 6 cells exact
([premerge_gate](../results/gprefill_default/premerge_gate/)). Its scored
session never ran.

A diagnostic, planned and pushed before it ran (same doc, dated
sections), then asked whether the capture or the reference was wrong.
Its first run read each margin one token late (a recorder bug, recorded
there). Its second run
([diag_run2](../results/gprefill_default/diag_run2/)) gave the reading
written in advance as number 4:

- The capture is exact against the same padded forward run eagerly with
  no graph (`NANOSERVE_GRAPH_PREFILL=padded`): the same tokens in all six
  cells, the same admissions, the same logits.
- The rows that differ from the eager path differ because of the padding:
  9 rows in five cells, at fp16 near ties (eager's top-two margin 0 to 2
  units in the last place of its top logit, 4 of them exact ties).

So this is a new gate, chosen after the first one failed, and recorded as
such. It checks the capture against the forward it replays, and it
reports the drift that padding brings without gating it. The timing
prediction is the first one's, unchanged; one item changes because the
diagnostic showed it could not hold.

## What the default is not

The default is not token-identical to the eager path. A prompt batch is
padded to a length bucket (and a batch bucket) before the prefill. The
padded GEMMs and attention add the same numbers in a different order, so
some fp16 logits round differently. Where two candidate tokens are within
a unit or two of each other, greedy decoding can take the other one, and
the rest of that row follows from it. This happens at max batch 1 too:
one 18-token prompt padded to 24 took the other token at step 72.
So it holds at every concurrency. With `NANOSERVE_GRAPH_PREFILL=0` the
engine pads to the batch's longest prompt, as before.

How far it goes, from the diagnostic's second run: 9 of 164 rows took
another token than the unpadded eager path, each at a margin of 0 to 2
units in the last place of eager's top logit (4 of them exact ties in
fp16), against the 8-ulp threshold stated before the run. The default is
deterministic, and token-exact against the same padded forward run
eagerly in all six cells.

## The change

As in the first prediction: with `NANOSERVE_GRAPH_PREFILL` unset,
`paged_fused_graph` and `paged_fused_graph_compiled` capture the batched
prefill (`GraphPagedEngine` passes `graph_prefill_default=True`); `0` turns
it off; `1` turns it on for any state that can capture; `padded` is the
diagnostic. `spec_graph`, tensor parallel, LoRA, the two-GPU pipeline and
every engine off CUDA never build it.

It applies to every model these two engines serve, including the 7B
scripts. The gate and this prediction cover Qwen2.5-1.5B-Instruct on a
T4 only.

## The gate

`python -m bench.gprefill_diag --gate --max-tokens 128` (part `gp_gate2`):
the first gate's six cells (two engines at max batch 1, 8 and 32, twice
the batch in greedy short-prompt requests of 128, 112, 96 and 80 tokens,
queued before the worker starts), four builds each: eager, eager again,
captured (the variable unset), and padded.

A cell passes when all of these hold:

- captured and padded give the same tokens for every request, and admit
  the same batches;
- eager and its repeat give the same tokens;
- every build ran every request to its full length, and every recorded
  step's sampled token is the token emitted at that index;
- eager builds no bucketed prefill, captured builds a CUDA-graph one,
  padded builds the eager one, and both of those replayed it.

The gate passes when all six cells pass and the variable was unset at the
start. It exits 1 otherwise. Rows that differ from the eager path are
reported with eager's top-two margin and the logit difference before
them, not gated.

It runs on this pull request's head before it merges (appended below),
and again as the first part of the scored session.

## The run

As in the first prediction: one session, `scripts/t4_gprefill_default.py`
at the commit it pins, parts `gp_gate2,short_gp`, on a Modal T4C4 on free
credits; Qwen2.5-1.5B-Instruct fp16, `paged_fused_graph_compiled`, vLLM
0.34.0; short prompts, 128 tokens, concurrency 1, 8 and 32, 3 runs per cell
after 8 warm-up requests; three servers (`vllm`, `nanoserve_default`,
`nanoserve_default_eager`) in two orders, vLLM first and then eager first,
the default in the middle both times; no prefix cache. About 70 minutes,
each order capped at 40.

Scored by `python -m bench.gprefill_default2_summary` with `--ref` set to
the wrapper's pin.

## Prediction

An item is hit only when it holds in each order.

1. The run is what this doc says: the pinned commit with a clean tree;
   setup and both compare parts rc 0 and complete; vLLM 0.34.0 on a T4;
   three runs and no failed request in every cell; neither
   `NANOSERVE_GRAPH_PREFILL` nor `NANOSERVE_FUSED_ATTN` in the servers'
   environment; the default server reporting captured buckets and the
   eager server none in every cell; both serving the fused launch.
2. The gate passes: all six cells, rc 0.
3. Time to first token p50 at concurrency 1, default minus eager: −16 to
   −10 ms.
4. Time to first token p50 at concurrency 1, default over vLLM: 0.92 to
   1.08.
5. Time to first token p50 at concurrency 8, default minus eager: −30 to
   −5 ms.
6. Time per output token p50, default minus eager: −0.3 to +0.3 ms at
   concurrency 1, −0.6 to +0.2 ms at 8 and at 32.
7. Tokens/s, default over eager: 1.000 to 1.015 at concurrency 1, 0.995 to
   1.030 at 8, 0.990 to 1.030 at 32.
8. In the gate, every row that differs from the eager path differs where
   eager's top-two margin is at most 8 fp16 ulps of its top logit.
9. The roadmap row for time to first token (within 1.10 times vLLM's at
   concurrency 1) is met in each order, and so is the row for concurrency 8
   (0.90 of vLLM's tokens/s). The row for concurrency 1 (1.00) is not met.
10. vLLM's tokens/s is within 4% of its mean in the 2026-12-14 session at
    each concurrency and order.

Items 3 to 7, 9 and 10 are the first prediction's, with the same bands and
the same reasons ([gprefill_default.md](gprefill_default.md#prediction)).
Item 8 replaces its item 8, which said the default and eager servers
would return the same text for every prompt at concurrency 1. The
diagnostic showed a flip at max batch 1, so that could not be predicted to
hold. The same comparison is reported instead, not predicted. Item 8's
threshold is the diagnostic's, set before either of its runs.

Not predicted, reported: whether default and eager return the same text at
each concurrency; time to first token at concurrency 32; the servers'
startup time; the card's clock and power during each arm.

## What follows

Written before the run:

- If the gate fails in the scored session, the default goes back to off
  in the pull request that reports it, whatever the timings say.
- If the default's time to first token p50 at concurrency 1 is higher than
  eager's in each order, the same.
- If at some concurrency the default is slower than eager in tokens/s with
  the ranges apart in each order, the same.
- Otherwise the default stays. A gain is claimed only where it holds in
  each order.
- A roadmap row is called met only when it is met in each order by the
  default server. The README's short-prompt rows then move to this
  session's figures. Any time to first token gain the README states says
  it was measured with this default, the padded and captured prefill,
  and points to the note that its output is not token-identical to the
  eager path; it is not a claim of identical output to the old path.
- A failed or capped part is reported as such. One rerun of the whole
  session is allowed if a part fails for a reason outside the code (the
  host, the network, a cap); both runs are then reported.

## Limits

- One card, one model, one session. Short prompts only: the shared-prefix
  workload's prompts are longer than the 192-token cap and still prefill
  eagerly.
- The gate shows the capture replays its forward exactly; it does not
  show the padded forward is as good as the unpadded one. The flips it
  reports are at near ties, but they change the text that follows.
- The comparison is against vLLM 0.34.0's defaults with plain greedy
  decoding.

## 2026-12-14: the gate passed on this pull request's head

At `202dae4` (pushed before the spawn) on a Modal T4C4, spawned 21:33:56Z,
free credits: 1.4 minutes of setup and 4.1 of gate, rc 0. Files:
[premerge_gate2](../results/gprefill_default/premerge_gate2/).

All six cells passed every check: captured equals padded eager token for
token with the same admissions, eager repeats, every request ran its full
length, every record lines up with its token, and each build has the
prefill it should and replayed it. Reported, not gated: the same 9 rows
as in the diagnostic's second run differ from the eager path, at the same
steps, at 0 to 2 ulps of eager's top logit.

No timing was recorded. The scored session runs after this pull request
merges, at the wrapper's pin.

## 2026-12-14: two corrections (the verifier's read of `6fe3959`)

- "The change" says `spec_graph` never builds the capture. It builds a
  graphed state of its own with no default (`server/spec_graph.py`), so it
  stays opt-in: unset or `0` it does not capture, `=1` it does, as the
  first doc and the kernel's docstring say. Tensor parallel, LoRA, the
  two-GPU pipeline and engines off CUDA never build it.
- "Why a second one" says captured and padded gave "the same logits". No
  file compares their logits with each other. What the diagnostic's second
  run shows is the same tokens in all six cells, the same admissions, the
  same max logit difference from eager in every cell, and the same top two
  logits at each of the 9 flips.

And a note on scope: `scripts/kaggle_vllm_compare.py` runs whatever
commit it is given (`NANOSERVE_SHA`); given main after this merges, it
measures with the new default. `scripts/t4_vllm_plain.py` pins a commit
from before it (`6ce6717`).

## 2026-12-14: the outcome

The session ran at main `47fecd1`. Its wrapper was unmodified and checked
out its pin `8852c74` with a clean tree, on a Modal T4C4 on free credits,
spawned 22:41:12Z. Setup took 1.7 minutes and the parts 46.9 minutes,
every part rc 0. Files are in [session](../results/gprefill_default/session/),
scored by `python -m bench.gprefill_default2_summary
results/gprefill_default/session --ref 8852c74a0920` into
[summary.json](../results/gprefill_default/summary.json).

**The gate passed** in the session, before the timed parts: all six cells,
rc 0. The 9 rows that differ from the eager path are the same rows, at the
same steps and margins (0 to 2 ulps), as in the pre-merge gate and the
diagnostic's second run.

**The card ran hot.** Every arm in this session reached 79 to 84 °C. In
the 2026-12-14 reference session every arm stayed under 40 °C. At
concurrency 1 the mean loaded SM clock was 530 to 598 MHz, against 1,115
to 1,173 then. vLLM served 0.69 and 0.73 of its reference tokens per
second at concurrency 1, 0.94 at 8 and 0.90 at 32, so item 10 missed by
far. Within the session, vLLM's arms ran at a lower mean loaded clock than
the default's in every cell and order (by 2% to 12%). Every ratio to vLLM
below therefore favours nanoserve by some amount this session cannot
separate out.

| item | prediction | vLLM first | eager first | hit |
| --- | --- | --- | --- | --- |
| 1 | the run as written | yes | yes | yes |
| 2 | the gate passes | yes | yes | yes |
| 3 | TTFT p50 c1, default − eager: −16 to −10 ms | −19.2 | −18.5 | no |
| 4 | TTFT p50 c1, default / vLLM: 0.92 to 1.08 | 0.833 | 0.831 | no |
| 5 | TTFT p50 c8, default − eager: −30 to −5 ms | −38.5 | −37.1 | no |
| 6 | TPOT p50, default − eager (c1 / c8 / c32) | +0.97 / +0.04 / −0.15 | −0.60 / +0.02 / −0.19 | no (c1) |
| 7 | tok/s, default / eager (c1 / c8 / c32) | 0.975 / 1.014 / 1.029 | 1.024 / 1.013 / 1.029 | no (c1) |
| 8 | every flip at most 8 ulps | 0 to 2 | 0 to 2 | yes |
| 9 | TTFT and c8 rows met, c1 row not | met, met, not | met, met, not | yes |
| 10 | vLLM within 4% of its reference tok/s | 0.73 / 0.94 / 0.90 | 0.69 / 0.94 / 0.90 | no |

Four of ten. Read in words:

- The first-token gain is larger than predicted, in both orders, at both
  concurrencies: 18.5 to 19.2 ms at 1 and 37.1 to 38.5 ms at 8, against
  bands that ended at 16 and 30. The eager prefill it replaces is host-
  and launch-bound, and it ran slower on this card (52 ms at concurrency
  1, against the reference default's 39 to 40), so the gain may be smaller
  on a card at its usual clock. This session cannot say.
- At concurrency 1 the per-token time and tokens per second, default
  against eager, disagree in sign between the orders (+0.97 and −0.60 ms;
  0.975 and 1.024), outside both bands. At 8 and 32 they are inside, and
  tokens per second is 1.3% to 1.4% higher at 8 and 2.9% higher at 32 in
  both orders.
- Against vLLM, the default's first token at concurrency 1 comes at 0.83
  times vLLM's in both orders (32.9 and 33.1 ms against 39.5 and 39.8).
  That meets the roadmap's 1.10 by the rule written before the run. At
  concurrency 8 it is 1.08 in both orders. Tokens per second at 8 is 0.98
  of vLLM's in both orders, so the 0.90 row holds. At 1 the ratio is 0.999
  and 1.066, so the parity row is not met. Each of these is measured
  against a vLLM that ran slower than usual and at a lower clock than the
  default.
- Default against eager text, reported and not predicted: 7 of 8 prompts
  the same at concurrency 1 in each order, 26 and 27 of 32 at 8, and 23 and
  25 of 32 at 32.

**The decision**, by the rule written before the run: the default stays.
The gate passed. The default's first token at concurrency 1 is earlier
than eager's in each order, and no concurrency is slower with the ranges
apart in each order.

**The roadmap row.** The rule says a row is called met when the default
meets it in each order, and it did. But the session's own check on the
card (item 10) failed. The vLLM arms also ran at a lower clock than the
default's. So the README states this session's first-token ratio with
both facts beside it. It does not mark the row met against the 12-14
figures. A repeat session on a card at its usual clock is the check that
would settle it.

## 2026-12-14: corrections to the outcome (the verifier's read of `d656093`)

- **Default against eager, tokens per second.** "1.3% to 1.4% higher at
  8 and 2.9% higher at 32" leaves out two facts. First, the ranges are
  apart in only one order at each: eager first at 8, vLLM first at 32.
  Second, the clocks differed between these arms as well. At 32 the
  default's mean loaded clock was 2.9% and 3.4% above eager's, about the
  size of the gain, so the 32 figure is not called a gain. At 8 eager's
  clock was 7.8% and 8.5% above the default's, so that gain came against
  the clock. At 1 eager's was 4.4% above in one order and 3.0% below in
  the other.
- **"About half the 12-14 session's clock"** holds at concurrency 1, at
  0.48 to 0.51 of it. At 8 and 32 it was 0.71 to 0.79.
- **"Every ratio to vLLM below therefore favours nanoserve"** is an
  inference, and too strong. On 12-14 vLLM's clock was also below the
  default's, by 0.3% to 3.1%. At the power cap (`sw_power_cap`, the only
  throttle reason in both sessions) the clock partly follows each
  server's own load. So the ratios here may favour nanoserve, by an amount
  this session cannot separate out.
- **The direct evidence on the first-token row.** vLLM's first token at
  concurrency 1 was 39.5 and 39.8 ms here, against 27.1 and 26.1 ms on
  12-14: 1.46 and 1.53 times slower. The same nanoserve configuration
  with the eager prefill went from 40.2 and 39.0 ms to 52.0 and 51.6 ms,
  1.29 and 1.32 times. So vLLM slowed more than nanoserve did. Against
  vLLM's 12-14 first token, the default's 32.9 and 33.1 ms would be 1.21
  and 1.27 times, over the 1.10. How far the 33 ms shrinks on a card at
  its usual clock is what a repeat would show. Item 9 stays a hit by the
  rule as written; the rule says a row is met "only when", and declining
  to call it met here does not break it.
- `logs/short_gp_vllm_first/vllm_c1.log` contains an `EngineDeadError`
  traceback. It comes at shutdown, after the server was stopped; every
  request in that cell completed.
