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
