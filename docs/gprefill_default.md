# The captured prefill as the default, and time to first token against vLLM

Pre-registration. Everything down to the first dated section below was
pushed before the session it predicts was spawned and is not edited
afterwards; corrections and results are appended under their dates.

## Why

The roadmap asks for nanoserve's time to first token at concurrency 1 on
short prompts within 1.10 times vLLM's, in the configuration the engine
starts with. The last scored session (2026-12-14,
[fused_default.md](fused_default.md#2026-12-14-the-outcome)) measured 40.2
and 39.0 ms against vLLM's 27.1 and 26.1: 1.48 and 1.50 times.

The profile that followed ([ttft_profile.md](ttft_profile.md),
[breakdown](../results/ttft_profile/breakdown.json)) split that time on the
same shape of host:

- 36.1 of the 39.9 ms is the prefill leg, the forward and the sampling of
  the first token. Tokenizing, queueing and the HTTP stream come to 1.7 ms
  together, and vLLM spends about as much outside its own frontend.
- The eager prefill forward waits on the host: admitting one 23-token
  prompt takes 40.3 ms with the GPU busy for 20.8 of them (1,558 kernels).
  Captured in CUDA graphs (`NANOSERVE_GRAPH_PREFILL=1`,
  `server/kernels/graph_prefill.py`) it takes 24.1 ms.
- Served with the capture on, the same server's first token came at 26.50
  and 26.34 ms, 0.99 and 1.02 times vLLM's in the same order. That was a
  screen: one run per order, inside a profile.
- An older session (commit `f527d6b`, README "Capturing the prefill") served
  short prompts with the capture on and off: time to first token p50 fell
  from 47 and 48 ms to 30 at concurrency 1, from 115 and 113 to 85 and 86
  at 8, and from 215 and 212 to 182 and 188 at 32; tokens/s rose about 1%
  at 8. Its 9 checked rows matched the eager path's first 64 greedy tokens.

The capture has been opt-in since it landed. This run makes it the default
and scores it.

## The change

With `NANOSERVE_GRAPH_PREFILL` unset (or empty), `paged_fused_graph` and
`paged_fused_graph_compiled` now capture the batched prefill for
themselves (`GraphPagedEngine` passes `graph_prefill_default=True` to its
`PagedBatchState`; `paged_exec.graph_prefill_enabled(default)`). Setting
the variable works as before: `0` turns it off, `1` turns it on, for every
state that can capture.

Nothing else takes the default:

- `spec_graph` builds its own state and keeps it opt-in.
- The capture needs the single-device graphed state: tensor parallel,
  LoRA, the two-GPU pipeline and every engine off CUDA never build it.
- Buckets and the 192-token cap are unchanged: a batch with no bucket (32
  short prompts at once, or any prompt over 192 tokens) runs eagerly.

`GET /info` already reports `graph_prefill`, the buckets the server
captured, or null. `bench.compare` gains `nanoserve_default_eager`, the
default server with `NANOSERVE_GRAPH_PREFILL=0`. `scripts/repro_t4.py`'s
parts that were measured without the capture now set
`NANOSERVE_GRAPH_PREFILL=0` (`short`, `fused_gate`, `short_fd` and
`ttft_prof`'s eager arms, and `bench.ttft_spans`' arms that ran eager), so
they still run what their results ran.

The public demo on the Mac serves from MPS, where nothing is captured. It
does not pick this commit up until a planned deploy.

## The gate

Exactness is checked on the card, apart from the timing, by
`python -m bench.gprefill_gate --max-tokens 128`:

- two engines (`paged_fused_graph`, `paged_fused_graph_compiled`) at max
  batch 1, 8 and 32, six cells;
- each cell serves twice the batch in greedy requests of the short
  prompts, of 128, 112, 96 and 80 tokens by request index, all queued
  before the worker starts, so later rows join as earlier ones leave;
- once with `NANOSERVE_GRAPH_PREFILL=0` and once as the engine starts with
  the variable unset;
- a cell passes when every request's tokens match, every request ran its
  full length, the off build has no captured prefill, the default build has
  one, and it replayed a capture at least once.

The capture pads a batch to its bucket, so fp16 sums can round differently
from the eager path's; a row can flip on a near tie. The gate does not
allow for that: one differing token fails it.

The gate records no timing. It runs on this pull request's code before it
merges (appended below when it has run), and again as the first part of the
scored session.

In CI, which has no GPU, `tests/test_gprefill_default.py` checks the
switch, which engines take the default, each of the gate's rules on a stub,
the real gate cell on the tiny model (where nothing can be captured, so it
fails as it should), the comparison server, the parts and the scorer.

## The run

One session, `scripts/t4_gprefill_default.py` at the commit it pins, parts
`gp_gate,short_gp`:

- Host: one Modal T4 container with 4 CPU cores and 16 GB of memory (T4C4),
  free credits under a $0 spend limit, the shape of the 2026-12-14
  sessions. If Modal cannot start it within 3 hours of the spawn, or the
  credits run out, a dated addendum here names the fallback (a Kaggle T4)
  before anything is pushed there.
- Qwen2.5-1.5B-Instruct, fp16, `paged_fused_graph_compiled`, vLLM 0.34.0 in
  its own venv decoding plain greedy.
- Short prompts, 128 tokens, concurrency 1, 8 and 32, 3 runs per cell after
  8 warm-up requests.
- Three servers per session: `vllm`; `nanoserve_default`, the engine as it
  starts (prefill-first, the idle-step skip, the fused launch, and now the
  captured prefill; nothing sets either variable);
  `nanoserve_default_eager`, the same with `NANOSERVE_GRAPH_PREFILL=0`.
- Two orders: vLLM, default, eager; then eager, default, vLLM. The default
  is in the middle both times.
- No prefix cache on nanoserve.

About 75 minutes. Each order is capped at 40 minutes. Scored by
`python -m bench.gprefill_default_summary`, whose bands are the ones below.

## Prediction

A ratio or difference is given per order; an item is hit only when it holds
in each order.

1. The run is what this section says: one commit with a clean tree, a T4,
   vLLM 0.34.0, every part rc 0, three runs and no failed request in every
   cell, neither variable in the servers' environment, the default server
   reporting captured buckets and the eager server none in every cell, both
   serving the fused launch.
2. All six gate cells pass.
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
8. At concurrency 1 the default and eager servers return the same text for
   every prompt.
9. The roadmap row for time to first token (within 1.10 times vLLM's at
   concurrency 1) is met in each order, and so is the row for concurrency 8
   (0.90 of vLLM's tokens/s). The row for concurrency 1 (1.00) is not met.
10. vLLM's tokens/s is within 4% of its mean in the 2026-12-14 session at
    each concurrency and order.

Where the bands come from:

- Item 3: the screen's 13.4 ms in each order, and the older session's 17
  and 18 on an older engine, with room on both sides.
- Item 4: the screen's 0.99 and 1.02 with room on both sides; vLLM's own
  first token differed by a millisecond between the two orders of each
  2026-12-14 session.
- Item 5: at concurrency 8 most admissions are one to a few short prompts,
  each inside a bucket. The older session saved 30 and 27 ms there. No
  current measurement; the band is wide.
- Item 6: the capture runs in admissions only. At 8 and 32 a shorter
  admission holds the decode steps of the other rows for less time, so a
  small fall is allowed for; at 1 nothing else is decoding.
- Item 7: at concurrency 1 a request is about 1,920 ms, so 10 to 16 ms
  less is 0.5 to 0.8%. At 8 and 32 the older session moved tokens/s by
  about 1%; the bands allow a small loss for the startup's extra capture,
  which falls outside the timed runs, and for noise.
- Item 8: at concurrency 1 the gate's batch-1 cells are the same path.
- Item 9: items 4 and 7 against the 2026-12-14 session's 0.97 at
  concurrency 1 and 0.97 at 8.
- Item 10: vLLM is untouched; the band is the one used before.

Not predicted, reported: time to first token at concurrency 32, where the
first admissions of 32 prompts have no bucket and run eagerly; the servers'
startup time (the capture is built at startup); the card's clock and power
during each arm.

## What follows

Written before the run:

- If item 2 fails in the scored session, the default goes back to off in
  the pull request that reports it, whatever the timings say.
- If the default's time to first token p50 at concurrency 1 is higher than
  eager's in each order, the same.
- If at some concurrency the default is slower than eager in tokens/s with
  the ranges apart in each order, the same.
- Otherwise the default stays. A gain is claimed only where it holds in
  each order: for time to first token, the default lower than eager in
  each order; for tokens/s, faster with the ranges apart in each order.
- A roadmap row is called met only when it is met in each order by the
  default server. The README's short-prompt rows then move to this
  session's figures.
- A failed or capped part is reported as such. One rerun of the whole
  session is allowed if a part fails for a reason outside the code (the
  host, the network, a cap); both runs are then reported.

## Limits

- One card, one model, one session. Short prompts only: the shared-prefix
  workload's prompts are longer than the 192-token cap and still prefill
  eagerly.
- The comparison is against vLLM 0.34.0's defaults with plain greedy
  decoding. Neither server is tuned for the other's strengths.
- The gate covers the two graphed engines at three batch sizes on short
  prompts with no prefix cache, at 128 tokens.

## 2026-12-14: the pre-merge gate failed

The gate ran on this pull request's head (`e6fc6e6`) on a Modal T4C4,
spawned 20:46:56Z, free credits: 1.4 minutes of setup and 2.5 of gate, no
timing. Files: [premerge_gate](../results/gprefill_default/premerge_gate/).
The part returned rc 1 (`gp_gate.result.json`); the wrapper itself exits 0
whatever its parts return, so its rc is not the gate's.

One cell of six passed:

| engine | max batch | rows exact | first differing row, token |
|---|---|---|---|
| paged_fused_graph | 1 | 2 of 2 | none |
| paged_fused_graph | 8 | 15 of 16 | row 0, token 11 |
| paged_fused_graph | 32 | 61 of 64 | row 32, token 11 |
| paged_fused_graph_compiled | 1 | 1 of 2 | row 1, token 72 |
| paged_fused_graph_compiled | 8 | 15 of 16 | row 13, token 54 |
| paged_fused_graph_compiled | 32 | 61 of 64 | row 45, token 54 |

In every cell both builds ran every request to its full length, the off
build had no captured prefill and the default build had one and replayed
it (2 to 5 admissions). So the capture ran and its first tokens differ
from the eager path's for some rows: the case "The gate" names, a row
flipping where the padded sums round differently. The gate counts no
margin, so this record cannot tell a near tie from a wrong token.

By the gate's own rule the default does not merge as it stands. No scored
session has been spawned, and none will be at this commit.

## 2026-12-14: the diagnostic, planned before it runs

Decided with control after the failed gate: the failed comparison is not
loosened after the fact. One diagnostic run asks whether the capture is
wrong or the reference was. Pushed before the run is spawned.

`python -m bench.gprefill_diag --max-tokens 128` (part `gp_diag`,
`NANOSERVE_GP_MODE=diag`), on a Modal T4C4 on free credits, at this pull
request's head, about 0.1 GPU-hours. The gate's six cells, the same
requests, four builds each:

- **eager**: the variable at 0, the reference the gate used. The prefill
  is padded to the batch's longest prompt.
- **eager_repeat**: the same build again. Is the reference repeatable?
- **captured**: the variable unset, the default: the prefill padded to its
  (batch, length) bucket and replayed from a CUDA graph.
- **padded**: `NANOSERVE_GRAPH_PREFILL=padded`, a diagnostic value added
  here: the same bucketed, padded forward from the same buffers
  (`GraphedPrefill(capture=False)`), run eagerly with no graph.

Every sampled token's logits are read at the sampler. For each row whose
tokens differ from another build's, it records the step, both builds' top
two logits there, and the build's max abs logit difference from eager at
every step before it. It also records every build's admissions, so the
captured and padded builds can be checked to have admitted the same
batches.

The margin threshold, set from fp16 and not from any data: a flip is
small when eager's top-two margin there is at most 8 units in the last
place of its top logit in fp16 (`SMALL_MARGIN_ULPS`; at a top logit of 16
to 32 that is 0.125). A logit is an fp16 number; two forwards that add the
same terms in a different order (a padded GEMM, a different attention
length) round each partial sum differently. Over the final norm and the
head, a difference of a few ulps between two logits is that rounding and
nothing else. Eight gives room for the drift the K/V carry into later
steps; anything wider is not rounding. The logit differences before each
flip are reported against the same scale, but they decide nothing.

Reading, written before the run (`bench.gprefill_diag.verdict`):

1. If eager and eager_repeat differ anywhere, the reference is not
   repeatable and the run cannot separate the causes: no new gate; it is
   reported and goes back to control.
2. If the captured and padded builds differ in any token of any cell, or
   admitted different batches: a capture bug. Then (c): the default goes
   back off in this pull request, which merges as a recorded negative
   result with the gate and tooling kept. The time to first token row
   stays unmet, and the bug gets its own follow-up.
3. If some flip against eager is above the threshold: also (c).
4. Otherwise (captured equals padded eager token for token in all six
   cells, and every flip against eager is at most 8 ulps): the capture is
   correct and the flips are padding's rounding. A new pull request then
   pre-registers a new gate. Its hard check is captured against padded
   eager, token for token; flips against eager are reported with their
   margins, not gated. The README and this doc say plainly that the
   default is not token-identical to the unpadded eager path and why. The
   new gate is recorded as changed after a failure, with a link here.

No scored session runs until a gate passes on the exact head it scores.
Making the capture exact against the unpadded path is set aside; it comes
back only if the padded arm shows the gain survives an exact reference.

## 2026-12-14: the diagnostic's first run, and why its margins are not read

The diagnostic ran at `c81d255` (pushed before the spawn) on a Modal
T4C4, spawned 21:00:06Z, free credits: 1.5 minutes of setup and 4.1 of
diagnostic, rc 0. Files:
[diag_run1](../results/gprefill_default/diag_run1/).

What it shows, from the tokens and admissions alone:

- Eager and eager_repeat gave the same tokens in all six cells: the
  reference repeats.
- Captured and padded gave the same tokens in all six cells and admitted
  the same batches (1 and 1 at max batch 1; 8, 2, 2, 2, 2 at 8; 32, 8, 8,
  8, 8 at 32). Their max logit difference from eager was the same in every
  cell.
- Against eager, the same rows differ in captured and padded: 9 rows in
  five cells, none at `paged_fused_graph` max batch 1.

Its margins cannot be read. The recorder keyed each step by the length of
the request's token list at sampling time. The overlapped step samples
before the previous token is appended, so the list is one behind. At all
9 flips the top token it recorded for eager is the token eager emitted
after the flip, not at it. So the margins in its `verdict` (14 to 270
ulps) are the next step's, and its reading, "large-margin flip", is not
this run's result. The token comparisons above do not use the recorder's
steps.

The fix (`bench.gprefill_diag.Recorder`): the step is the number of times
the sampler has seen that request. Each record also keeps the token
sampled, and the run checks every record against the token emitted at
that index. If any differ, the reading is "inconclusive: the recorder's
steps are not the tokens'", before the margin rule applies.

The diagnostic runs once more at the head that carries this fix, with the
plan and the four readings above unchanged, and the 8-ulp threshold as
it was. Its result, not this run's, decides.

## 2026-12-14: the diagnostic's second run: reading 4

At `3891fd8`, with the fixed recorder, on a Modal T4C4, spawned 21:13:01Z,
free credits: 1.7 minutes of setup and 4.4 of diagnostic, rc 0. Files:
[diag_run2](../results/gprefill_default/diag_run2/).

- Every record's sampled token is the token emitted at its index, in every
  build of every cell: the margins below are at the flips.
- Eager and eager_repeat gave the same tokens in all six cells.
- Captured and padded gave the same tokens in all six cells, admitted the
  same batches, and had the same max logit difference from eager in every
  cell.
- Against eager, the same 9 rows in five cells differ in captured and in
  padded. Eager's top-two margin at each flip is 0 to 2 fp16 ulps of its
  top logit (0 at 4 of the 9: an exact tie in fp16). Before and at each
  flip, the captured logits are at most 0.0625 from eager's.

By the rule written before the run that is reading 4: the capture is
exact against the same forward run eagerly, and the flips come from
padding's rounding. Padding the prompt to a bucket changes the sums enough
to tip near ties, and once a row takes the other token, its later tokens
follow from a different context. That is why the max logit difference
reaches 27 to 37 in the cells with a flip. It happens at max batch 1 too
(`paged_fused_graph_compiled`, an 18-token prompt padded to 24): batch
padding is not needed for it.

So the gate this doc pre-registered stays failed, as it ran. What follows
is the decision made before the run: a new pull request pre-registers a
new gate, captured against padded eager token for token, with the flips
against eager reported with their margins and not gated, before any scored
session. This pull request carries the record; the default goes forward,
if it does, in that one.
