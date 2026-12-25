# Would an EAGLE-style draft head reach 1.8x? A go/no-go check on a T4

The roadmap's speculative-decoding target is 1.8x plain decoding. The best
measured row is 1.53x on code prompts
([spec_compile_t4](spec_compile_t4.md), 2026-12-17). This is a check, not an
attempt. It measures whether a different drafter is worth building into the
engine, before any engine work.

## Why this, and why now

- **Where the round goes.** In the 1.53x session a round on code took 48.4
  ms for 4.82 tokens, and 30.7 ms of it was drafting: the 0.5B draft model
  costs 6.08 ms a drafted token on a T4. Its drafts are good (0.92 of first
  drafts accepted, 4.14 tokens a round at a fixed length of 4). The drafter
  is too slow, not too wrong.
- **A drafter that is one layer.** EAGLE (Li et al., arXiv 2401.15077)
  drafts with one decoder layer that reads the target's own last feature
  and the next token, and predicts the next feature. The target's LM head
  turns that into a token. `server/spec_eagle.py` is that head at the
  1.5B's shape.
- **What a head step should cost.** One of the 1.5B's 28 layers is about
  0.5 ms of its compiled graphed step. Its LM head is 2.25 ms through
  cuBLAS at batch 1 ([gemv_c1](gemv_c1.md)), and the skinny-GEMM table,
  a T4 default since 2026-12-19, has a faster kernel for it. That puts a
  head step near 1.7 ms: under a third of the 0.5B's.
- **The baseline is today's best plain decode.** The 1.53x row's plain arm
  never ran the skinny-GEMM table, which took 1.07 ms off the served step
  at concurrency 1 in its own session. A speedup has to be against the best
  plain path nanoserve ships, so the plain step with the table on is the
  scored baseline here and in any attempt that follows. That makes 1.8x
  about 7% harder than against the 1.53x row's arm (15.74 ms over about
  14.7). The same rounds against the table-off step are reported beside it
  as a labelled secondary line, so the two rows can be read together.
- **Ruled out first, without GPU time.** Cutting the 0.5B drafter's output
  vocabulary needs no training, but its head is at most about 1.7 ms of
  the 6.08 ms step. With a free head a code round still models to 1.6x to
  1.75x against the table-on plain step.

## The session

One Kaggle T4, `scripts/kaggle_spec_eagle.py`, at the pinned commit:

- **tests:** tests/test_spec_eagle.py and tests/test_spec_draft_graph.py on
  the GPU.
- **costs:** `scripts/spec_eagle_check.py --part costs`, 30 repetitions a
  cell, through the engine's compiled graphed decode step: the 1.5B's plain
  step without and with the table; its verify forward of 1 to 7 rows with
  the table; and a one-layer cut of the 1.5B with the table. The cut is the
  head's shape (one layer, the final norm, the LM head) without its fuse
  projection.
- **dry:** the check on 128 prompts with one minute of training, to run the
  mixed-precision training path on this card before the long part.
- **check:** `--part check`. The 1.5B's greedy continuations (128 tokens,
  EOS ignored, as the served measure decodes) of 4,800 prompts: 2,400 from
  CodeAlpaca-20k, 1,200 from sql-create-context, 1,200 from
  databricks-dolly-15k, each pinned to a revision. The head trains on the
  features of those sequences for 20 minutes (EAGLE's loss: SmoothL1 on the
  feature plus 0.1 times the cross entropy through the frozen LM head).
  Then an offline replay of speculative rounds at draft lengths 2 to 6.

The replay is scored on the three code prompts of
`bench.spec_draft_study`, the prompts the 1.53x row was measured on. A
training prompt is dropped if it shares half or more of a scored prompt's
words of five letters or more. The replay also runs on 24 held-out prompts
of each dataset, and on the other six scored prompts. Those are reported,
not scored.

No engine serves the head here, so there are no paired arms and no run
orders. The speedup is a model:

    speedup(k) = plain step x tokens a round at k
                 / (k x (head step + 0.05) + verify of k + 1 rows + 0.05)

It is the round model of the 1.53x session with the head in the 0.5B's
place. There it was within 3.6% of the served figure at every draft length.
The two 0.05 ms terms are the fuse projection the cut lacks and the rest of
a round. The plain step is the one with the table on. The scorer also
writes the same figure against the table-off step, as
`model_vs_plain_without_table`. That line is secondary and scores nothing.

## The prediction

Scored by `bench/spec_eagle_check_summary.py`, frozen with this text.

1. **Complete.** The pinned commit, a clean tree, a T4, the tests passed
   with none skipped for want of CUDA, every part ended rc 0, every cost
   cell present with the table loaded, 4,800 training sequences, 20 minutes
   of training, and the scored sequences replayed in full. The
   teacher-forced features give back at least 99% of the scored prompts'
   generated tokens.
2. **The plain step, table off:** 15.0 to 16.6 ms. (The 1.53x session:
   15.80 ms on code.)
3. **The table** takes 0.6 to 1.8 ms off it.
4. **The head step:** the one-layer cut with the table takes 1.2 to 2.6 ms.
5. **Acceptance.** On the scored code prompts a round at draft length 4
   yields 1.8 to 3.4 tokens.
6. **The model.** At its best draft length the modelled speedup over the
   table-on plain step is 1.2x to 2.0x.

## The go rule

Not a prediction: the decision this check exists for.

- **Go** if item 6's figure is at least 1.65x. The current drafter models
  to about 1.43x against the table-on plain step (1.53x scaled by 14.7 over
  15.74). The model would have to show 1.87x for a served 1.8x (1.8 times
  the 4% the model can be off). 1.65x is halfway between them: a head that
  gets there in 20 minutes of training is worth the longer run.
- **No-go** below 1.65x. The 1.8x target is then recorded as not reached by
  this drafter, with the acceptance figures as the reason.
- **Void** if item 1 fails.

Predicted: no-go, at about 1.5x. I put the chance of a go near 35%. EAGLE's
published heads train for a day or more on tens of millions of tokens; this
one gets 20 minutes on under a million.

A go is not a result. It starts a longer training run and the engine work,
then a served session with its own prediction: the head against the
compiled graphed plain step with the table on, paired in both orders, with
the training hours counted. If the model already shows 1.87x the outcome
says so, and it is still not a result.

## Budget

About 1.1 h of one T4: setup 8 minutes, tests 3, costs 8, dry 4, check 43
(16 of data, 20 of training, 7 of replays). The parts' caps add to 140
minutes. Logged in the Kaggle ledger before the push.

## Limits

- **The speedup is modelled.** No engine drafts with the head. A served run
  adds what the model leaves out: the head's catch-up after a round, and
  whatever the one-layer cut's timing misses.
- **The training is short and untuned.** One learning rate (2e-4), one
  seed, 20 minutes. A no-go says this head at this budget falls short. It
  does not bound what days of training would reach.
- **Three scored prompts,** 381 tokens. The held-out groups show how far
  the figure travels.
- **The local dry run trained nothing.** On a Mac the pipeline ran on the
  real 1.5B: 76,800 generated tokens, 99.9% of them given back by the
  teacher-forced features, and an untrained head yielding 1.00 tokens a
  round. Training there was too slow to tell anything about acceptance.
- One card, one model pair.

## Addendum (2026-12-24, before the pin)

Added after the scorer pass and before any GPU time. The text above, the
bands and the go line are unchanged. Each point below makes item 1 harder
to pass, so more sessions are void and none becomes a go that was not one.

- **Item 1 holds the session to the numbers above.** The scorer now carries
  them as constants: 2,400, 1,200 and 1,200 training prompts, 1,200 seconds
  of training (95% of it counts), 128 tokens a sequence, 30 repetitions a
  cell, 3 scored prompts. Before, it compared a result with the result's
  own arguments, so the dry part's files would have passed.
- **The replay is checked at every draft length.** At each of 2 to 6 the
  scored group must hold 381 tokens, in a number of rounds between
  381 / (k + 1) and 381. Before, only draft length 4 was checked.
- **The baseline is timed twice.** The go line reads one cell, the plain
  step with the table on. If that cell alone ran 10% slow, a 1.5x head
  would read 1.65x. The costs part now times the same step again after the
  head cell, and item 1 fails unless the two medians agree within 3%. The
  scored figure is still the first cell's.
- **No training prompt may equal or be near a scored prompt.** The result
  now counts them against all nine scored prompts, outside the filter that
  removes them, and item 1 needs the count to be 0.
- **What "near" does not catch.** The filter is by shared words: a prompt
  is dropped when it shares half of a scored prompt's words of five letters
  or more. A prompt for the same task in other words stays, such as
  "Implement a stack data structure in Python with push and pop." So the
  head may train on the same kind of task as a scored prompt. The held-out
  groups carry the same limit.
- **The local dry run has no committed file.** Its figures under Limits
  score nothing.
- **The wrapper.** The datasets now download under /tmp, not into Kaggle's
  output folder. The session has no overall stop: the parts' caps add to
  140 minutes, after up to 27 minutes of setup.
- **A correction to the vocabulary-cut note.** The 1.6x to 1.75x above
  keeps the 1.53x session's acceptance (4.82 tokens a round). With every
  draft accepted the same arithmetic gives more than 2x. So the cut is
  ruled out by the acceptance that session measured, not by the draft
  head's cost alone. The README's sentence now says so.

## Outcome (2026-12-25)

**No-go.** The session is valid, all six items held, and the head models to
1.39x on the scored code prompts at its best draft length, 2. The go line
is 1.65x. The 1.8x target is recorded as not reached by this drafter.

One Kaggle T4 at the pinned commit (3834c36c, tag `spec-eagle-pin`), kernel
version 1. The parts took 47.8 minutes by the wrapper's clock and the
kernel 0.80 h by its log. The session's files are in
`results/spec_eagle_check_t4/session`, scored by the frozen scorer into
`results/spec_eagle_check_t4/summary.json`.

| Item | Predicted | Measured | Held |
| --- | --- | --- | --- |
| 1. Complete | | 4,800 sequences, 1,268 s of training, 73 tests passed, 381 scored tokens replayed at every draft length | yes |
| 2. Plain step, table off | 15.0 to 16.6 ms | 15.35 ms | yes |
| 3. The table takes off | 0.6 to 1.8 ms | 1.18 ms | yes |
| 4. Head step | 1.2 to 2.6 ms | 2.46 ms | yes |
| 5. Tokens a round at draft length 4 | 1.8 to 3.4 | 2.27 | yes |
| 6. Modelled speedup | 1.2x to 2.0x | 1.39x | yes |

The prediction was a no-go at about 1.5x. The measured figure is lower.

**Why it falls short.** The head is cheap, as predicted, and it agrees with
the target too rarely.

- A head step is 2.46 ms against the draft model's 6.08 ms.
- On the scored code prompts 68% of first drafts are accepted (126 of 186
  rounds at draft length 2) and 57% of second drafts (71 of 125). The
  draft model's first drafts are accepted 92% of the time.
- A round at draft length 4 yields 2.27 tokens. The draft model's yields
  4.14.
- So the shortest draft is the best one: 1.39x at draft length 2, then
  1.34x, 1.22x, 1.13x and 1.04x at 3 to 6. A round at 2 costs 20.94 ms for
  2.05 tokens. A go at that length needed 2.44 of its 3 possible tokens.
- The current drafter models to about 1.43x on the same baseline. This
  head, as trained, is below the drafter it would replace.

**The verdict does not hang on the head's cost.** With the head step at
1.2 ms, the bottom of item 4's band, and the same acceptance, the model
gives at most 1.59x (at draft length 3).

**The baseline was steady.** The table-on plain step was 14.17 ms before
the other cells and 14.25 ms after them, 0.55% apart. Scored by the second
cell the figure is still 1.39x.

**Reported, not scored.**

- Against the table-off plain step, the 1.53x row's arm: 1.50x.
- The other groups, each at its own best draft length: held-out code
  1.43x, held-out SQL 1.52x, held-out prose 1.06x, the scored rewrite
  prompts 1.32x, the scored prose prompts 0.95x.
- Tokens a round on the scored code prompts at draft length 4, read after
  5, 10, 15 and 20 minutes of training: 1.84, 2.12, 2.20, 2.27. The last
  five minutes added 0.07.
- The training set was 889,288 positions, seen 11 times in 2,322 steps.
  The head has 51.5 million parameters. The teacher-forced features gave
  back 99.91% of all generated tokens and every scored one.
- The GPU during the cost cells: 48 of the 49 samples taken under load
  show the software power cap, the usual state of a T4 in these sessions,
  at an SM clock of 930 to 1,575 MHz. No sample shows a thermal reason.

**What this does and does not say.** The limits above stand. The figure is
a round model, not a served measurement. The training was 20 minutes at
one learning rate and one seed, and a no-go does not bound a longer run:
the curve above was still rising when training stopped. What it does say
is that this head at this budget is under both the go line and the
current drafter, so no longer training run and no engine work is started
on this result. The 1.8x row stays closed as missed, with this attempt
beside it in the README.

**Budget.** Predicted about 1.1 h; the kernel ran 0.80 h. By part: setup
0.9 minutes, tests 2.0, costs 1.3, dry 2.7, check 40.9 (1,039 s of data,
1,268 s of training, 129 s for the final replays).
