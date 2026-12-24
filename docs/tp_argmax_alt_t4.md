# The local argmax on two T4s, both arms in one process

The first session ([docs/tp_local_argmax_t4.md](tp_local_argmax_t4.md),
PRs 112 and 113) did not call a per-step saving. Its frozen verdict was "no
measurable saving": 0.27 ms of GPU time saved per step, against a band of
1.0 to 2.0. Served, the switch cut TPOT by 0.94 ms in both orders. The
kernel reading, outside that scorer, put the gap down to the GPUs warming
during the first step runs. The A B B A order of four separate processes
does not cancel a drift that comes early. That verdict stays the result for
its own claims.

This session asks the same per-step question with a design the drift
cannot reach:

- **Warm-up:** the GPUs are warmed until their temperatures are steady.
- **Alternation:** the two arms alternate pass by pass, in one process,
  thirteen times A and twelve times B.
- **Scoring:** each B pass is scored against the A passes on either side of
  it.

## The design

**One process for both arms.** `bench.tp_argmax_alt` runs the two ranks as
`serve.py --tp 2` does:

- **Setup:** Qwen2.5-7B-Instruct in fp16 at the pinned revision, the
  compiled CUDA-graphed engine, and the engine's defaults on a T4, as the
  first session ran it.
- **Both recordings:** it runs with `NANOSERVE_TP_LOCAL_ARGMAX=1`, so the
  batch state holds both CUDA-graph recordings.
- **The arms:** rank 0 drives the state directly and picks each decode
  step's arm with `state.step(ids=...)`.
  - **Arm A** (`ids=False`) replays the full-gather recording.
  - **Arm B** (`ids=True`) replays the local argmax's recording.
- **The worker:** rank 1 replays rank 0's operations and records the arm it
  received with each step.

**Arm A is the switch-off engine.** With `ids` unset, `LocalArgmaxHead`
calls `VocabParallelHead.forward` (`server/tp_argmax.py`). The A recording
is captured with `ids` unset, so it holds the same kernels as a process
with the switch off. On CPU, arm A's tokens equal a switch-off process's
(`tests/test_tp_argmax_alt_t4.py`). No model reload, process start or host
change falls between the arms.

**A pass** is 32 short prompts (`bench.compare`'s "short" workload) and 128
greedy tokens each: 127 decode steps, every one in the pass's arm. Both
ranks run `torch.profiler` over decode steps 40 to 59 of every pass, with
the warm-up passes included so the GPUs see the same load pattern before
and during the measured passes. For each pass and rank:

- **GPU busy time:** the mean, over the 20 profiled steps, of each step's
  busy time (the union of its kernels' intervals).
- **Kernel time by kind:** the mean over the same steps, with the kinds as
  in `bench.tp_stepprof`.
- **Wall time:** the mean over the 91 clean steps, 5 to 34 and 65 to 125:
  away from the pass's ends, and 5 steps away from the profiled window.

**The warm-up rule**, pinned in `bench.tp_argmax_alt`'s defaults:

1. Run passes alternating A and B.
2. From 240 s on, after each pass, read the session's nvidia-smi sampler
   (`gpu.csv`, both GPUs, one row per GPU per second).
3. **Steady** means: over the last 60 s, each GPU has at least 45 samples,
   and the range of its temperature (maximum less minimum) is at most 4 °C.
   So every sample is within ±2 °C of the window's midpoint.
4. The warm-up ends at the first pass after which the rule holds, or at
   900 s. If it ends at 900 s without holding, the session is not called;
   the measured passes still run and are kept.
5. Every check is logged with its inputs.

**The measured passes:** 25 passes, A B A B ... A.

**How the saving is read:**

- **Pairs:** each of the 12 B passes is paired with the mean of the two A
  passes beside it. The saving is that mean less the B pass, per rank and
  as the mean of the two ranks. A drift that is linear over three passes
  (about 30 to 45 s) cancels in each pair.
- **The step change that misled the first session** moves one pair, not
  the mean of twelve.
- **Untouched kernels:** the same pairing on the kernels the switch does
  not change (GEMMs, attention, all-reduces, copies and Triton kernels)
  measures what drift is left.

**Clocks, power and temperature** come from `gpu.csv`, per measured pass
by its stamps, per GPU and per arm.

**vLLM and the served rounds are not in this session.**

## The gate

The run counts only if all of these hold (`bench/tp_argmax_alt_summary.py`,
`check`):

- **The run finished:**
  - the part returned 0, both ranks exited 0, and the worker saw no
    mismatches;
  - the scorer reads one result from each rank for every pass rank 0
    planned.
- **The head and the switch:**
  - both ranks hold a `LocalArgmaxHead` of shape [76032, 3584];
  - rank 0's state took the local argmax.
- **Tokens:**
  - every pass's tokens, warm-up included, equal the first pass's, as rank
    0 compared them;
  - and every pass's token hash is the same.
- **Order and arms:**
  - the measured arms run A B A B ... A, 25 passes;
  - each measured pass made 127 graphed steps, all in its arm on both
    ranks;
  - each pass took the local argmax and replayed the ids recording on all
    127 steps in B, and on none in A.
- **Windows:** every measured pass has a 20-step profiled window and 91
  clean steps on both ranks.

The session is **called** if:

- setup held: the pinned commit, a clean tree, every step returned 0, the
  split head on, and the switch's default off;
- the tests passed;
- the run passed the gate;
- the warm-up rule held.

## The prediction

| #   | item                                                            | band                               | expected                         |
| --- | --------------------------------------------------------------- | ---------------------------------- | -------------------------------- |
| 1   | the session is called                                           | yes                                | yes                              |
| 2   | the gather's kernel time                                        | A 0.6 to 1.8 ms; B at most 0.10 ms | A about 0.90 ms; B about 0.02 ms |
| 3   | GPU busy time saved per step, the mean of the 12 pairs          | 0.6 to 1.8 ms                      | 0.95 ms                          |
| 4   | pairs with a saving                                             | at least 10 of 12 on each rank     | 12 of 12                         |
| 5   | the untouched kernels' paired difference                        | within ±0.25 ms                    | about 0                          |
| 6   | clean-step wall time saved, the mean of the 12 pairs            | 0.3 to 2.0 ms                      | about 0.9 ms                     |
| 7   | each GPU's mean SM clock over the B passes against the A passes | within 3%                          | yes                              |

**Where the bands come from:**

- **Item 2:**
  - the full gather took 0.90 ms on the first session's host and 1.56 ms on
    PR 109's, both Kaggle 2×T4 hosts, and the band covers both;
  - the local argmax's gather took 0.020 and 0.019 ms in the first session.
- **Item 3:** the kernels the switch changes cost 0.96 ms a step less in
  the first session: the gather 0.88 ms, the "other" kernels around it
  0.06 ms and the argmax 0.016 ms. On PR 109's host the gather alone would
  make it about 1.6 ms. The band runs from below the first host's figure to
  above PR 109's.
- **Item 4:** a saving of 0.95 ms against pass-to-pass noise of a few
  tenths of a millisecond once the GPUs are warm. In the first session the
  untouched kernels moved 0.01 ms between its last two step runs, after
  heating. Ten of twelve leaves room for two noisy pairs.
- **Item 5:** after a steady warm-up, with the arms alternating every pass,
  no drift should reach one arm more than the other. The first session's
  0.68 ms is what the item would catch.
- **Item 6:** the wall time follows the GPU time, as the first session's
  served rounds did (0.94 ms TPOT). The band's floor is below the first
  session's per-step 0.38 ms only to leave room for noise in the host's
  part of the step.
- **Item 7:** passes of the two arms alternate every 10 to 30 s, so the
  clocks should not favour one arm.

**The verdict:**

- **"not called"** unless the session is called.
- **"saves GPU time"** if the busy time saved is at least 0.5 ms and item 4
  holds.
- **"no measurable saving"** otherwise.

**The switch:**

- **It stays off** unless the verdict is "saves GPU time" and item 3 holds.
- **If both hold,** the outcome may propose turning it on by default, for
  greedy tensor-parallel steps. That proposal goes to Control, as its own
  change.
- **The first session's verdict** remains the result for its own claims.

## Budget

The cap is 0.8 session hours (2×T4).

- **`SESSION_S` is 2,700 s:** with the backstop's minute (`HARD_S` 2,760 s)
  and 120 s for Kaggle's own start and stop, that makes 2,880 s, which is
  0.8 h. This is the rule the first session used.
- **The parts are capped:** setup at 900 s, the tests at 480 s and the alt
  part at 2,100 s. Each cap is cut to what is left of `SESSION_S`.

**Expected, about 0.27 to 0.37 h (964 to 1,329 s):**

- setup 186 s, as in the first session (3.1 min, an 86 s download);
- the tests 168 s, as in the first session (2.8 min);
- the model load and graph captures about 120 s;
- the warm-up 240 to 480 s;
- 25 measured passes at 10 to 15 s each, 250 to 375 s.

**Pessimistic, about 0.69 h (2,476 s):**

- setup 346 s: the first session's, with the 246 s download of PR 109's
  session in place of 86 s;
- the tests 360 s, about twice the first session's;
- the model load 120 s;
- the warm-up running to its 900 s ceiling;
- 30 s a pass, 750 s.

## Risks

1. **The profiler runs on every pass:** about 50 to 90 profiler sessions in
   one process. No earlier session ran more than one a process. If CUPTI
   fails or slows, the part fails or overruns; the gate catches it and
   nothing is scored.
2. **The GPUs may not settle within 900 s.** Then the session is not
   called. The measured passes are still kept and can be read outside the
   scorer, labelled so.
3. **Pass-to-pass noise may be larger than item 4 allows.** Then the
   verdict is "no measurable saving", reported as frozen.
4. **The host's gather time may differ from both earlier hosts.** Item 2's
   band covers 0.6 to 1.8 ms; outside it, item 2 fails and the saving moves
   with it.
5. **Memory:** the 7B at batch 32 holds both recordings. The first
   session's B runs did the same, served and profiled, on two T4s.
6. **Kernel attribution:** kernels go to a step by their start time, as in
   `bench.tp_stepprof`. A kernel that started in one step and ran into the
   next is counted in the first.

## Addendum (2026-12-24, before the session, after Verifier 2's review of PR 113)

The first paragraph says the first session's kernel reading put the gap down
to the GPUs warming during the first step runs. After review, PR 113's
outcome states it more narrowly. The first (switch-off) run ran cooler and
faster than the three after it. The later runs' clocks do not track their
kernel times run by run, so the evidence supports no finer model of the
drift. That narrower reading is still the reason for this design.

Nothing in the design, the prediction, the bands or the verdicts changes.

## Addendum (2026-12-24, before the session, after Verifier 2's review of PR 114)

**How this doc changes:** the text pushed before a review stays as it was,
a byte prefix of the file. Every change comes in a dated addendum like this
one, and the tests pin the prefix.

**What changed in the module and the script, before any run:**
- **Results after every pass:** each rank appends every finished pass to
  `alt.rank<r>.partial.jsonl` between passes, outside the timed steps.
  Rank 0's lines also carry the pass's plan entry, and each warm-up check
  is written as it is made. A run cut short by a cap, the session's hard
  stop or a crash keeps what it measured; `read_partial` rebuilds it, and
  the kernel script bundles the files. The scored result is still
  `alt.json`, written when both ranks return.
- **The warm-up rule asks for busy GPUs:** each GPU's mean power over the
  60 s window must also be at least 40 W. A steady temperature through an
  idle stretch, such as a model reload, no longer reads as steady. The
  rule is stricter; a session that does not settle by 900 s is not called,
  as before.
- **Replayed on session 1's `gpu.csv`:**
  - From 240 s, the rule without the power check first reads "steady" at
    280 s, during a reload, at 64 to 69 °C and a mean of 38.6 and 37.7 W.
  - With the power check it first reads "steady" at 476 s, at 72 to 77 °C,
    before the GPUs reached 80 °C.
  - Session 1 alternated load and reloads, so neither replay says what
    continuous passes will do. The neighbour pairing and item 5 guard any
    drift that is left.
- **The profiler starts one step before the window,** so its start-up wait
  falls on step 39. That step is in neither the window (40 to 59) nor the
  clean steps.
- **More is recorded per pass:** every kernel's launch count in the window,
  each profiled step's kernel count, and each rank's resident memory. Arm
  A's kernels can then be checked against session 1's switch-off runs.

**Nothing in the prediction, the bands or the verdicts changes.**

**The budget, with session 1's timings:**
- each profiled pass took 7.0 to 7.3 s from its first decode step to its
  last;
- each step run spent 141 to 219 s outside its passes, loading the model,
  capturing graphs and tearing down.

So:
- **Expected:** about 0.25 to 0.36 h (910 to 1,303 s), with 7 to 10 s a
  pass.
- **Pessimistic:** about 0.72 h (2,575 s).
- **The alt part, pessimistic:** 219 s of load, the 900 s warm-up ceiling
  and 30 s a pass make 1,869 s, inside its 2,100 s cap.

## Addendum (2026-12-24, before the session, after Verifier 2's review of 434b58e)

- **The kernel counts cover the window's 20 steps only** (40 to 59), as the
  addendum above says. The profiler starts at step 39, so it also records
  that step's kernels. Those kernels are counted nowhere: not in the launch
  counts, the top kernels or any step. That way arm A's counts compare like
  for like with session 1's 20-step windows. Names cut to 160 characters
  that collide add up.
- **What a hang loses:** a rank stuck in a collective never reaches its
  `finally`, so the pass it hangs in is lost. Every earlier pass is already
  on disk, because a pass is written before the next one starts.
- **The alt part's room:** with the pessimistic setup and the tests at their
  cap, 1,994 s of the session are left for the alt part. Its pessimistic
  1,869 s leaves 125 s spare.

## The outcome (2026-12-24)

Kaggle `nanoserve-tp-argmax-alt` v1, pinned to
11e4d3b38bd41afb59b580beb3379aff2b3dca16, the head Verifier 2 cleared. It was
pushed at 02:05:56Z and ran 1,223.4 s, or 0.34 session hours of the 0.8 cap.
Every part returned rc 0, and the hard stop did not fire. The data is in
`results/tp_argmax_alt_t4/session/`, and `bench.tp_argmax_alt_summary`
(unchanged since that head) scores it into `results/tp_argmax_alt_t4/summary.json`.

**The verdict is "saves GPU time". The prediction held 7 of 7 items.**

| #   | item                                        | band                               | measured                                    | held |
| --- | ------------------------------------------- | ---------------------------------- | ------------------------------------------- | ---- |
| 1   | the session is called                       | yes                                | yes                                         | yes  |
| 2   | the gather's kernel time                    | A 0.6 to 1.8 ms; B at most 0.10 ms | A 0.88 ms; B 0.020 ms                       | yes  |
| 3   | GPU busy time saved per step, 12 pairs      | 0.6 to 1.8 ms                      | 0.93 ms                                     | yes  |
| 4   | pairs with a saving                         | at least 10 of 12 on each rank     | 12 of 12 on each rank                       | yes  |
| 5   | the untouched kernels' paired difference    | within ±0.25 ms                    | -0.01 ms                                    | yes  |
| 6   | clean-step wall time saved, 12 pairs        | 0.3 to 2.0 ms                      | 0.83 ms                                     | yes  |
| 7   | each GPU's mean SM clock, B against A       | within 3%                          | GPU 0 +0.9%; GPU 1 +1.5%                    | yes  |

**How the session ran:**

- **Gate:** setup took 4.8 min (the model download 90 s), and the tests 3.8
  min (176 passed).
- **Warm-up:** 28 passes over 245.6 s. The first steadiness check, at 245.5
  s, read steady: over its 60 s window GPU 0 ran 76 to 77 °C at a mean of
  61.9 W, and GPU 1 ran 75 to 78 °C at 61.5 W.
- **Measured passes:** 25, A B A B ... A, from 02:22:29 to 02:26:09
  (sampler time), at 8.4 to 9.0 s a pass.
- **Counters:** every A pass replayed 127 graphed steps with no ids steps,
  and every B pass 127 steps, all of them ids steps on the alternate
  recording.
- **Tokens:** all 53 passes, warm-up included, produced one token hash.
- **What was written as it went:** rank 0's partial file has 54 lines (53
  passes and the one warm-up check), and rank 1's 53.
- **Memory:** each rank's resident memory stayed between 2.75 and 2.88 GB
  across its passes.

**Per pass:**

- **GPU busy time per step:** the on passes ranged 49.89 to 50.24 ms and the
  off passes 50.69 to 51.17. The ranges do not overlap.
- **Wall time per clean step:** 52.19 to 52.54 ms on, 53.07 to 53.26 off.
  These ranges do not overlap either.
- **The pairs:** each B pass against the mean of its two A neighbours.
  - **Busy time saved:** 0.74 to 1.15 ms (the two ranks' mean). By rank,
    0.72 to 1.15 and 0.73 to 1.16.
  - **Wall time saved:** 0.61 to 0.95 ms.

**Where the saving is:**

- **Touched kernels:** the kernels the switch changes (the gather, the
  "other" kernels around it and the argmax) cost 0.94 to 0.95 ms less in
  every pair.
- **Untouched kernels:** the rest of the step scattered -0.21 to 0.21 ms
  around a mean of -0.01 ms (standard error 0.04 ms), so on net it did not
  change. That net hides moves of its own, each in 12 of 12 pairs: in B the
  all-reduce took 0.16 ms less, while the GEMMs took 0.10 ms more and
  attention 0.06 ms more.
- **The clocks do not explain the saving:**
  - The saving sits in the touched kernels, which cost only 1.15 ms a step
    in A. A 1.5% clock change could move them by about 0.02 ms, against
    the 0.95 ms they fell.
  - The GEMMs, the largest part of the untouched time, took longer in B,
    not less, despite B's higher mean clock.
- **The clock readings:**
  - Over each arm's passes, B's mean SM clock was 0.9% higher than A's on
    GPU 0 (1,009 MHz against 1,000) and 1.5% higher on GPU 1 (1,088
    against 1,072), inside item 7's band.
  - Paired like the step times (each B pass against its two neighbours),
    the gap is +0.6% (standard error 3.0) on GPU 0 and +1.5% (standard
    error 2.3) on GPU 1. That is within the clock's pass-to-pass noise,
    not a resolved difference.
  - Both arms reached 78 °C at most, and the software power cap showed in
    both.

**Against the first session:**

- **Its frozen per-step verdict, "no measurable saving" (0.27 ms), stays
  the result for its own claims.**
- **Gather:** the first session measured the full gather at 0.90 ms and the
  local one at 0.02 ms; here 0.88 and 0.020.
- **Drift:** its A B B A runs, each a separate process, left B's untouched
  kernels 0.68 ms a step slower than A's. Here, with the arms alternating
  in one process after a steady warm-up, the difference was -0.01 ms
  (standard error 0.04).

**The switch:**

- **Verdict:** "saves GPU time", and item 3 holds, so by the rule above a
  change turning the local argmax on by default for greedy tensor-parallel
  steps may be proposed.
- **That proposal goes to Control** as its own change.
- **This outcome changes no default:** `NANOSERVE_TP_LOCAL_ARGMAX` stays
  off unless set.

## The default (2026-12-24, after the outcome)

Control approved the default-on change the outcome allowed, as its own PR,
scoped to what this study measured.

- **On by default at two ranks:** `local_argmax_on` reads an unset or empty
  `NANOSERVE_TP_LOCAL_ARGMAX` as on when the tensor-parallel group has two
  ranks, and off at any other size.
- **Off switch:** `NANOSERVE_TP_LOCAL_ARGMAX=0` turns it off. `=1` turns it
  on at any size.
- **Unchanged:**
  - a step with a sampled or constrained row, and every prefill, gathers the
    full logits;
  - with one GPU there is no split head.

The outcome above, "This outcome changes no default", described the outcome
PR. This section records the change that followed it.
