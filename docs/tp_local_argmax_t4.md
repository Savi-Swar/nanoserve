# The local argmax on two T4s

nanoserve's tensor-parallel decode step splits the LM head by vocabulary
and all-gathers the full logits, 32 rows of 151,936 fp16 values, so every
rank holds them (PR 109). For a greedy step only the argmax is needed. With
`NANOSERVE_TP_LOCAL_ARGMAX=1` each rank takes the argmax of its own half and
the ranks gather one (value, index) pair per row, 64 numbers a step instead
of 4.9 MB a rank (PR 110, [docs/tp_local_argmax.md](tp_local_argmax.md)).
On CPU the two give the same tokens. This session measures what the switch
saves on a GPU.

## The design

The question is about nanoserve alone, so the comparison is nanoserve
against nanoserve, on one Kaggle host with two T4s, in one session.

- **Model and setup:** Qwen2.5-7B-Instruct in fp16 at the pinned revision,
  tensor parallel over two GPUs, the compiled CUDA-graphed engine with the
  engine's defaults on a T4 (as PR 109's session ran it).
- **Arm A:** the switch off, the full logits gathered.
- **Arm B:** the switch on.
- **vLLM is not in this session**, and nothing here is compared with it.
  Two earlier sessions showed that a Kaggle host's clocks can move
  nanoserve's ratio to vLLM by more than this change could
  ([docs/tp7b_gap.md](tp7b_gap.md#the-replications-outcome-2026-12-23-secondary)).

The session runs, in order:

1. **Setup and tests:** the tensor-parallel tests, the local argmax's,
   the step profiler's and this scorer's.
2. **Four step-profiler runs, A B B A** (`bench.tp_stepprof`, as in PR
   109): `step_off_1`, `step_on_1`, `step_on_2`, `step_off_2`. Each run
   loads the model on both GPUs, drives the served engine's state with 32
   short prompts and 128 greedy tokens, three passes, and records:
   - each decode step's wall time over the clean pass;
   - over a profiled window of 20 decode steps, each step's GPU busy time
     (the union of its kernels) and its kernel time by kind, the gather
     among them;
   - pass 1's tokens;
   - how many steps took the local argmax and how many replayed the
     ids-mode graph recording.
3. **Two served rounds** (`bench.compare`, as in PR 109): A then B, then B
   then A. Each arm serves short prompts at concurrency 32: 64 warm-up
   requests, then 3 timed runs of 64 requests of 128 tokens, every text
   kept.

**Logging:**

- **GPU 0 per served run:** `bench.compare` records its clocks, power and
  throttle reasons.
- **Both GPUs, all session:** after the tests an nvidia-smi sampler logs
  both GPUs once a second (`gpu.csv`). Each part records its first and last
  stamps, so every step run and every round has both GPUs' clocks, power,
  temperature and throttle reasons.

**How the saving is read:**

- **Step runs:** the mean of the two A runs less the mean of the two B
  runs, each run the mean of its two ranks. A drift that is linear in time
  (the GPUs warming, clocks falling) cancels.
- **Served:** the mean over the A arm's six timed runs less the B arm's
  six, and per round.

## The gate

The session is called only if all of these hold:

- **Setup:** the commit is the pinned one, with a clean tree, and every
  setup step returned 0. The split head is on, and the switch is off by
  default.
- **Tests:** they pass.
- **Each step run:**
  - both ranks exited 0, and the worker adopted no token from rank 0;
  - its three passes gave the same tokens;
  - its window lies inside the decode steps;
  - both ranks loaded the split head (`VocabParallelHead`, [76032, 3584]);
  - in B runs, both ranks end with `LocalArgmaxHead`, the state took the
    local argmax on all 381 decode steps (3 passes of 127), and every one of
    them replayed the ids-mode recording;
  - in A runs, none did.
- **Tokens:** the four step runs' pass-1 tokens, 32 rows of 128, are
  identical.
- **Each served round:**
  - both arms ran their 3 timed runs with no errors and every token;
  - arm A's server log shows only the split head on both ranks; arm B's
    shows the split head and then `LocalArgmaxHead` on both ranks;
  - the two arms' greedy texts pass PR 108's gate: at least 24 of 32
    identical and 30 of 32 sharing their first 64 characters. Served
    batches form by timing, so served texts can differ slightly between any
    two runs.

## The prediction

**What PR 109's session measured** (step_on, its split-head run;
`results/tp7b_gap/session/step_on.json`), per decode step:

- the gather: 1.562 ms of kernel time on each rank;
- the argmax over the full logits: 0.078 ms;
- "other" kernels: 0.182 and 0.185 ms, against about 0.06 in the
  replicated runs;
- the GPU busy for 53.1 and 51.8 ms in all.

**What B removes:** the gather of 4.9 MB a rank, replaced by a gather of
256 bytes a rank, which is latency-bound at tens of microseconds. B also
replaces the argmax over the full logits with one over each rank's half,
plus a pick across ranks. So B should save close to the gather's whole
time, about 1.5 ms a step, and no more than about 1.8 ms.

| #   | item                                                                | band                                                 |
| --- | ------------------------------------------------------------------- | ---------------------------------------------------- |
| 1   | the session is called                                               | yes                                                  |
| 2   | the gather's kernel time per step, mean of ranks                    | each A run 1.2 to 2.0 ms; each B run at most 0.20 ms |
| 3   | GPU busy time saved per step (A mean less B mean)                   | 1.0 to 2.0 ms                                        |
| 4   | each B run is below the A run beside it in busy time, on both ranks | yes                                                  |
| 5   | step wall time saved over the clean pass                            | 0.5 to 2.5 ms                                        |
| 6   | served TPOT p50 saved (A's six runs less B's six)                   | 0.5 to 2.5 ms, and positive in both rounds           |
| 7   | served tok/s, B's mean over A's                                     | 1.01 to 1.05                                         |

**Where the bands come from:**

- **Item 2:** PR 109's 1.562 ms, with room for a host whose PCIe path
  is slower or faster.
- **Item 3:** centred on 1.5 ms. PR 109's two replicated runs differed by
  1.3 to 1.5 ms in busy time on the same host, so the band is wide. The A B B A
  order cancels the linear part of that drift, not all of it.
- **Items 5 and 6:** wider still. Step wall time moved by 5.3 ms between PR
  109's first and last step runs, and served TPOT spread 56.93 to 58.55 ms
  over its runs.
- **Item 7:** a 1.5 ms saving on a 57 ms step is about 1.027.

**The verdicts:**

- **Per step (primary):**
  - "saves GPU time" if the busy-time saving is at least 0.5 ms and item 4
    holds;
  - "no measurable saving" otherwise;
  - "not called" if setup, the tests, any step-run check or the token
    check fails.
- **Served (secondary):**
  - "faster served" if the TPOT saving is at least 0.5 ms and positive in
    both rounds;
  - "not measurably faster served" otherwise;
  - "not called" if the per-step verdict is, or if a round fails the
    gate's served checks.

The scorer is `bench/tp_local_argmax_summary.py`, frozen with this
prediction.

**What follows from a result:**

- **If it saves GPU time and is faster served,** a later PR may make the
  switch the default for greedy steps under tensor parallel, with its own
  review.
- **If not,** the switch stays off and the README says what was measured.
- **No vLLM claim** follows either way.

## Budget

- **Cap:** Control approved 1.0 session hours (2×T4) for this
  measurement. `SESSION_S` is 3,420 s (0.95 h). The backstop stops the
  session at 3,480 s whatever runs.
- **Worst case:** the backstop, the bundle's few seconds and Kaggle's own
  start and stop (6 to 7 s in recent sessions) come to about 3,500 s, 0.97
  session hours. Setup's steps share 900 s and time out past it.
- **Expected:** about 0.62 h:
  - setup 5.5 min (PR 109's download took 246 s);
  - tests 2.5 min;
  - four step runs of about 3.2 min (PR 109's took 2.9 to 3.3);
  - two rounds of about 8 min.
- **Pessimistic:** about 0.83 h:
  - setup 8 min;
  - tests 4 min;
  - step runs of 4.5 min, since a B run captures a second recording for
    each batch size;
  - rounds of 10 min.

  That is under `SESSION_S` by about a seventh, not by half. The approved
  cap leaves no more room. The step runs come first, so a session cut short
  loses the served rounds (the secondary verdict) before it loses the
  per-step result.

- **The week:** the hours come from what is left of this week's nanoserve
  share. The 7B row is closed and returned its 0.73 h.

## Risks

- **Graph memory:** a B run's graphs hold a second recording per batch
  size. If that runs a T4 out of memory, the run fails and the session is
  not called.
- **Measured only here:** NCCL's `all_gather_into_tensor` path and the real
  CUDA-graph ids recording are not exercised on CPU, only in this session.

## Addendum (2026-12-23, before the session, after Verifier 2's review)

The text above stays as pushed at `357da8c`. Nothing in the prediction,
the bands or the verdicts changes. These notes go with it:
- **The vocabulary:** the opening's "32 rows of 151,936 fp16 values" should
  read 152,064, Qwen2.5-7B's head (2 × 76,032 on two ranks). The 4.9 MB a
  rank already uses 152,064. 151,936 is the 0.5B's and 1.5B's head.
- **Why the served gate is not exact:** nanoserve served against itself is
  not token-identical, because served batches form by timing. In PR 109's
  session, only 25 of 66 pairs of nanoserve's own timed runs gave all 32
  texts identical, and the fewest was 30 of 32. In the replication the
  fewest was 29 of 32 (Verifier 2's count, through the scorer's own gate).
  So the served rounds keep PR 108's gate. The exact token check is in the
  step runs, where the batch is fixed.
- **Items 6 and 7 at their low ends:** a TPOT saving of 0.5 ms on a 57.5
  ms step is a tok/s ratio of about 1.009, a little under item 7's 1.01.
  The two items can split near their low ends, and are scored apart.
- **Two more risks:**
  - The step runs' token check compares four separate processes. It
    assumes one process gives the same greedy tokens as another at the
    same batch, which held on CPU and is not checked on a GPU before this
    session. A failure there leaves the session not called.
  - The prediction is frozen. Any later change is a dated addendum like
    this one, and the text as pushed stays a byte prefix of the file.
- **The replay counter:** a test now checks `alt_steps` by value with a
  stub graph on CPU (3 replays for 3 all-greedy steps of 5). The real
  recording is counted only in the session.

## The outcome (2026-12-23)

**Per step, the frozen verdict is "no measurable saving". Served, it is
"faster served".** The session ran at the cleared commit `4257aec` on
Kaggle's two T4s, kernel `nanoserve-tp-local-argmax` version 1. The scorer
(`bench/tp_local_argmax_summary.py`, `results/tp_local_argmax_t4/summary.json`)
called it:
- **The gate:** every check held.
  - The four step runs gave identical tokens.
  - The B runs took the local argmax on all 381 decode steps and replayed
    the ids-mode recording on each; the A runs on none.
  - Every head check passed, and the served texts passed the gate (31 and
    28 of 32 identical).
- **The tests:** 162 passed.
- **The kernel:** it ran 2,036.9 s, 0.57 session hours (2×T4), with every
  part returning 0 and no hard stop.

**The prediction held 3 of 7 items.**

| # | item | band | measured | held |
|---|---|---|---|---|
| 1 | the session is called | yes | yes | yes |
| 2 | the gather's kernel time | A 1.2 to 2.0 ms; B at most 0.20 ms | A 0.905 and 0.894 ms; B 0.020 and 0.019 ms | no |
| 3 | GPU busy time saved per step | 1.0 to 2.0 ms | 0.27 ms | no |
| 4 | each B run below the A run beside it | yes, both ranks | first pair 0.45 and 0.39 ms above; second 0.89 and 1.05 ms below | no |
| 5 | step wall time saved | 0.5 to 2.5 ms | 0.38 ms | no |
| 6 | served TPOT saved | 0.5 to 2.5 ms, positive in both rounds | 0.94 ms (0.74 and 1.14) | yes |
| 7 | served tok/s, B over A | 1.01 to 1.05 | 1.016 | yes |

**Served:**
- **TPOT p50:** B's six runs ranged 54.11 to 54.91 ms against A's 55.11 to
  55.81.
- **Tok/s:** B ranged 559.3 to 566.8 against A's 550.9 to 557.3.
- **Neither pair of ranges overlaps.** B was faster in both rounds, so in
  both orders.
- **Clocks:** GPU 0's mean clock over B's runs was lower than over A's
  (1,042 against 1,070 MHz), so clocks did not favour B.

**Per step, what the kernels show.** This reading is outside the scorer,
from the same files.
- **The gather fell from 0.90 to 0.02 ms a step.** On this host the full
  gather took 0.90 ms, not the 1.56 ms of PR 109's host, which is why item
  2 missed at its low end. Everything comparable matched PR 109's run with
  the split head: torch 2.15.0+cu132, the profiler's arguments, the gather
  kernel (`ncclDevKernel_AllGather_RING_LL`, 20 launches in the window),
  the driver (580.178.04) and the GPU topology (PHB). The all-reduce was
  faster here too: 5.0 to 6.4 ms a step across ranks and runs, against 6.2
  and 7.5 ms. The cause is not known.
- **What the switch removed:** "other" kernels fell by 0.06 ms and the
  argmax by 0.02 ms. In all, the kernels the switch changes cost 0.96 ms a
  step less in B.
- **Why the order-cancelled saving is 0.27 ms:** the kernels it does not
  change (GEMMs, attention, all-reduces) took 47.62 ms a step in the first
  A run, then 48.99, 49.39 and 49.40 in the three after it. The first run
  ran cooler: peak 68 °C in the first run, 76 °C in the second, 80 °C
  after. GPU 0's clock while busy was 1,193 MHz in the first run and 1,041
  to 1,097 after.
- **The later runs' clocks do not track their kernel times run by run:**
  the second run took 48.99 ms at 1,041 MHz, the third 49.39 ms at 1,097
  MHz. So the evidence supports "the first run ran cooler and faster", not
  a finer model of the drift.
- **The slowdown came after the first run, not as a straight line,** so the
  A B B A order did not cancel it. It left B's untouched kernels 0.68 ms a
  step slower than A's, and 0.96 less 0.68 is the measured 0.27.
- **What that reading suggests:** the switch saves close to the gather's
  cost on this host, about 0.9 ms of GPU time a step, which the served
  rounds' 0.94 ms of TPOT matches. That is an explanation, not the scored
  result.

**What changes:**
- **The switch stays off by default.** The frozen per-step verdict is "no
  measurable saving", and the prediction made a default change wait on both
  verdicts.
- **The README** states both verdicts with the served ranges.
- **A later attempt** should interleave the arms more finely, or warm the
  GPUs before the first step run, so a front-loaded drift cannot fall on
  one arm. That would be a new prediction and a new session.
