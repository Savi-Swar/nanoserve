# D-P-1: replicating SimpleRL-Zoo's Qwen2.5-0.5B row, three seeds (two T4s)

SimpleRL-Zoo (arXiv 2503.18892v3, Table 1) trains Qwen2.5-0.5B with zero-RL
on MATH levels 1 to 4 and reports GSM8K 36.7 → 49.5 and MATH-500 15.8 →
34.4. Its baselines are greedy and its trained rows are sampled at
temperature 1.0 and top-p 0.95 (the table's caption). Session 2 trained the
same model on GSM8K, which the paper did not do for this model, so its
figures are ours, not a replication. This run trains on the paper's data
under the paper's prompt for this model, and scores both benchmarks under
both decodings, with three seeds (DECISIONS.md, D-P-1).

## The setup

What matches the paper:

- **Model:** Qwen/Qwen2.5-0.5B, the base model, at revision
  060db6499f32faf8b98477b0a26969ef7d8b9987 (session 2's).
- **Training data:** SimpleRL-Zoo's own release of MATH levels 1 to 4,
  `simplelr_abel_level1to4/train.parquet` in hkust-nlp/SimpleRL-Zoo-Data at
  revision 50ec8f09045e785fd20c13a508820e77cccb4211: 8,139 problems, its
  sha256 pinned in rl/data.py. Its "abel" variant is the one written with
  the simpler prompt, which the paper says it gives Qwen-2.5-0.5B (section
  2.1); the other variant uses the chat template.
- **Prompt:** that file's prompt, byte for byte: `Question:\n{question}\nAnswer:\nLet's think step by step.\n`.
  The same prompt is used to evaluate both benchmarks.
- **Reward:** 1 for a correct answer, 0 otherwise, with no format reward.
  The answer is the last `\boxed{}`, or the last number when there is none,
  compared after rl/tasks.py's MATH normalization.
- **Decoding of the scored rows:** greedy at steps 0 and 100, and sampled at
  temperature 1.0 and top-p 0.95, one sample per problem, at step 100.

What stays ours, because the paper's does not fit a T4 session: 64 prompts
by 8 rollouts a step against the paper's 1,024 prompts, so 100 steps see
6,400 problems, under one pass over the 8,139. Rollouts and evaluations
stop at 512 new tokens, against the paper's 8,192 in training and up to
16,000 in evaluation.

What stays ours by choice (D-A-3): Dr. GRPO normalization, learning rate
3e-6 (session 1's calibration), three seeds, and no KL term (the paper's
coefficient is 1e-4).

The run is session 2's in everything else: 100 GRPO steps at learning rate
3e-6 on nanoserve, trainer on GPU 0 and the engine on GPU 1, 64 prompts by
8 rollouts at temperature 1, seeds 0, 1 and 2 in one Kaggle session each,
at the same commit. Before training, each session runs a 2-step dry part
of the same arguments on a 2-layer model, which stops the session if it
fails.

MATH-500 is not in the training file: none of its 500 problems appears in
the 8,139 training questions after collapsing whitespace (checked on
2026-12-30 against HuggingFaceH4/MATH-500's test.jsonl).

## The prediction (frozen with bench/rl_dp1_summary.py)

Every figure is the three-seed mean, over each set's full size (1,319
GSM8K test problems, 500 MATH-500). The interval reported with it resamples
problems, each problem scored as the mean of its three seeds.

**Items:**

1. **GSM8K, greedy, step 100:** within [0.40, 0.54]. Session 2, which
   trained on GSM8K itself, reached 0.519 to 0.540; this run never sees a
   GSM8K problem.
2. **MATH-500, greedy, step 100:** within [0.22, 0.33]. Session 2 reached
   0.248 to 0.260 without MATH training.
3. **GSM8K, sampled, step 100:** within [0.33, 0.50]. Sampling at
   temperature 1.0 should cost a 0.5B model a few points against greedy.
4. **MATH-500, sampled, step 100:** within [0.18, 0.31].
5. **Training on MATH improves MATH-500:** every seed's greedy step-100
   MATH-500 is above its own step-0 95% interval.
6. **The base model, greedy, step 0:** GSM8K within [0.30, 0.42] and
   MATH-500 within [0.09, 0.19]. Under the boxed prompt session 2's base
   model scored 0.381 and 0.168. Without a request to box, a MATH answer
   that is not a number can only be read from a `\boxed{}` the model writes
   by itself, so MATH-500 may start lower.
7. **No seed collapses:** session 1's rule over steps 90 to 99, as session 2
   scored it.
8. **The sessions ran as planned:** seeds 0, 1 and 2 once each, at one
   pinned commit with a clean tree, tests passed, the train part returned
   0, exactly 100 steps, all six evaluations present (both sets greedy at
   steps 0 and 100, sampled at step 100), and the recorded arguments are the
   ones above (training set, prompt, reward, steps, learning rate, batch,
   token caps, sampling settings, full model).

**Verdict** (the finish line of D-P-1, on the sampled step-100 means):

- **"replicated SimpleRL-Zoo's Qwen2.5-0.5B row":** GSM8K at or above 0.495
  and MATH-500 at or above 0.344.
- **"short of SimpleRL-Zoo's Qwen2.5-0.5B row":** either is below. The gap
  is reported for each, with the differences above named as its candidates.
- **"not measured":** item 8 fails.

**Predicted verdict: "short of SimpleRL-Zoo's Qwen2.5-0.5B row."** Items 1 to
8 hold. MATH-500's band ends below 0.344, so the prediction is that 6,400
problems at 512 tokens do not reach the paper's MATH-500 figure.

Reported with the verdict whatever it is:

- every evaluation per seed, with its interval, mean length and boxed rate;
- whether the paper's two baselines (0.367 and 0.158) fall inside our
  step-0 intervals, which says whether our grader and prompt reproduce its
  starting point;
- the step time, completion length and reward per step.

## Budget

Each session is capped at 4.1 h (14,880 s): setup 20 min, tests 8 min,
the dry part 10 min and training 210 min. Training stops itself after
3.25 h (11,700 s), leaving 15 min of the cap for the step-100 evaluations.
The three seeds can use at most 12.4 h of a week's 15 h.

The expected use is less. Session 2's steps averaged 29 s of rollout and 40 s of
training (69 s in all) at 242 tokens a completion; MATH answers run
longer (session 2's MATH-500 evaluations averaged 356 to 420 tokens), so a
step here is put at 90 to 115 s, 100 steps at 2.5 to 3.2 h, and a session
at about 2.7 to 3.5 h with its setup (session 2's took 1.5 to 1.9 min with the
tests), dry part and evaluations. A seed that reaches the deadline before step 100 has
no step-100 evaluation, and the run is "not measured".

## Limits

- **One sixteenth of the paper's batch, and under one pass over its data.**
  A shortfall at 6,400 problems says nothing about the paper's run at its
  own scale; it is reported as ours.
- **512 tokens.** An answer still being written at 512 tokens scores 0,
  in training and in evaluation. The paper allows 16 times as many in
  training.
- **Our grader is not the paper's.** Item 6 and the reported baseline check
  say how far apart they start; they cannot say how far apart they grade a
  trained model.
- **One sample per problem** in the sampled evaluation, as the paper's
  evaluation runs it. A sampled score moves from run to run; the three
  seeds and the interval are what bound it.

## Corrections before the run (2026-12-30)

A verifier's read found these before any session ran. The text above
stays as pushed; where it differs, this section holds.

- **Budget.** The kernel's hard stop is 60 s after its session cap, at
  14,940 s, so a session can use up to 4.15 h, and the three seeds at most
  12.5 h of a week's 15 h. The text above rounds 14,880 s (4.133 h) down to
  4.1 h, and a cap rounds up. The ledger rows use 4.15 h.
- **The deadline.** Training's 11,700 s clock starts before the step-0
  evaluations and is checked after each step, so the step-100 evaluations
  have the 15 min above less up to one step. At the top of the step band,
  115 s, 99 steps and the step-0 evaluations take about 11,500 s; a step
  mean above about 116 s ends the run before step 100, and the run is
  "not measured".
- **Session 2's MATH-500 lengths** ran 355.8 to 420.4 tokens: 355 to 421,
  not 356 to 420.
- **Checks added; no band, item or verdict changed.** Item 8's six
  evaluations must each score the set's full size (1,319 and 500) and
  record the settings they ran at (greedy: temperature 0 and top-p 1;
  sampled: temperature 1.0 and top-p 0.95). rl.run now writes both into
  every evaluation record. A pooled mean needs the full set from all three
  seeds. The kernel stops a session whose dry part does not write its six
  evaluations (both sets greedy at steps 0 and 2, sampled at step 2) at
  those settings, before the train part starts.

## Two sessions failed before training, and the run restarts (2027-01-02)

Seeds 0 and 1 were pushed at 00:36Z at the old pin, commit
da32957dfd0bdceac5c05864d02e7c5764e97f0b. Both passed setup and the tests,
then stopped in the 2-step dry part with an exception at its first step.
They produced no training data: neither reached the train part, and the only
evaluations are the dry part's, of a 2-layer model. Seed 2 was not pushed.
**All three seeds run again at a new pin.** Both failed logs are kept in
results/rl_dp1_t4/failed_v1.

- **Cause:** a bug in rl/train.py. When every group of a step ties (its 8
  rollouts all score the same), no row trains and no loss is scaled. On CUDA
  the trainer then called the gradient scaler, which raises if it has never
  scaled anything. The dry part's 2-layer model tied every group at its first
  step. A full model could only hit this if every group tied from step 0 on.
- **Fix:** the trainer creates the scale at construction. A step that trains
  at least one row computes what it did before. A new test turns the scaler
  on for the CPU run and fails without the fix; the kernel's test part runs
  the same case on the card.
- **What changes:** the commit. Item 8's "once each, at one pinned commit" is
  read over the three new sessions. No band, item, verdict, setting or cap
  changes.
- **Order:** seed 0 is pushed alone, and seeds 1 and 2 only after it is past
  its dry part.
- **Budget:** the failed sessions stopped 5.0 and 5.3 min in, under 0.2 h
  together, on top of the 12.5 h above.
- **A limit of the dry part:** if its groups tie at both steps, it checks the
  rollouts, the optimizer step, the sync and the evaluations, but no backward
  pass.

### A training step where every group ties

It skips the forward and backward passes, and it still counts as one of the
100 steps. Its record is written with `rows_trained` 0 and its own reward and
length. The optimizer steps with zero gradients, so AdamW's moments decay and
can still move the weights, as they would had every row trained with zero
advantage; at step 0 they move nothing. This was the design before the fix
(rl/train.py's docstring), and the fix only keeps step 0 from crashing.

The scorer reads each step's number, reward, length and time, never
`rows_trained`, so the bands and items read the same whether or not such steps
happen. The outcome reports how many there were in each seed, counted from
steps.jsonl. Session 2, at this batch and learning rate on GSM8K, had none in
300 steps; its lowest step had 24 of 64 groups learning.

## Seed 0 ran out of GPU memory, and the run restarts again (2027-01-02)

Seed 0 was pushed alone at 01:28Z at the second pin, commit
be2ac00f150d98227031076161c98087779c93ec. It passed setup, the tests and the
dry part, trained 15 steps, and stopped at step 15 with a CUDA out-of-memory
error on the trainer's GPU, 25.5 min in. Seeds 1 and 2 were not pushed at
that pin. **All three seeds run again at a third pin.** The log and the step
records are kept in results/rl_dp1_t4/failed_v2.

- **What was seen:** its step-0 evaluations (0.375 on GSM8K, 0.146 on
  MATH-500) and the rewards of its 15 steps (0.062 to 0.359), with their
  lengths and times. It has no step-100 evaluation. The run is not scored,
  and no band, item, setting or scorer changed after it was seen.
- **Cause:** the trainer kept the full vocabulary's scores for every
  position of a micro-batch, prompt included, until the backward pass, so its
  memory grew with the longest prompt. GSM8K's training prompts, the only
  ones earlier sessions trained on, end at 231 tokens. MATH's reach 1,055,
  and 326 of the 8,139 are longer than any of GSM8K's. The problems each step
  draws are fixed by the seed: step 15 of seed 0 drew one of 850 tokens.
- **Every seed draws a longer one.** The longest prompt is 1,055 tokens in
  seed 0 (step 24) and seed 1 (step 73), and 914 in seed 2 (step 56).
  Counted by bench/rl_dp1_prompts.py from the pinned training file
  (results/rl_dp1_t4/prompt_lengths.json).
- **Fix:** the trainer scores only the completion tokens, which are the only
  ones the loss reads, in chunks that the backward pass recomputes. No
  setting changes, the micro-batch of 4 rows included. A test runs one step
  of the old code and the new on the same weights and completions, with
  prompts of 3 to 400 tokens, two groups that learn and two that tie. The
  loss agrees to a relative 1e-5, and each parameter's gradient to 1e-5 of
  its norm, in fp32 on the CPU.
- **A memory check before training:** the dry part's 2-layer model cannot
  see a memory limit. The kernel's test part now also runs the session's
  phases at full size with random weights, trainer and engine each on its own
  GPU and everything kept in memory as in the run: the rollouts and the
  training step on the batch with the longest prompt, with answers of up to
  512 tokens, then an evaluation that starts with the 64 longest evaluation
  prompts and fills the KV pool. That one runs greedily to 512 tokens, and
  with top-p sampling for 32: the sort's memory goes by the row, so 512 would
  add minutes and no memory. The check prints each GPU's peak and fails if
  less than a tenth of either is left free.
- **The kernel now stops when a test fails or is skipped.** Before this it
  printed a failure and trained anyway, for a session item 8 would have
  called "not measured". The memory check skips itself without two GPUs, so a
  skip stops the session too. The script's only other change is the next one.
- **Two time caps move, and the session's does not:** the tests' cap goes from
  8 to 16 min, and setup's from 20 to 12. The tests took 218 s in the failed
  session, and the memory check is put at 2 to 3 min more, about 400 s in all.
  That has not been timed on a GPU, and passing the cap stops the session, so
  the cap is now over twice the estimate. Setup took at most 1.5 min in the
  three failed sessions. Training's cap and deadline are as before.
- **What changes in the prediction:** the commit, again. Item 8's "once each,
  at one pinned commit" is read over the three new sessions. No band, item,
  verdict or setting changes.
- **Order:** seed 0 alone until it has passed the memory check and 20
  training steps, then seed 1, then seed 2.
- **Budget:** three sessions at the 4.15 h cap, 12.45 h, on top of the under
  0.7 h the three failed ones used.
- **Correction to the section above:** a full model would have crashed
  there if every group tied at step 0 alone, not "from step 0 on".

## The outcome (2027-01-02)

Run on Kaggle's two T4s on 2027-01-02, one session per seed, each at the
pinned commit e0f5a04a9d104eb1331b2783abcd8cde89579562 (tag rl-dp1-pin-3).
Verifier 2 cleared it before the first push. The scorer is the first pin's,
byte for byte.

- **results/rl_dp1_t4/seed0/, seed1/ and seed2/:** each session's raw
  output, plus the kernel log.
- **results/rl_dp1_t4/summary.json:** the frozen scorer's output over the
  three.

**Verdict: "short of SimpleRL-Zoo's Qwen2.5-0.5B row."** This is the predicted
verdict, and 8 of 8 items hold. Sampled at step 100, the three-seed means are:

| | Ours | 95% interval | The paper | Short by |
|---|---|---|---|---|
| GSM8K | 0.457 | 0.436 to 0.478 | 0.495 | 0.038 |
| MATH-500 | 0.276 | 0.244 to 0.310 | 0.344 | 0.068 |

Scores are shares of problems solved. A trained score is rounded down, the
base's score and the gap are rounded up, and intervals outward. The intervals
resample the problems, not the training seeds. Both of the paper's scores lie
above ours. One seed alone would not show that on GSM8K: seed 1's interval,
0.451 to 0.505, contains 0.495.

| Item | Measured (seeds 0, 1, 2) | Band or rule | Holds |
|---|---|---|---|
| 1. GSM8K, greedy, step 100 | 0.490 (0.485, 0.506, 0.477) | 0.40 to 0.54 | yes |
| 2. MATH-500, greedy, step 100 | 0.255 (0.222, 0.286, 0.258) | 0.22 to 0.33 | yes |
| 3. GSM8K, sampled, step 100 | 0.457 (0.447, 0.477, 0.446) | 0.33 to 0.50 | yes |
| 4. MATH-500, sampled, step 100 | 0.276 (0.248, 0.290, 0.290) | 0.18 to 0.31 | yes |
| 5. Training on MATH improves MATH-500 | greedy step 100: 0.222, 0.286, 0.258 | every seed above 0.176, the top of its step-0 95% interval | yes |
| 6. The base model, greedy, step 0 | GSM8K 0.376; MATH-500 0.146 | 0.30 to 0.42; 0.09 to 0.19 | yes |
| 7. No seed collapses, steps 90 to 99 | mean length 263, 328, 339 tokens; mean reward 0.409, 0.386, 0.397 against best 5-step means of 0.436, 0.409, 0.417 | length at least 30; reward at least half the best | yes |
| 8. The sessions ran as planned | seeds 0, 1 and 2 at one pinned commit with a clean tree, 182 tests passed in each, train part rc 0, 100 steps, all six evaluations over the full sets, the planned settings | every check | yes |

**The starting point agrees with the paper's.** Its baselines, 0.367 on GSM8K
and 0.158 on MATH-500, are both inside our step-0 intervals
(0.349 to 0.401 and 0.116 to 0.176). That points away from the prompt
and the base model's grading as the cause of the gap. It cannot show that the
two graders agree on a trained model.

**The candidates for the gap** are the differences the setup names: a
sixteenth of the paper's batch, 6,400 problems in all, and a 512-token limit
in training and evaluation; our choices of GRPO normalization, learning rate
and no KL term; and our grader on a trained model. This run does not
separate them.

**Every evaluation.** Each over the full set (1,319 GSM8K problems, 500
MATH-500). Length is in tokens; boxed is the share of answers in a `\boxed{}`.
Step 0 is the same base model in every seed.

| Set | Step | Decoding | Seed | Solved | 95% interval | Length | Boxed |
|---|---|---|---|---|---|---|---|
| GSM8K | 0 | greedy | 0 | 0.376 | 0.349 to 0.401 | 153 | 0.009 |
| GSM8K | 0 | greedy | 1 | 0.376 | 0.349 to 0.401 | 153 | 0.009 |
| GSM8K | 0 | greedy | 2 | 0.376 | 0.349 to 0.401 | 153 | 0.009 |
| MATH-500 | 0 | greedy | 0 | 0.146 | 0.116 to 0.176 | 276 | 0.428 |
| MATH-500 | 0 | greedy | 1 | 0.146 | 0.116 to 0.176 | 276 | 0.428 |
| MATH-500 | 0 | greedy | 2 | 0.146 | 0.116 to 0.176 | 276 | 0.428 |
| GSM8K | 100 | greedy | 0 | 0.485 | 0.458 to 0.513 | 159 | 0.996 |
| GSM8K | 100 | greedy | 1 | 0.506 | 0.479 to 0.533 | 272 | 0.973 |
| GSM8K | 100 | greedy | 2 | 0.477 | 0.451 to 0.505 | 259 | 0.978 |
| MATH-500 | 100 | greedy | 0 | 0.222 | 0.188 to 0.260 | 284 | 0.850 |
| MATH-500 | 100 | greedy | 1 | 0.286 | 0.246 to 0.326 | 359 | 0.786 |
| MATH-500 | 100 | greedy | 2 | 0.258 | 0.220 to 0.296 | 361 | 0.690 |
| GSM8K | 100 | sampled | 0 | 0.447 | 0.420 to 0.473 | 163 | 0.998 |
| GSM8K | 100 | sampled | 1 | 0.477 | 0.451 to 0.505 | 273 | 0.980 |
| GSM8K | 100 | sampled | 2 | 0.446 | 0.420 to 0.472 | 258 | 0.975 |
| MATH-500 | 100 | sampled | 0 | 0.248 | 0.210 to 0.286 | 277 | 0.866 |
| MATH-500 | 100 | sampled | 1 | 0.290 | 0.252 to 0.330 | 362 | 0.764 |
| MATH-500 | 100 | sampled | 2 | 0.290 | 0.252 to 0.332 | 358 | 0.724 |

**Training, by tens of steps** (seeds 0 / 1 / 2):

| Steps | Reward | Completion length, tokens | Step time, s |
|---|---|---|---|
| 0 to 9 | 0.175 / 0.171 / 0.201 | 272 / 328 / 342 | 62.8 / 68.5 / 75.2 |
| 10 to 19 | 0.314 / 0.329 / 0.334 | 370 / 382 / 352 | 79.2 / 82.9 / 77.8 |
| 20 to 29 | 0.347 / 0.337 / 0.354 | 317 / 343 / 316 | 71.1 / 78.8 / 73.9 |
| 30 to 39 | 0.358 / 0.349 / 0.363 | 269 / 347 / 327 | 66.9 / 76.3 / 75.8 |
| 40 to 49 | 0.366 / 0.350 / 0.374 | 287 / 344 / 338 | 69.2 / 73.5 / 77.0 |
| 50 to 59 | 0.387 / 0.364 / 0.350 | 296 / 340 / 327 | 67.3 / 71.5 / 74.6 |
| 60 to 69 | 0.385 / 0.374 / 0.381 | 285 / 316 / 334 | 63.6 / 68.2 / 73.1 |
| 70 to 79 | 0.390 / 0.388 / 0.357 | 278 / 304 / 339 | 66.7 / 73.4 / 75.6 |
| 80 to 89 | 0.384 / 0.380 / 0.397 | 295 / 321 / 331 | 65.2 / 67.2 / 73.3 |
| 90 to 99 | 0.409 / 0.386 / 0.397 | 263 / 328 / 339 | 62.7 / 73.5 / 73.5 |

**Read with care:**

- **Format and reasoning are not separated.** The share of greedy answers in a
  `\boxed{}` rose from 0.009 to 0.996, 0.973, 0.978 on GSM8K, and from 0.428 to
  0.850, 0.786, 0.690 on MATH-500, without a format reward. The grader
  reads the last number when nothing is boxed, but a MATH answer that is not a
  number scores only when boxed, so part of the gain may be format.
- **No step was all ties.** A step whose 64 groups are all right or all wrong
  trains on nothing. That happened in 0, 0, 0 of 100 steps; the fewest
  groups with a mix of right and wrong answers in any step was 19, 13, 16.
- **Three sessions failed before these,** on two bugs of ours in the trainer (the
  sections above). They took 0.61 h, and none reached a step-100
  evaluation or was scored.
- **Time:** the sessions ran 2.11, 2.29, 2.33 h by their kernel logs,
  against 2.7 to 3.5 h expected. Steps averaged 67.5, 73.4, 75.0 s, against
  90 to 115 s, and the slowest took 96.5 s.
- **Three seeds, one configuration,** as "Limits" says.
