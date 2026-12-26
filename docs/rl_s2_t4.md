# RL session 2: scored GRPO runs on GSM8K, three seeds (two T4s)

The first scored training runs of the RL post-training project
(docs/rl_plan.md, DECISIONS.md). Session 1 (docs/rl_s1_t4.md) measured the
engineering half and picked the learning rate; this session asks whether
our loop's zero-RL improves the base model's held-out accuracy, and by how
much, across three seeds.

The kernel is `scripts/kaggle_rl_s2.py`, run once per seed, each pinned to
one commit. The scorer is `bench/rl_s2_summary.py`, pushed with this
prediction and frozen with it.

## The setup

- **Hardware:** Kaggle, two T4s. The trainer is on GPU 0 (fp32 AdamW, fp16
  autocast); nanoserve's paged engine is on GPU 1, synced in place after
  every update.
- **Model:** Qwen2.5-0.5B (base) at revision
  060db6499f32faf8b98477b0a26969ef7d8b9987.
- **Data:** GSM8K train for prompts; GSM8K test (1,319) and MATH-500 (500)
  held out. The sha256s are pinned in rl/data.py.
- **Training, each seed:**
  - 100 GRPO steps at learning rate 3e-6, the rate session 1's frozen rule
    picked;
  - 64 prompts × 8 completions per step, temperature 1.0, top-p 1.0, at
    most 512 new tokens;
  - Dr. GRPO's normalizations, no KL, exact-match reward (D-A-2, D-A-3,
    D-A-4); one optimizer step per batch;
  - seeds 0, 1 and 2, one Kaggle session each.
- **Evaluation:** greedy, zero-shot, on nanoserve, GSM8K test and MATH-500
  at steps 0, 25, 50, 75 and 100 (D-M-3). Step 0 is each run's own base
  score.
- **The sampler-trainer gap** is logged every step (PR 119): the trainer's
  log-probs against the engine's sampling log-probs over the tokens it
  trains. It is measured, not corrected.
- **No checkpoints are saved.** Session 4 (interpretability) trains seed 0
  again with saves at the steps it needs (DECISIONS.md, D-E-4).

## The prediction (frozen with bench/rl_s2_summary.py)

**Items:**

1. **GSM8K after training:** the mean over the three seeds of the step-100
   greedy accuracy is within [0.45, 0.60]. The base model scored 0.381 in
   session 1. SimpleRL-Zoo (arXiv 2503.18892v3, Table 1) reports 36.7 →
   49.5 for Qwen2.5-0.5B, training on GSM8K and MATH. Session 1's
   calibration at 3e-6 raised sampled training reward from 0.17 at step 0
   to 0.60 over steps 20-29, and the base model's greedy GSM8K test score
   (0.381) is well above that step-0 sampled reward.
2. **Every seed improves:** each seed's step-100 GSM8K accuracy is above the
   upper end of its own step-0 95% interval.
3. **MATH-500 after training:** the mean over seeds at step 100 is within
   [0.14, 0.30]. We train on GSM8K only, and our checker is string equality
   after normalization, so transfer to MATH is uncertain in both
   directions. The base scored 0.168.
4. **The sampler-trainer gap is small and nonzero:** over every logged step
   of the three runs,
   - the median per-step mean absolute difference is within [0.001, 0.05]
     nats (a zero would point at a bug, not agreement: fp16 decode kernels
     and an fp16-autocast trainer forward don't round alike);
   - the median per-step k3 KL is at most 0.005;
   - the median share of tokens a 0.2 clip would touch is at most 0.02.
5. **No seed collapses:** session 1's rule over steps 90-99. A run
   collapses if its mean completion length there is below 30 tokens, or its
   mean training reward there is below half its best 5-step mean.
6. **The session ran as planned:** seeds 0, 1 and 2 each ran the pinned
   commit clean, passed the tests, ended the train part with rc 0, wrote
   100 steps, and recorded all five evaluations on both sets.

**Verdict:**

- **"zero-RL improves GSM8K in our loop":** items 1 and 2 hold.
- **"zero-RL improves GSM8K, outside the predicted band":** item 2 holds and
  item 1 does not.
- **"no reliable improvement":** item 2 fails.
- **"not measured":** fewer than three seeds recorded a step-100 GSM8K
  evaluation.

Items 3-6 are reported with the verdict whatever it is, with the
per-seed accuracies at every evaluation step, the seed spread at step 100,
the step times and completion lengths, and SimpleRL-Zoo's figures as
context, not as a like-for-like comparison.

## Budget

- **Per seed:** about 2.7 h expected:
  - setup and tests: session 1's ended 1.9 min into its session;
  - 100 steps at about 90 s each: session 1's 3e-6 run averaged 65.4 s
    over 30 steps, while its mean completion length fell from 200 tokens
    at step 0 to 140 at step 13, then grew to 246 at step 29. Lengths
    may keep growing;
  - five evaluation points at about 1.5 min each: session 1's base
    evaluation took 91 s for both sets.
- **Caps:** each session stops at 4.2 h; training stops itself after 3.75 h
  (DEADLINE_S), leaving room for the last evaluation. That allows steps
  averaging up to 130 s. A run cut short scores "not measured" or fails
  item 6; it is never re-run under the same prediction without an
  addendum.
- **Total:** about 8 h expected, 12.5 h at the caps, in the week starting
  12-26 (nanoserve's ~15 h). Each session's ledger row is logged before its
  push.

## Limits

- **Three seeds, one configuration.** The spread is across seeds of this
  run, not across hyperparameters.
- **GSM8K-only training.** SimpleRL-Zoo trains on GSM8K and MATH and
  decodes its RL rollouts at top-p 0.95; its numbers are context.
- **The gap is measured, not corrected.** Whether a truncated importance
  weight is worth adding is decided from item 4's figures, not before.
- **Greedy held-out evaluation only.** Sampled pass@k is not measured.

## Addendum (2026-12-24, before the pin, after Verifier 2's review)

The bands and items above are unchanged. Three rules are now stated
exactly, in the scorer and its tests:

- **Seeds:** "three seeds" means seeds 0, 1 and 2, each once. Three runs
  of one seed, or a repeated seed, score "not measured", and items 5 and 6
  are false.
- **One commit:** item 6 needs all three sessions to have run the same
  commit, the pinned one: a full 40-hex SHA, equal in every session.
- **The deadline after a slow setup:** training stops at 3.75 h, or
  earlier if setup ran long. The stop always leaves the train part's cap
  15 min after it for the last evaluation. The kernel records the deadline
  it used.

## Addendum (2026-12-24, after the pin): what SimpleRL-Zoo trained on

The bands, the items and the scorer are unchanged, and the pinned commit
is the one the sessions run. One statement above is wrong in two places
(item 1 and "Limits"): SimpleRL-Zoo did not train Qwen2.5-0.5B "on GSM8K
and MATH". The paper trains this model on its "Medium" split, MATH levels
1 to 4 alone; GSM8K is in its "Easy" split (arXiv 2503.18892v3, section
2.1 and appendix B.1). So its 36.7 → 49.5 on GSM8K is from a model that
never trained on GSM8K, and session 2, which trains on GSM8K alone, is
not a replication of that row. The paper's figures stay context for item
1's band, as "Limits" says. Verifier 3 found this on PR 123.


## The outcome (2026-12-26)

Run on Kaggle's two T4s on 2026-12-26, one session per seed, one at a time, each
at the pinned commit 836900a31ee4c78953521259021b34f39ea5193e (tag
rl-s2-pin), which Verifier 2 cleared before the first push.

- **results/rl_s2_t4/seed0/, seed1/ and seed2/:** each session's raw output,
  equal to its own bundle, plus the kernel log.
- **results/rl_s2_t4/summary.json:** the frozen scorer's output over the
  three; the scorer's bytes are the pin's.

**Verdict: "zero-RL improves GSM8K in our loop."** All six items hold.

| Item | Measured | Band or rule | Holds |
|---|---|---|---|
| 1. GSM8K at step 100, mean over seeds | 0.529 (seeds 0, 1, 2: 0.527, 0.519, 0.540) | 0.45 to 0.60 | yes |
| 2. Every seed improves | each seed's step-100 GSM8K is above 0.406, the top of its step-0 95% interval (0.355 to 0.406) | every seed | yes |
| 3. MATH-500 at step 100, mean over seeds | 0.253 (0.252, 0.248, 0.260) | 0.14 to 0.30 | yes |
| 4. Sampler-trainer gap, medians over 300 logged steps | mean absolute difference 0.00107 nats; k3 KL 1.1e-05; share outside a 0.2 clip 0 | 0.001 to 0.05; at most 0.005; at most 0.02 | yes |
| 5. No seed collapses, steps 90-99 | mean length 258, 209, 264 tokens; mean reward 0.623, 0.665, 0.644 against best 5-step means of 0.672, 0.701, 0.677 | length at least 30; reward at least half the best | yes |
| 6. The session ran as planned | seeds 0, 1 and 2, each at the pinned commit with a clean tree, tests passed (151 each), train part rc 0, 100 steps, all five evaluations on both sets | every seed | yes |

**Accuracy at every evaluation** (greedy; GSM8K test, 1,319 problems;
MATH-500, 500; step 0 is the same base model in every seed):

| Step | GSM8K, seeds 0 / 1 / 2 | GSM8K mean | MATH-500, seeds 0 / 1 / 2 | MATH-500 mean |
|---|---|---|---|---|
| 0 | 0.381 / 0.381 / 0.381 | 0.381 | 0.168 / 0.168 / 0.168 | 0.168 |
| 25 | 0.482 / 0.514 / 0.525 | 0.507 | 0.230 / 0.236 / 0.296 | 0.254 |
| 50 | 0.531 / 0.510 / 0.541 | 0.527 | 0.258 / 0.238 / 0.250 | 0.249 |
| 75 | 0.531 / 0.531 / 0.543 | 0.535 | 0.258 / 0.238 / 0.272 | 0.256 |
| 100 | 0.527 / 0.519 / 0.540 | 0.529 | 0.252 / 0.248 / 0.260 | 0.253 |

Most of the GSM8K gain comes in the first 25 steps: the mean over seeds
rises 0.126 by step 25 and 0.022 more by step 100. From step 50 on it
stays between 0.527 and 0.535. The seeds' spread at step 100 is
0.020.

**Read with care:**

- **Item 4 holds narrowly, at its floor.** The median per-step mean absolute
  difference, 0.00107 nats, is 0.00007 above the band's 0.001 floor.
  74 of the 300 steps fell below 0.001 (the lowest 0.00087), and the
  seeds' own medians are 0.00104, 0.00117, 0.00102. The floor was set to catch a
  zero gap, which would point at a bug. The other two parts hold with room:
  at most 0.008% of a step's tokens fell outside a 0.2 clip, and
  the largest single-token probability ratio was 1.43.
- **Steps 50 to 100 are not separable.** At this many problems a seed's
  step-100 GSM8K 95% interval is about 0.026 either side
  (seed 0: 0.500 to 0.554), wider than the mean's moves after step 50.
- **Format and reasoning are not separated.** The share of GSM8K answers
  in a \boxed{} rose from 0.09 at step 0 to 0.96, 0.93, 0.97 at step 100.
  The checker reads the last \boxed{}, else the last number, so unboxed
  answers already scored at step 0, but some of the gain may be answers the
  checker reads more reliably rather than better reasoning.
- **MATH-500 rose without MATH training,** 0.168 to 0.253. Item 3's
  band was set to allow a fall as well as a rise.
- **SimpleRL-Zoo is context, not a comparison.** Its 36.7 to 49.5 on GSM8K
  for this model is from training on MATH levels 1 to 4 (the addendum
  above); this session trained on GSM8K alone.
- **Time:** the three sessions spanned 2.04, 2.06, 2.21 hours by their kernel logs
  (6.30 in all), against about 2.7 expected each and the 4.2 cap.
  Steps averaged 66.9, 67.7, 72.8 s, against the 90 s the budget assumed.
- **Three seeds, one configuration,** as "Limits" says.
