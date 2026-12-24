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

