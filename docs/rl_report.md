# RL post-training on two T4s with nanoserve's rollouts: a one-page report

**The question.** Can a from-scratch inference engine speed up RL
post-training of a small model on a free pair of T4s? What do 100 steps of
zero-RL buy on held-out math, and what do they change inside the model?

**The setup.** Qwen2.5-0.5B, the base model. GRPO with Dr. GRPO
normalization, no KL term and an exact-match reward, on GSM8K train
prompts: 64 prompts × 8 completions a step, sampled at temperature 1, at
most 512 new tokens. The learning rate is `3e-6`, the best of three in a
calibration, for 100 steps. Kaggle's two T4s: the trainer on one, nanoserve
on the other, with its weights updated in place after every step.
Evaluation is greedy on the full GSM8K test set (1,319 problems) and on
MATH-500. Every scored session pushed its prediction and a frozen scorer
first, was cleared by an independent review, and ran pinned to that commit.

## Results

**Held-out accuracy by step and seed** (session 2, three seeds; a seed's
step-100 GSM8K 95% interval is about 0.026 either side):

| Step | GSM8K, seeds 0 / 1 / 2 | GSM8K mean | MATH-500, seeds 0 / 1 / 2 | MATH-500 mean |
|---|---|---|---|---|
| 0 | 0.381 / 0.381 / 0.381 | 0.381 | 0.168 / 0.168 / 0.168 | 0.168 |
| 25 | 0.482 / 0.514 / 0.525 | 0.507 | 0.230 / 0.236 / 0.296 | 0.254 |
| 50 | 0.531 / 0.510 / 0.541 | 0.527 | 0.258 / 0.238 / 0.250 | 0.249 |
| 75 | 0.531 / 0.531 / 0.543 | 0.535 | 0.258 / 0.238 / 0.272 | 0.256 |
| 100 | 0.527 / 0.519 / 0.540 | 0.529 | 0.252 / 0.248 / 0.260 | 0.253 |

Every seed ends above 0.406, the top of the base model's 95% interval on
GSM8K. Most of the gain comes in the first 25 steps. MATH-500 rose
without any MATH training.

**Against the published row.** Not run yet. The replication of
SimpleRL-Zoo's Qwen2.5-0.5B row (DECISIONS.md, D-P-1) trains on MATH, as the
paper did; this section is written from its outcome. Session 2 trained on
GSM8K alone, so its figures above are not a replication.

**What RL changed inside the model** (session 4; seed 0 retrained, base
against trained weights). The question, asked before the run: does RL make
the answer decodable earlier, or only write it out better? The verdict is
"mixed": 8 of the 10 predicted items held.

- **Which layers moved:** every layer's weights moved by at most 0.135% of
  their norm, and the top quarter of layers holds 0.292 of the change,
  near the 0.25 of an even spread.
- **Decodable earlier? No.** Linear probes for "my greedy answer is
  correct", read at the last prompt token, beat shuffled-label controls in
  both models. But the depth where they near their peak moved from position
  13 to 14, with an interval of −2 to +1.
- **Where the newly solved problems are decided:** the trained weights of 3
  adjacent layers in the first half restore half of the 291 newly solved
  problems (0.534), against 0.377 to 0.477 for random sets of 3 layers. The
  prediction was a late window of 4 or more layers.
- **Read with the verdict (post hoc):** the retrain put 0.230 of its
  answers in a `\boxed{}`, against 0.961 for session 2's seed 0, at nearly
  the same accuracy (0.529 against 0.527). Session 5, predicted before its
  run, retrained under session 2's evaluation schedule: it boxed 0.967
  (GSM8K 0.519), and the reading held, 5 of 5 items: no shift (13 to 13),
  and half the gain from 2 first-half layers.

**Speed inside the loop** (session 1, interleaved in both orders on the same
weights; session 2's logs). Against Hugging Face `generate`, nanoserve's
rollouts ran 1.86x the tokens per second in the bench (1.71x to 1.91x per
round) and 1.74x in the loop. A GRPO step was 1.34x faster (73.0 s against
97.9 s), because the update is most of a step. The in-place weight sync
took 0.29 s, 0.4% of a step. Over session 2's 99 measured steps per seed,
sync medians were 0.289 to 0.290 s, and no step's sync took more than
0.59% of that step.

**Limits.** One model size. One task family, math, trained on GSM8K
alone. Three seeds for accuracy and one for the interpretability answers.
Rollouts capped at 512 tokens. T4s that ran at their power cap. The speed
ratios are against Hugging Face `generate`, not another engine.

**Where each figure comes from.** docs/rl_s1_t4.md, docs/rl_s2_t4.md,
docs/rl_s4_t4.md, docs/rl_s5_t4.md and docs/rl_dp3_systems.md, and their
committed results under results/. tests/test_rl_report.py maps every number on this page to
one of those files.
