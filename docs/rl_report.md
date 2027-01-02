# RL post-training on two T4s with nanoserve's rollouts: a one-page report

**The question.** Can a from-scratch inference engine speed up RL
post-training of a small model on a free pair of T4s? What do 100 steps of
zero-RL buy on held-out math, and what do they change inside the model?

**The setup.** Qwen2.5-0.5B, the base model. GRPO with Dr. GRPO
normalization, no KL term and an exact-match reward: 64 prompts × 8
completions a step, sampled at temperature 1, at most 512 new tokens.
Prompts come from GSM8K's training set unless stated. Learning rate `3e-6`,
the best of three tried; 100 steps. Kaggle's two T4s: the trainer on one,
nanoserve on the other, its weights updated in place every step.
Evaluation is on the full GSM8K test set (1,319 problems) and MATH-500,
greedy unless stated. Every scored session's prediction and scorer were
pushed before it ran.

## Results

**Held-out accuracy by step and seed** (session 2; a seed's step-100 GSM8K
95% interval is about 0.027 either side):

| Step | GSM8K, seeds 0, 1, 2 | GSM8K mean | MATH-500, seeds 0, 1, 2 | MATH-500 mean |
|---|---|---|---|---|
| 0 | 0.381, 0.381, 0.381 | 0.381 | 0.168, 0.168, 0.168 | 0.168 |
| 25 | 0.482, 0.514, 0.524 | 0.506 | 0.230, 0.236, 0.296 | 0.254 |
| 50 | 0.530, 0.510, 0.541 | 0.527 | 0.258, 0.238, 0.250 | 0.248 |
| 75 | 0.530, 0.530, 0.542 | 0.534 | 0.258, 0.238, 0.272 | 0.256 |
| 100 | 0.526, 0.519, 0.539 | 0.528 | 0.252, 0.248, 0.260 | 0.253 |

Every seed ends above 0.406, the top of the base model's 95% interval on
GSM8K. Most of the gain comes in the first 25 steps. MATH-500 rose
without any MATH training.

**Against the published row** (D-P-1, three seeds). SimpleRL-Zoo trained
the same base model on MATH. With its data file, prompt and sampling, 100
steps here fell short of its scores, as predicted:

| Sampled, three-seed mean | Ours | 95% interval | Paper |
|---|---|---|---|
| GSM8K | 0.457 | 0.436 to 0.478 | 0.495 |
| MATH-500 | 0.276 | 0.244 to 0.310 | 0.344 |

Greedy, GSM8K still rose from 0.376 to 0.490 and MATH-500 from 0.146 to
0.255; part of that may be answer format. The batch was a sixteenth of the
paper's and answers stopped at 512 tokens; this run does not separate the
causes of the gap. Its prompt differs from session 2's, so the base scores
do too, within each other's intervals.

**What RL changed inside the model** (session 4, seed 0 retrained). The
question: does RL make the answer decodable earlier, or only write it out
better? The verdict is "mixed": 8 of the 10 predicted items held.

- **Which layers moved:** every layer's weights moved by at most 0.136% of
  their norm, and the top quarter of layers holds 0.292 of the change,
  near the 0.25 of an even spread.
- **Decodable earlier? No.** Linear probes for "my greedy answer is
  correct", read at the last prompt token, beat shuffled-label controls in
  both models. But the depth where they near their peak moved from position
  13 to 14 (interval −2 to +1).
- **Where the newly solved problems are decided:** the trained weights of 3
  adjacent layers, 10 to 12, a window starting in the first half, restore
  half of the 291 newly solved problems (0.533), against 0.377 to 0.477 for
  random sets of 3. Predicted: 4 to 12 layers, starting at layer 12 or
  later.
- **Read with the verdict (post hoc):** the retrain put under 0.230 of its
  greedy step-100 GSM8K answers in a `\boxed{}`, against 0.960 for session
  2's seed 0. Session 5 retrained one that boxed 0.967 (GSM8K 0.519), and
  the reading held, 5 of 5 items: no shift (13 to 13), and half the gain
  from 2 first-half layers.

**Speed inside the loop** (session 1, both orders, same weights). Against
Hugging Face `generate`, nanoserve's rollouts ran 1.86x the tokens per
second in the bench (1.70x to 1.90x per round) and 1.73x in the loop. A GRPO
step was only 1.34x faster (73.0 s against 97.9 s), because the update is
most of a step. The in-place weight sync took 0.29 s, 0.4% of a step, and
never more than 0.59% of one in session 2.

**Limits.** One model size and one task family, math. Three seeds for
accuracy and one for the interpretability answers. T4s that ran at their
power cap. Speed compared only with Hugging Face `generate`.

**Sources.** docs/rl_s1_t4.md, docs/rl_s2_t4.md, docs/rl_s4_t4.md,
docs/rl_s5_t4.md, docs/rl_dp1_t4.md, docs/rl_dp3_systems.md and their
committed results; tests/test_rl_report.py maps every number here to one.
Our scores and speedups round down, at both ends of a range; base scores and
our costs round up; other ranges and intervals round outward.
