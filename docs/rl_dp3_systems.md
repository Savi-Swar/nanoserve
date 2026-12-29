# The systems claim, measured inside training (D-P-3)

DECISIONS.md D-P-3 keeps RL session 1's in-loop result as the systems claim. Session 1 ran
nanoserve and Hugging Face `generate` in alternating blocks inside one training run, in both
orders. There, nanoserve's rollouts were 1.74x faster and its steps 1.34x faster (1.86x
faster rollouts in the separate bench), and the weight sync took 0.289 s, 0.40% of a step
(docs/rl_s1_t4.md, the outcome). Those ratios stay the claim.

Session 2 trained three seeds of 100 steps on nanoserve alone, so it has no Hugging Face
time and cannot re-measure a ratio. What it can show is whether nanoserve's side of the
claim holds over a run four times as long: the same sync time, and the same rollout cost.

## Method

- **Inputs:** only committed logs. Session 1's in-loop steps on the nanoserve arm
  (`results/rl_s1_t4/session/inloop/steps.jsonl`), and each session 2 seed's
  `results/rl_s2_t4/seed{0,1,2}/train/steps.jsonl`. `bench/rl_dp3_summary.py` reads them
  and writes `results/rl_dp3_systems/systems.json`, with each input file's sha256.
- **Same rollout settings:** both sessions sample 64 prompts × 8 completions per step, up to
  512 tokens, at temperature 1. Session 2 trains at 3e-6 instead of 1e-6, for 100 steps
  instead of 24, and loads no Hugging Face arm beside nanoserve.
- **What each field times** (`rl/train.py`, `Trainer.step`):
  - rollout: from sampling the prompts to the last completion;
  - sync: copying the updated weights into nanoserve;
  - step: rollout, update and sync together.

  Evaluations run outside `Trainer.step`, so no step includes them.
- **Rollout tokens per second** is kept completion tokens (after the stop cut) divided by
  rollout seconds, per step.
- **Steps used:** step 0 is left out, as session 1's scorer does. Session 1 has 11 such
  steps on the nanoserve arm; each session 2 seed has 99. The sync median uses the steps that
  trained at least one row; here that is every one.

## Result

<!-- dp3-table:begin -->
| Run | Steps | Sync s, median (range) | Sync share of the median step | Rollout tok/s, median (quartiles) | Step s, median (quartiles) | Completion length, median | Length vs tok/s, r |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Session 1, nanoserve arm | 11 | 0.289 (0.288 to 0.290) | 0.40% | 4,294 (3,831 to 4,519) | 72.7 (65.4 to 80.6) | 243 | 0.99 |
| Session 2, seed 0 | 99 | 0.290 (0.287 to 0.291) | 0.43% | 4,161 (3,944 to 4,328) | 66.8 (62.6 to 70.6) | 239 | 0.97 |
| Session 2, seed 1 | 99 | 0.289 (0.284 to 0.290) | 0.43% | 3,850 (3,687 to 4,108) | 67.1 (60.5 to 70.5) | 208 | 0.98 |
| Session 2, seed 2 | 99 | 0.290 (0.289 to 0.291) | 0.40% | 4,692 (4,506 to 4,833) | 71.9 (67.6 to 77.3) | 280 | 0.91 |
<!-- dp3-table:end -->

- **The weight sync holds.** In every seed of session 2 the median sync time equals session
  1's to within 0.001 s, and it is 0.40% to 0.43% of the median step. In steps 1 to 99, no
  step's sync took more than 0.59% of that step.
- **Rollout tokens per second is not a fixed engine rate.** Within each run it tracks the
  mean completion length step by step (r from 0.91 to 0.99). The seeds' medians differ for
  the same reason: seed 1 writes the shortest completions and has the lowest rate, seed 2
  the longest and the highest. Rollout time rises with length too, but less: within each run
  its r against the mean completion length is 0.81 to 0.96, and seed 2's median rollout
  (30.5 s, median length 280) takes 10.4% longer than seed 1's (27.6 s, median length 208)
  for completions 34.5% longer. The rates are reported here for completeness, not as a
  speed comparison between seeds or sessions.
- **No new ratio.** Session 2 times nanoserve only. The comparison with Hugging Face
  `generate` remains session 1's paired measurement.

## Limits

- Session 1's nanoserve arm has only 11 steps, so its quartiles are coarse.
- The sessions differ in learning rate and length, and session 1 kept a Hugging Face model
  loaded beside nanoserve. The table puts them side by side; it does not claim the
  sessions differ.
- Every number is from Kaggle 2xT4 sessions, on Qwen2.5-0.5B.

`python -m bench.rl_dp3_summary --check` confirms the JSON and the table match the logs;
`tests/test_rl_dp3_systems.py` pins every number in this page to the JSON.
