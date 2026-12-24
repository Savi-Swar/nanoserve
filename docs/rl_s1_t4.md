# RL session 1: nanoserve as the rollout engine inside a GRPO loop (two T4s)

The first GPU session of the RL post-training project (docs/rl_plan.md,
DECISIONS.md). It measures the engineering half before any scored training
run:

1. **Rollouts alone:** nanoserve's rollout throughput against Hugging Face
   `generate` on the same weights and the same sampling settings.
2. **Inside the loop:** GPU-seconds per GRPO step with each backend.
3. **The base model:** its greedy held-out accuracy, the step-0 point every
   later run is scored against.
4. **Calibration:** a learning-rate calibration on training reward only. It
   is exploratory and picks the rate session 2's scored runs will use, by a
   rule frozen here.

The kernel is `scripts/kaggle_rl_s1.py`, pinned to a commit. The scorer is
`bench/rl_s1_summary.py`, pushed with this prediction and frozen with it.

## The setup

- **Hardware:** Kaggle, two T4s (16 GB each, fp16; no bf16). The trainer is
  on GPU 0. The engines are on GPU 1: nanoserve's paged engine, and for the
  HF arm a second fp16 copy of the weights running stock `generate`.
  nanoserve switches its own model's attention implementation, so the arms
  never share a model.
- **Model:** Qwen2.5-0.5B (base) at revision
  060db6499f32faf8b98477b0a26969ef7d8b9987.
- **Data:** GSM8K train for prompts; GSM8K test (1,319) and MATH-500 (500)
  held out. The sha256s are pinned in rl/data.py.
- **Rollout settings, both arms:**
  - 64 prompts × 8 completions per step (512 rows);
  - temperature 1.0, top-p 1.0, at most 512 new tokens;
  - stop at EOS or at the next "Question:" (rl/rollout.py, the same cut on
    both arms).
- **HF arm:** one `generate` call for all 512 rows, left-padded, with its
  `stop_strings` set to the same stop texts. TRL's GRPOTrainer, without
  vLLM, likewise generates a step's completions in one batched `generate`.
- **nanoserve arm:**
  - 24,000 KV blocks of 16 tokens, enough for every row at once with each
    row reserving prompt + 512 tokens;
  - finished rows leave the batch;
  - every 8 steps, rows that wrote a stop text are evicted.
- **Training:**
  - GRPO with Dr. GRPO's normalizations (D-A-2) and no KL (D-A-3);
  - exact-match reward (D-A-4);
  - AdamW, fp16 autocast with a gradient scaler;
  - gradient checkpointing; micro-batches of 4 rows;
  - in-place weight sync into every engine after every update (rl/sync.py).

## The parts

1. **base:** greedy evaluation of the base model, GSM8K test and MATH-500,
   on nanoserve.
2. **bench:** a warm-up of full-size batches with the arms alternating, for
   300 s (recorded, not measured). Then 6 rounds. Each round draws 64 new
   prompts and runs the arms nanoserve, HF, HF, nanoserve on them, each
   from the same seed.
3. **inloop:** 24 GRPO steps at learning rate 1e-6.
   - The backend alternates in blocks of 3 steps: nanoserve (steps 0-2), HF,
     HF, nanoserve, nanoserve, HF, HF, nanoserve (steps 21-23).
   - Both engines are synced after every update.
   - A step's time is its rollout, its update, and the sync into the engine
     that served it. The other engine's sync is recorded apart.
4. **calib:** three runs of 30 steps on nanoserve at learning rates 1e-6,
   3e-6 and 1e-5. Training reward only; no held-out set is read.

## The prediction (frozen with bench/rl_s1_summary.py)

**Items:**

1. **Base GSM8K:** greedy accuracy on all 1,319 test problems is within
   [0.30, 0.42]. SimpleRL-Zoo (arXiv 2503.18892v3, Table 1) reports 36.7
   greedy for Qwen2.5-0.5B. The Qwen2.5 report (arXiv 2412.15115, Table 5)
   reports 41.6 four-shot. A local check of this template on 100 test
   problems gave 0.35.
2. **Base MATH-500:** greedy accuracy is within [0.05, 0.22]. SimpleRL-Zoo
   reports 15.8, and our checker is stricter: string equality after
   normalization, not symbolic.
3. **Rollout speed, primary:** per round, the ratio R is nanoserve's
   completion tokens/s (the mean of its two batches) over HF's (the mean of
   its two). The median R over the 6 rounds is at least 1.5 (band [1.5,
   6.0]). Every nanoserve batch is faster than every HF batch (the ranges
   don't overlap). It holds in each order: the median of pos-0/pos-1
   ratios and the median of pos-3/pos-2 ratios are each at least 1.5.
4. **Same outputs, statistically:**
   - pooled over the measured rounds, HF's mean completion length per row
     is within [0.90, 1.10] of nanoserve's;
   - the exact-match accuracies of the two arms' completions differ by at
     most 0.05.
5. **In the loop:**
   - over steps 1-23 (step 0 excluded as the first), the mean step time on HF
     steps over the mean on nanoserve steps is within [1.2, 3.0];
   - the same ratio for the rollout phase alone is at least 1.5.
6. **Weight sync:**
   - the median time to sync the serving engine is at most 2.0 s;
   - it is at most 5% of the median nanoserve step time.
7. **The session ran as planned:** every part ends with rc 0, the tests
   pass, and the bench and inloop parts write every record (24 bench
   records, 24 steps).

**Verdict:**

- **"nanoserve speeds up the loop":** items 3 and 5 hold.
- **"faster rollouts, not a faster loop":** item 3 holds and item 5 does not.
- **"no speedup":** item 3 fails.

Items 1, 2, 4, 6 and 7 are reported with the verdict whatever it is.

**Calibration rule (exploratory, frozen):** for each learning rate, take the
mean training reward over steps 20-29.

- **Collapse:** a rate collapses if its mean completion length over those
  steps is below 30 tokens, or its reward there is below half its best
  5-step mean.
- **Pick:** session 2 uses the rate with the highest mean reward among the
  rates that didn't collapse. A rate within 0.01 of a lower rate's reward
  loses to the lower rate.
- **Fallback:** if all collapse, session 2 uses 1e-6.

## Budget

- **Cap:** at most 5.6 session hours (2×T4), and the kernel stops itself at
  SESSION_S.
- **Expected:**
  - setup and tests, 0.3 h;
  - base evaluation, 0.2 h;
  - bench, 0.5-0.9 h;
  - inloop, 0.6-1.2 h;
  - calibration, 1.5-2.5 h.
- **Weekly share:** nanoserve has used ~7.0 of its ~15 weekly hours this
  week (notes/kaggle-gpu-ledger.md). The cap keeps it within the share.
- **Unused hours:** returned to the pool and logged.

## Limits

- One session on one host pair. The speed ratio is for this model, this
  configuration and Kaggle's T4s.
- The HF arm is stock `generate` with its default attention (sdpa) and no
  compilation. It's the default path, not the fastest HF configuration.
- The base-model score comes from one greedy decode. The published numbers
  use their own prompts and checkers, so they are context, not a like-for-like
  comparison.

## Addendum (2026-12-24, before any run, after Verifier 2's review of PR 117)

Nothing above is edited. The scorer (bench/rl_s1_summary.py) changes with
this addendum, and each rule below is pinned by a test in
tests/test_rl_s1_t4.py.

1. **Item 3's band gates.**
   - Item 3 needs the median R within [1.5, 6.0], not only at least 1.5.
   - A median above 6.0 fails item 3, and the verdict is "out of band": an HF
     arm that slow would point at a broken arm, not a result.
2. **An inloop run cut short:** if the part ends without a step on each
   backend (after step 0), items 5 and 6 are False. The scorer no longer
   divides by zero there.
3. **The calibration rule reads strictly.**
   - A rate loses if its reward is within 0.01 of the reward of *any* lower
     rate that did not collapse, so near-ties chain down. Rewards of 0.300,
     0.305 and 0.312 pick 1e-6: 3e-6 is within 0.01 of 1e-6, and 1e-5 is
     within 0.01 of 3e-6.
   - The pick is the highest reward among the rates that lose to none.
   - Collapsed rates take no part in the comparison.
   - A run that didn't record every one of steps 20-29 counts as collapsed.
   - The runs go in the order 1e-6, 3e-6, 1e-5, so the session cap cuts the
     highest rate first.
4. **Verdicts for incomplete parts:**
   - fewer than 6 complete bench rounds (a crash, an out-of-memory error, the
     cap) is "not measured", never "no speedup";
   - item 3 holding with the inloop part incomplete or off its schedule is
     "faster rollouts; the loop not measured".
5. **The trainer changed after the prediction was pushed.** The change makes
   skipping zero-advantage rows exact (rl/train.py; tests/test_rl_train.py
   checks the gradient against one written out by hand).
   - The optimizer steps every step, with zero gradients where nothing
     trained.
   - Every engine is synced every step.
   - With a KL term, every row trains.
   - Per-row means divide by every row.

   Session 1 runs beta 0 with Dr. GRPO's normalizer. Its updates are
   unchanged, except that a step where no group learns now advances AdamW as
   training every row would. A step's sync is in its time on every step; item
   6's median still counts only steps that trained rows.
6. **More limits:**
   - **The sampler-trainer gap goes uncorrected.** The loss's "old" log-probs
     are the trainer's own recompute, so the importance ratio is exactly 1
     and the clip never engages. The engine samples in fp16 with its own
     kernels, from a distribution equal to the trainer's only up to numerics,
     and that gap is neither corrected nor measured (DECISIONS.md, D-A-2).
     The calibration picks a learning rate under that gap.
   - **GPU 1 memory is tight; nothing has run on a GPU yet.**

     | What | GB |
     |---|---|
     | two fp16 weight copies | 2.0 |
     | nanoserve's KV pool (24,000 blocks × 16 tokens × 12,288 bytes) | 4.7 |
     | HF's KV at 512 rows × (longest prompt in the batch, at most 231 tokens on GSM8K train, + 512) | up to 4.7 |
     | HF's decode transients (fp32 scores for 512 rows) | about 0.8 |
     | **peak** | **about 12-12.5, of a T4's ~15** |

     HF's prefill of 512 rows keeps only the last position's logits, and its
     prefill transients (about 3.5 GB) come before its KV has grown. An
     out-of-memory error ends the part with a nonzero rc, which is item 7
     False and "not measured" by rule 4.

### Note on the addendum (2026-12-24, before any run)

**Readings and changes.** Two of the rules above are readings of the
frozen text:
- rule 3's chain-down reading of "within 0.01 of a lower rate's reward";
- rule 1's gate at 6.0, which "band [1.5, 6.0]" permits.

The rest are changes made before the run, not readings:
- rule 1's "out of band" verdict;
- rule 2's handling of a run cut short;
- rule 3's gap-fills (collapsed rates take no part; an incomplete run
  counts as collapsed);
- rule 4's verdicts ("not measured"; "the loop not measured").

**Memory, more precisely:**
- **Left out of the table:**
  - the CUDA, cuBLAS and Triton context, about 0.4 GB, which puts the decode
    peak near 12.6 GB;
  - the caching allocator's fragmentation from HF's per-step cache growth,
    which can hold reserved memory 0.5-1.5 GB above allocated.
- **Now recorded:** the bench part records each batch's allocated and
  reserved memory, and their peaks, on the rollout device (rl/run.py). The
  scorer reports each arm's highest reserved peak without scoring it.
- **Allocator settings:** left at their defaults.

## The outcome (2026-12-24)

Nothing above is edited.

**The run:**
- **Commit:** the session ran 4db1d7e0, the head Verifier 2 cleared. Main's
  rl/, bench/rl_s1_summary.py and scripts/kaggle_rl_s1.py are the same bytes.
- **Hardware and time:** Kaggle, two T4s, 2.75 session hours (the kernel log
  runs from 1.2 s to 9,900.0 s). That is under the 3.1-5.1 h expected and the
  5.6 h cap.
- **Health:** every part ended with rc 0, and the tests passed (118).
- **Files:** the raw output is in results/rl_s1_t4/session/ and equals the
  kernel's own bundle. The scorer's output is results/rl_s1_t4/summary.json,
  from `python -m bench.rl_s1_summary results/rl_s1_t4/session`.

**Verdict: "nanoserve speeds up the loop."** All seven items hold.

| Item | Predicted | Measured |
|---|---|---|
| 1. Base GSM8K | [0.30, 0.42] | 0.381 (95% CI 0.355 to 0.406) on 1,319 problems |
| 2. Base MATH-500 | [0.05, 0.22] | 0.168 (95% CI 0.136 to 0.200) on 500 problems |
| 3. Rollout speed | median R in [1.5, 6.0], ranges apart, each order at least 1.5 | median R 1.86, from 1.71 to 1.91 per round. nanoserve's batches ran 3,320 to 3,641 tok/s and HF's 1,813 to 1,958. The order medians are 1.86 and 1.86 |
| 4. Same outputs | length ratio in [0.90, 1.10], accuracy gap at most 0.05 | length ratio 1.025 (HF 187.3 tokens a row, nanoserve 182.8); accuracy 0.169 (HF) and 0.168 |
| 5. In the loop | step ratio in [1.2, 3.0], rollout ratio at least 1.5 | step ratio 1.34 (97.9 s on HF steps, 73.0 s on nanoserve steps); rollout ratio 1.74 (50.2 s and 28.9 s) |
| 6. Weight sync | median at most 2.0 s and at most 5% of the median nanoserve step | 0.29 s, 0.4% |
| 7. Ran as planned | every rc 0, tests pass, every record | every rc 0, 118 tests passed, 24 bench records, 24 steps |

**Reading it:**
- **The update is most of a step.**
  - A nanoserve step spent 43.8 s on its update and 28.9 s on its rollout. An
    HF step spent 47.4 s and 50.2 s.
  - So a 1.74x faster rollout gives a 1.34x faster step. The GPU time per step
    (both T4s) is 0.041 h on nanoserve and 0.054 h on HF.
- **The 3.6 s gap in update time goes with rows trained.**
  - HF's steps trained more rows: 368.7 a step against 337.5. A step trains
    the 8 rows of every group whose rewards differ, so the count depends on
    the policy at that point in the run and on the backend's own samples.
  - Update time per trained row was 0.129 s on HF steps and 0.130 s on
    nanoserve steps. Each figure is the arm's total update time over its
    total rows trained, across steps 1-23.
  - The backend alternates in blocks of 3 steps, so each arm trains through
    different stretches of the run. The session doesn't separate the
    policy's state from the backend.
- **The rollout ratio in the loop (1.74) is below the bench's (1.86).**
  - Rows in the loop were longer: 240.5 tokens on HF steps and 235.9 on
    nanoserve steps, against 187.3 and 182.8 in the bench.
  - The policy also changed under the loop. The session doesn't separate
    the two.
- **GPU 1 ran at its power cap.**
  - Over the whole bench part, model loading and warm-up included, it
    reported the software power cap in 1,100 of 1,206 one-second samples.
  - The median clock was 960 MHz, at a median 64.8 W of the 70 W power limit
    nvidia-smi.log shows.
  - Both arms ran under the cap, interleaved, so the ratio is for a
    power-capped T4.
- **Memory on GPU 1 stayed under the limit.**
  - Peak reserved memory was 12.87 GB, the same in every batch, since both
    engines stay resident.
  - Peak allocated memory was 6.99 GB in nanoserve batches and 11.03 to
    11.22 GB in HF batches.
  - The addendum's estimate of about 12.6 GB was close. No out-of-memory
    error occurred.

**Calibration (exploratory; training reward only; one seed per rate):**

| Learning rate | Reward, steps 20-29 | Best 5-step mean | Mean length, steps 20-29 | Collapsed |
|---|---|---|---|---|
| 1e-6 | 0.555 | 0.581 | 177.8 | no |
| 3e-6 | 0.603 | 0.636 | 231.3 | no |
| 1e-5 | 0.458 | 0.552 | 257.8 | no |

- **The frozen rule picks 3e-6.** It beats 1e-6 by 0.047, more than 0.01.
  Session 2 uses 3e-6.
- **All three rates raised training reward from 0.17 at step 0.**
  - At 1e-5, reward fell to 0.04 at step 1, with a mean length of 63 tokens.
    It recovered at step 2 and ended lowest.
  - At 3e-6, the mean length fell to 140 at step 13 and rose to 246 at
    step 29.
- **Training reward is not a held-out score.** It is exact-match accuracy on
  the step's own prompts, sampled at temperature 1. The step-0 reward (0.17)
  and the greedy held-out GSM8K accuracy (0.381) measure different things.

**Limits the run adds:**
- **The calibration is thin.** It is one session with one seed per rate, and
  it reads no held-out set.
- **The sampler-trainer gap is still unmeasured.** The engine returns no
  sampling log-probs. Adding them comes before session 2.
- **Session 2 hasn't started.** It waits for the weekly Kaggle reset on 12-26.
