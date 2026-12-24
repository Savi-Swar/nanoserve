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
