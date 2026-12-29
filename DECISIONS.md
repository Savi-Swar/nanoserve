# RL post-training decisions

Each key choice below has a proposed default (what the code does), the alternatives
considered, and a one-line reason. Work proceeds on the defaults. Savi owns these calls: each
has a sign-off line. A changed call is recorded here with its date. If it touches a frozen
prediction, it also goes in a dated addendum to that prediction, never an edit.

Decisions are numbered `D-<area>-<n>`. Budget figures are Kaggle T4 session hours from
nanoserve's ~15 h weekly share (`notes/kaggle-gpu-ledger.md`).

---

## Scope and ownership

### D-S-1 Where the code lives: `rl/` inside the nanoserve repo

- **Default:** a new `rl/` package in Savi-Swar/nanoserve, covered by the same CI, gates and
  Verifier 2. The trainer imports `server/` directly.
- **Alternatives:** (a) a separate repo (`nanoserve-rl`) that pins a nanoserve commit; (b) a
  fork of an RL framework (TRL, OpenRLHF, verl) with nanoserve plugged in.
- **Why:** weight sync from trainer to engine has to touch engine internals: merged
  projections, CUDA-graph buffers, the prefix cache. One repo keeps that change and its tests
  in one reviewed diff.
- Savi: ______

### D-S-2 We write the GRPO loop; no black-box trainer

- **Default:** a GRPO loop of a few hundred lines in `rl/grpo.py`, written and tested here:
  rollout, reward, group advantage, policy loss, optional KL, optimizer step, weight sync.
  Every term is unit-tested against a hand-computed example.
- **Alternatives:** TRL's `GRPOTrainer`; verl; OpenRLHF.
- **Why:** Savi has to defend every line in an interview. The systems question (rollouts
  from a separate engine plus weight sync) is the part those trainers hide. TRL's trainer
  stays useful as a reference for checking our loss on a fixed batch.
- Savi: ______

### D-S-3 If the T4 budget can't cover all three phases, cut in this order

- **Default:** do (1) the engineering measurement and (2) the main RL run first, then (3) the
  interpretability phase. When the budget runs short, cut in this order:
  1. extra seeds beyond 3;
  2. the reward-design ablation's third arm;
  3. the SAE, keeping the linear probes.

  Each cut is written here with the hours that forced it.

- **Alternatives:** cut the interpretability phase entirely; cut the engineering half to a
  bench-only number.
- **Why:** the headline needs a held-out gain with error bars and a measured in-loop speedup.
  Probes need only forward passes over saved checkpoints and cost little GPU.
- Savi: ______

## Model and task

### D-M-1 Model: Qwen2.5-0.5B base, zero-RL

- **Default:** Qwen/Qwen2.5-0.5B (base), trained from the base checkpoint with no SFT, as in
  the zero-RL papers we compare against. Full-parameter training.
- **Alternatives:**
  - Qwen2.5-0.5B-Instruct (a stronger start, but no published zero-RL baseline at this size);
  - Qwen2.5-1.5B (the published runs where 0.5B fails, e.g. Countdown, but full-parameter
    training with Adam doesn't fit one 16 GB T4 in fp16 mixed precision);
  - LoRA on 1.5B.
- **Why:** it's the size where published baselines exist and full-parameter GRPO fits one T4
  (see D-E-2). Starting from base makes "what did RL change" a clean comparison.
- Savi: ______

### D-M-2 Training task: GSM8K train; Countdown as the second task if budget allows

- **Default:** GSM8K's train split (7,473 problems), rewarded by the exact final answer.
  Countdown (TinyZero's task) runs second, only after the GSM8K run lands.
- **Alternatives:** the MATH train split (harder; 0.5B gains are small); a GSM8K + MATH
  mix as in SimpleRL-Zoo; code with unit tests.
- **Why:** GSM8K has a published 0.5B zero-RL number to match and a reward with no judge.
  Countdown is the canonical "does RL teach search" task, and TinyZero reports where small
  models fail on it.
- **Correction (2026-12-24):** SimpleRL-Zoo's Qwen2.5-0.5B row did not train on a GSM8K +
  MATH mix. It trained on the paper's "Medium" split, MATH levels 1 to 4 alone; GSM8K is
  in its "Easy" split (the paper's section 2.1 and appendix B.1). So the published 0.5B
  GSM8K number comes from a model that never trained on GSM8K. The default above stands.
- Savi: ______

### D-M-3 Held-out evaluation: GSM8K test (1,319) and MATH500, greedy, read at fixed steps

- **Default:**
  - **Benchmarks:** GSM8K test, all 1,319 problems, and MATH500, both scored by the same
    answer checker as training.
  - **Decoding:** greedy, zero-shot, with the training prompt template.
  - **Schedule:** evaluated on the base model and at fixed step checkpoints chosen before the
    run.
  - **Error bars:** a problem-level bootstrap (2,000 resamples, fixed seed) within a run, and
    the spread across seeds between runs.
  - **The published-baseline comparison** also reports the papers' own evaluation setting
    where it differs.
- **Alternatives:** sampled pass@k; few-shot evaluation; a dev split carved from GSM8K train
  for checkpoint selection.
- **Why:** greedy zero-shot on the full test sets is the setting the zero-RL papers report.
  Fixing checkpoints in advance removes best-checkpoint selection on the test set.
- **Baselines named:** SimpleRL-Zoo, arXiv 2503.18892v3, Table 1, Qwen2.5-0.5B (checked
  against the paper's own HTML on 2026-12-24):
  - GSM8K 36.7 greedy base, 49.5 after zero-RL;
  - MATH500 15.8 to 34.4.

  Their RL rows decode at temperature 1.0 and top-p 0.95, and they train on GSM8K + MATH.
  Our evaluation is greedy for both checkpoints.
- **Correction (2026-12-24):** "they train on GSM8K + MATH" is wrong for this row. The
  paper trains Qwen2.5-0.5B on its "Medium" split, MATH levels 1 to 4 alone (section 2.1,
  appendix B.1). It also evaluates with up to 16K generated tokens and a simpler prompt
  for this model.
- Savi: ______

## Algorithm

### D-A-1 Group size 8, 64 prompts per step (512 rollouts)

- **Default:** G = 8 samples per prompt; 64 prompts per step; temperature 1.0, top-p 1.0;
  max 512 new tokens.
- **Alternatives:** G = 4 or 16; 128 prompts per step; temperature 0.7.
- **Why:** G = 8 is the common setting at this scale and gives nonzero advantage on most
  prompts at 0.5B's accuracy. 512 rollouts fill one engine batch with KV room on a T4.
- Savi: ______

### D-A-2 Advantage and loss normalization: Dr. GRPO

- **Default:**
  - **Advantage:** reward minus the group mean, without dividing by the group standard
    deviation.
  - **Loss:** summed over tokens and divided by a constant (max length × rollouts), not by
    each sequence's length.
  - *(2026-12-24, after Verifier 2's review of PR 117: the next three bullets replace "the
    importance ratio is 1 up to sampler-trainer numerical mismatch" and "clipping kept for
    the mismatch". The normalizations above are unchanged.)*
  - **Updates:** one optimizer step per rollout batch. The "old" log-probs are the trainer's
    own recompute (detached, from the same forward pass), not the engine's sampling
    log-probs, so the importance ratio is exactly 1.
  - **Clipping:** at 0.2. It never engages at one update per batch, and is kept only so
    several updates per batch would be a one-line change.
  - **Sampler-trainer mismatch:** the engine (fp16, its own kernels) samples from a
    distribution that equals the trainer's only up to numerics, and nothing corrects for it.
    The rollouts are treated as on-policy. Correcting it would mean the engine returning
    its sampling log-probs and a truncated importance weight. The rollouts don't return
    those log-probs yet, so the gap is unmeasured; adding them is a follow-up before
    session 2.
  - *(2026-12-24, after session 1, PR 118: the gap is now measured, still not corrected.)*
    The paged engine records each sampled token's log-probability under the distribution
    it drew from (`SamplingParams.logprobs`; server/batched.py). The trainer asks for them
    and logs the gap per step over the tokens it trains (`extra.sampler_gap` in the step
    log, rl/train.py):
    - the mean and mean absolute difference of trainer minus engine log-probs, and the
      largest;
    - KL(engine ‖ trainer) by the k3 estimator;
    - the largest importance ratio, and the share of tokens a 0.2 clip would touch.

    The gap is measured only at temperature 1 with no nucleus, where both sides describe
    one distribution. Whether to correct it (a truncated importance weight) is decided
    from session 2's logged gap, not before.
- **Alternatives:** original GRPO (std-normalized, length-normalized); several PPO epochs per
  batch.
- **Why:** Dr. GRPO shows that both normalizations bias training toward longer wrong answers
  and easy or hard prompts. One step per batch keeps the loop simple to defend.
- Savi: ______

### D-A-3 KL to the reference model: off

- **Default:** β = 0. No reference model is kept.
  - *(2026-12-24: this line said the KL to the base model is "logged every eval"; no code
    computes it yet. It's planned with the session-2 evaluations, on saved checkpoints
    against the base model, before that session's prediction is pushed.)*
- **Alternatives:** β = 1e-3 or 1e-4 with the k3 estimator, as in DeepSeekMath and some
  zero-RL runs.
- **Why:** recent zero-RL work drops the KL term with no loss in accuracy, and keeping it
  costs a reference forward pass (about 15% of a step) plus 1 GB on the trainer GPU. If the
  run collapses or reward-hacks, β = 1e-3 is the first fix, recorded here.
- Savi: ______

### D-A-4 Reward: exact final-answer match, 1 or 0

- **Default:** the reward is 1 if the extracted final answer (`\boxed{}` or the last number,
  normalized) equals the reference, else 0. There's no format reward.
- **The research arms (D-R-1):** partial credit for format, and a length penalty.
- **Alternatives:** a format bonus; a learned reward model.
- **Why:** a verifiable, unhackable-by-construction reward is the cleanest baseline, and the
  ablation then measures what each shaping term adds or breaks.
- Savi: ______

### D-A-5 Learning rate: picked by a frozen rule from a short calibration

- **Default:** session 1 runs 30 steps at each of 1e-6, 3e-6 and 1e-5 on
  training reward only, and the rule frozen in docs/rl_s1_t4.md picks the
  rate for every scored run: the highest mean reward over steps 20-29
  among rates that did not collapse, ties going to the lower rate.
- **Alternatives:** 1e-6 fixed (SimpleRL-Zoo, TinyZero and Dr. GRPO all use
  it, but over far more rollouts than our budget allows); a sweep scored on
  held-out accuracy.
- **Why:** our runs are ~100-150 steps of 512 rollouts, so the published
  rate may barely move the model. Calibrating on training reward keeps the
  held-out sets unread until the scored runs.
- Savi: ______

## Engineering

### D-E-1 Rollout engine against the standard path, measured inside the loop

- **Default:** the same loop with two rollout backends:
  - nanoserve's paged engine;
  - Hugging Face `generate` (batched, sampling, KV cache, padding left).

  The measures are tokens/s for rollout alone, and GPU-seconds per training step end to end,
  over steady-state steps after a warm-up, with paired arms per the PR 113/115 design.

- **Alternatives:** compare against TRL's default generation (it uses HF `generate` without
  vLLM), or against vLLM.
- **Why:** HF `generate` is what a researcher gets by default, and it's what TRL's
  `GRPOTrainer` calls without vLLM. vLLM-vs-nanoserve is already measured elsewhere in this
  repo.
- Savi: ______

### D-E-3 The HF arm generates a whole step in one call, on its own weights

- **Default:**
  - **Batching:** all 512 rows of a step in one left-padded `generate` call,
    stopping on EOS and the same stop texts via `stop_strings`, stock sdpa
    attention, fp16.
  - **Weights:** a separate copy, because nanoserve switches its own model's
    attention implementation.
- **Alternatives:** chunks of 64 or 128 rows; `torch.compile`; a static KV
  cache.
- **Why:** one call per step is what TRL does without vLLM, and it's the
  default path a researcher would measure against. A tuned HF
  configuration is a different comparison, stated as a limit.
- Savi: ______

### D-E-2 Topology and precision: trainer on GPU 0, nanoserve on GPU 1, fp16 mixed precision

- **Default:**
  - **Topology:** one process, two T4s. The trainer keeps fp32 master weights and Adam
    states (~8 GB for 0.5B) with an fp16 compute copy, dynamic loss scaling and gradient
    checkpointing on GPU 0. nanoserve serves the fp16 policy from GPU 1.
  - **Weight sync:** after each optimizer step, an in-place device-to-device copy into the
    engine's tensors, including the slices of merged q/k/v and gate/up projections. In-place
    writes keep the CUDA-graph pointers valid; the prefix cache is flushed after each sync.
- **Alternatives:**
  - colocate both on one GPU and alternate;
  - two processes with an NCCL broadcast;
  - restart the engine from a saved checkpoint each step.
- **Why:** T4s have no bf16, so mixed fp16 with fp32 masters is the standard choice.
  Splitting the GPUs lets rollout and training overlap later. In-place sync is the
  no-restart weight update the brief asks for, and it's testable on CPU.
- Savi: ______

### D-E-4 Session 2: 100 steps per seed, one Kaggle session per seed, no checkpoints

- **Default:**
  - **Length:** 100 GRPO steps per seed at the calibrated 3e-6, evaluated at steps 0, 25, 50,
    75 and 100 (docs/rl_s2_t4.md).
  - **Sessions:** one Kaggle session per seed (about 2.7 h each, capped at 4.2 h), run one
    after another, so a failure costs one seed, not three.
  - **Checkpoints:** none saved. Session 4 trains seed 0 again with saves at the steps its
    probes need, in the same session as the probes.
- **Alternatives:**
  - 200 steps per seed (about 5.5 h each: two seeds a week);
  - all three seeds in one session (about 8 h, one failure loses all three);
  - saving step 50 and 100 policies (about 1 GB each in fp16) for session 4.
- **Why:** 100 steps fit three seeds in one week's share with room to spare, and session 1's
  3e-6 run raised training reward from 0.17 at step 0 to 0.60 over steps 20-29. Checkpoints
  would cost the Mac's disk on every
  download (it ran out on 2026-12-24) for a session that can make its own.
- Savi (via Control, 2026-12-25 ~23:57Z): "Approve the default"

## Research

### D-R-1 Reward-design study: three arms, same budget

- **Default:** exact match (D-A-4), exact match + a format partial credit (0.1 for a
  well-formed `\boxed{}`), and exact match + a length penalty above 400 tokens. The arms get
  equal step counts and seeds. Measured: held-out accuracy per GPU-hour, response length,
  format rate, and reward-hacking signs (reward rising while held-out accuracy falls; answers
  that game the checker).
- **Alternatives:** a ladder of length-penalty strengths; a deliberately hackable checker to
  study hacking under control.
- **Why:** format credit and length shaping are the two common choices with published
  disagreement about their effect at small scale.
- Savi: ______

### D-R-2 Interpretability: linear probes first, then one small SAE

- **Default:**
  - **Probes:** logistic probes on the residual stream at every layer of base and RL
    checkpoints, for (a) "this answer will be correct" and (b) answer-format features, using
    the same held-out prompts.
  - **SAE:** one top-k sparse autoencoder on a middle layer of the base model, applied to both
    models to ask whether RL reuses base features or adds new ones, and whether any feature
    tracks reward-hacking samples.
- **Alternatives:** model diffing with a crosscoder; activation patching on single problems;
  probes only.
- **Why:** probes are cheap and answer "where does the new behaviour live" by layer. One SAE
  shared across both models answers "reuse or new" without training two.
- Savi: ______

### D-R-3 Seeds: three for the main run, one per ablation arm unless the budget allows more

- **Default:** three seeds for exact-match GRPO on GSM8K; one seed per other ablation arm,
  raised to three if the hours allow.
- **Alternatives:** five seeds; one seed everywhere.
- **Why:** three seeds give a spread worth reporting at a cost the weekly share can carry
  (the budget table is in `docs/rl_plan.md`).
- Savi: ______

## After session 2 (proposed 2026-12-24)

Session 2 (D-E-4) runs first. The four phases below follow it, in this order. Each has a
finish line fixed here and an hours estimate, and each scored session still gets its own
prediction and frozen scorer before it runs. GPU time stays inside the weekly share.

| Order | Phase                                                    | Finish line                                                         | T4 hours |
| ----- | -------------------------------------------------------- | ------------------------------------------------------------------- | -------- |
| 1     | D-P-3 the systems claim inside training                  | session 2's sync time and rollout rate per seed, beside session 1's  | 0        |
| 2     | D-P-2 interpretability with a question stated in advance | three answers to one question, each against a control               | about 5  |
| 3     | D-P-1 replicate a published small-model zero-RL result   | GSM8K and MATH-500 against SimpleRL-Zoo's row, three seeds          | about 10 |
| 4     | D-P-4 a public one-page technical report                 | every figure in it mapped to a committed result by a test           | 0        |

About 15 hours in all, a full week of the share, so two weeks if anything else runs
beside them. The reward-design study (D-R-1) and Countdown wait behind these four.

### D-P-1 Replicate SimpleRL-Zoo's Qwen2.5-0.5B row

- **Default:** the published result is SimpleRL-Zoo (arXiv 2503.18892v3, Table 1). For
  Qwen2.5-0.5B it reports GSM8K 36.7 before and 49.5 after zero-RL training, and MATH-500
  15.8 before and 34.4 after.
  - **Training data:** MATH train levels 1 to 4, the paper's "Medium" split, which is what
    it used for this model (section 2.1, appendix B.1). GSM8K is not in that split, so the
    paper's 49.5 on GSM8K is from a model that never trained on GSM8K. Session 2 trains on
    GSM8K alone, which the paper did not do for this model: its GSM8K result is ours, not
    a replication.
  - **What stays ours, because the paper's does not fit a T4 session:** 64 prompts by 8
    rollouts a step against the paper's 1,024 prompts, and rollouts capped far below its
    8,192 tokens.
  - **What stays ours, by choice:** Dr. GRPO normalization, the calibrated learning rate,
    3 seeds, and no KL term (D-A-3; the paper uses a coefficient of 1e-4).
  - **What else differs:** the paper evaluates with up to 16K generated tokens (ours: 512)
    and gives this model a simpler prompt than its larger models get. The replication's
    prediction states the token cap and the prompt it uses.
  - **Evaluation, both ways:** greedy, as every session here is scored, and sampled at
    temperature 1.0 and top-p 0.95, which the paper's table caption gives for its trained
    rows.
  - **Finish line:** the three-seed mean, under the paper's decoding, with its 95% interval:
    GSM8K at or above 49.5 and MATH-500 at or above 34.4 counts as replicated. A shortfall
    is reported as the gap, with the differences above named as the candidates.
  - **Prediction first:** bands for both benchmarks and both decodings are pushed before the
    run. Run order does not apply to a training outcome. The one paired timing in both
    orders is session 1's.
  - **Hours:** about 10: three seeds at about 3 h each (MATH problems run longer than
    GSM8K's), plus the sampled evaluations.
- **Alternatives:** TinyZero's Countdown task (a blog-scale result, no benchmark row to
  match); matching the paper's 1,024-prompt steps on rented GPUs (spends money).
- **Why:** it is the one published row for this exact model, and session 1 already measured
  the base at 0.381 on GSM8K against the paper's 36.7.
- Savi (via Control, 2026-12-29 ~16:48Z): "are you waiting on things for me. i okay everything!"

### D-P-2 Interpretability: one question in three parts, stated before the checkpoints exist

- **Default:** one question, split three ways, on seed 0's base and step-100 weights: **does
  RL teach the model to know the answer earlier, or only to write it out better?**
  1. **Which layers moved.** The relative weight change of each layer's attention and MLP
     blocks between base and step 100. Finish line: the layers ranked, with the share of the
     total change in the top quarter of layers, against an even spread (a quarter of the
     change).
  2. **Is the answer decodable earlier.** A logistic probe for "the greedy answer will be
     correct", read at the last prompt token at every layer, for base and trained. Finish
     line: the per-layer difference in held-out probe AUC with a bootstrap interval, against
     a shuffled-label control.
  3. **Where the newly solved problems are decided.** On the test problems the trained model
     solves and the base does not, patch the trained model's output of one layer at a time
     into the base model's forward pass. Finish line: the smallest set of adjacent layers
     that recovers half of those problems, against the same number of layers picked at
     random.

  The session retrains seed 0 with saves at steps 0 and 100, then runs the three analyses in
  the same session (D-E-4). The SAE from D-R-2 comes after these, if hours remain.
- **Hours:** about 5: about 2.7 for the retrain (session 2's budget for one seed,
  docs/rl_s2_t4.md), 2 for probes and patching (forward passes only).
- **Alternatives:** an attention-pattern gallery; an SAE first; probes alone.
- **Why:** each part has a number, a control and an answer that could come out either way.
  A gallery has none of the three.
- Savi (via Control, 2026-12-29 ~16:48Z): "are you waiting on things for me. i okay everything!"

### D-P-3 The systems claim, measured inside training

- **Default:** keep session 1's in-loop result as the claim: rollouts 1.74x faster than
  Hugging Face `generate` inside the loop (1.86x in the bench), steps 1.34x faster, and a
  0.29 s weight sync, 0.4% of a step (docs/rl_s1_t4.md, the outcome). Session 2 adds no arm
  and runs nanoserve alone, so it has no Hugging Face time and cannot re-measure a ratio.
  Its logs carry every step's rollout, update and sync time for nanoserve.
- **Finish line:** session 2's median sync time and rollout tokens per second, per seed, next
  to session 1's nanoserve figures, from the committed logs. The ratios stay session 1's.
- **Hours:** 0 beyond session 2.
- **Alternatives:** a second A B B A session at step 100 weights (about 1.5 h).
- **Why:** the paired, both-orders measurement exists already. A second one would spend
  hours the replication needs.
- Savi (via Control, 2026-12-29 ~16:48Z): "are you waiting on things for me. i okay everything!"

### D-P-4 A one-page public technical report

- **Default:** `docs/rl_report.md`, one page a lab engineer can read cold:
  - the question and the setup;
  - the results with their intervals: held-out accuracy by step and seed, the replication
    against the paper's row, the three interpretability answers, the in-loop speedup;
  - the limits: one model size, one task family, three seeds, T4s.

  Every figure in it is mapped to a committed result by a test, as the README's are.
- **Finish line:** the page merged after the last of D-P-1 to D-P-3, with that test passing.
- **Hours:** 0.
- **Alternatives:** a longer write-up; a post (posts are Savi's to publish).
- **Why:** one page is what gets read.
- Savi (via Control, 2026-12-29 ~16:48Z): "are you waiting on things for me. i okay everything!"
