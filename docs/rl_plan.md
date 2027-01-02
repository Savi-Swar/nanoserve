# RL post-training with nanoserve as the rollout engine: the plan

**Goal:** train Qwen2.5-0.5B with GRPO on verifiable math, using nanoserve
to generate the rollouts. Three questions:

1. **Engineering:** how much does an inference engine with continuous
   batching and in-place weight updates speed up the RL loop on a free T4
   pair, against Hugging Face `generate`?
2. **Research:** how much held-out accuracy does GRPO buy per GPU-hour at
   this scale? How does reward design change that? Where does training
   plateau or start gaming the checker? The comparison point is the
   published zero-RL results at 0.5B.
3. **Interpretability:** what did RL change inside the model? Linear probes
   and one small sparse autoencoder, comparing base and trained checkpoints.

Every choice with alternatives is in DECISIONS.md, with a sign-off line for
Savi. Every scored GPU session follows the same order:

1. a doc with its prediction and a frozen scorer;
2. a push;
3. Verifier 2's clear;
4. the Kaggle dispatch, pinned to that commit;
5. the outcome appended in a dated section.

## The code (`rl/`)

| File        | What it does                                                                                                                                            | Tested by                                                      |
| ----------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------- |
| tasks.py    | prompt template; GSM8K and MATH answer checkers; exact, format-credit and length-penalty rewards                                                        | test_rl_tasks_grpo.py                                          |
| grpo.py     | group advantages (Dr. GRPO default, GRPO option); chunked log-probs; clipped loss; k3 KL                                                                | test_rl_tasks_grpo.py (hand-computed values)                   |
| rollout.py  | nanoserve and HF `generate` behind one interface; same stop cut; nanoserve reserves KV blocks per row and refills the batch                             | test_rl_rollout_sync.py                                        |
| sync.py     | trainer weights copied into the running engine in place, through merged projections; refuses quantized, LoRA, tensor-parallel and prefix-cached engines | test_rl_rollout_sync.py                                        |
| train.py    | the loop: rollout, reward, advantage, update (fp16 autocast and scaler on CUDA), sync; several engines for the in-loop comparison                       | test_rl_train.py (learns a synthetic reward on either backend) |
| evaluate.py | greedy held-out evaluation with per-problem results; bootstrap and paired intervals                                                                     | test_rl_evaluate.py                                            |
| data.py     | GSM8K and MATH-500 with pinned sha256s                                                                                                                  | test_rl_data.py                                                |
| run.py      | `train` and `bench` commands                                                                                                                            | the session kernels' smoke runs                                |

The loop is our own (D-S-2). It's short enough to defend line by line, and
the engine boundary (rollouts from a separate engine, weights pushed back
after each update) is the systems problem being measured.

Two engine changes came with it:

- **Vectorized sampling:** the paged engine's batch sampler draws sampling
  rows in one vectorized call. It used to loop over rows with a host sync
  each, which an RL batch (every row sampled) would pay 512 times per step.
- **The rollout driver:** it reserves each row's KV blocks up front, because
  the allocator hands blocks out lazily as rows decode.

## Checks before any GPU time

- **Greedy equivalence:** on the tiny model, nanoserve's greedy rollouts
  equal HF `generate` token for token, before and after an in-place weight
  sync.
- **Same distribution:** on the same weights, both backends sample the
  same distribution (their first-token draws match under one seed), and
  sample a target token at the same rate.
- **Learning:** the full loop learns a dense synthetic reward on either
  backend. Over four seeds each, it rises from 0.11-0.16 to 0.31-0.54.
- **Base model:** a local evaluation of base Qwen2.5-0.5B (nanoserve on
  MPS, greedy, 100 GSM8K test problems) gave 0.35 (95% interval
  0.26-0.45), in line with SimpleRL-Zoo's 36.7. Mean length was 163
  tokens; 7% of answers wrote `\boxed{}`, and the last-number fallback
  carries the rest.

## Sessions

| Session | What                                                                                              | Hours (cap)              | Status    |
| ------- | ------------------------------------------------------------------------------------------------- | ------------------------ | --------- |
| 1       | base evaluation; rollout bench; in-loop A B B A; lr calibration (docs/rl_s1_t4.md)                | 5.6                      | predicted |
| 2       | scored GRPO runs, exact reward, 3 seeds, held-out evaluations at fixed steps; MATH-500 at the end | ~10 over two weeks       | next      |
| 3       | the reward-design study (format credit, length penalty), D-R-1                                    | ~6                       | after 2   |
| 4       | interpretability on saved checkpoints: probes, then one SAE (D-R-2)                               | ~2 (forward passes only) | after 2   |
| 5       | Countdown (TinyZero's task) if the budget allows                                                  | ~5                       | optional  |

At nanoserve's ~15 h a week, sessions 1-4 take about three weeks. If the
budget runs short, D-S-3 orders the cuts. Each cut is written in
DECISIONS.md with the hours that forced it.

## Correction (2026-12-24, after Verifier 2's review of PR 117)

**"Same distribution" above:** the claim that the two backends' "first-token
draws match under one seed" is wrong. Under one seed they draw different
tokens with matching counts (notes/rl_probes/README.md, item 5).

**What the distribution claim rests on now:**
- the sampler returns the reference sampler's exact tokens under the same
  seed;
- a tail test at five seeds;
- equal completion lengths, EOS shares and target rates from both backends.

**Sparse-reward learning:** across 32 seeds per backend it does not differ
(Mann-Whitney p = 0.12). All of this is in notes/rl_probes/.

**Refined (2026-12-24, Verifier 2):** with both backends handling 64 rows per
call, the first 64 rows' first tokens match exactly under one seed (one
multinomial call on equal probabilities). After that the random streams
interleave differently: 15-25 of each later 64 match in a 256-row draw. So
the earlier sentence holds only for the first call, not for whole draws.

## Update (2026-12-24, after session 1, PR 118)

Session 1 is done (docs/rl_s1_t4.md, the outcome): 7 of 7 items; the
calibration picked 3e-6. Session 2 is predicted in docs/rl_s2_t4.md: three
seeds of 100 steps, one Kaggle session each, about 8 h in all (12.5 h at
the caps) in the week starting 12-26 (DECISIONS.md, D-E-4). The trainer
logs the sampler-trainer gap every step since PR 119.

## Update (2026-12-24): the phases after session 2

Session 2 still runs first. After it, in order (DECISIONS.md, "After
session 2", D-P-1 to D-P-4, each with its finish line):

1. session 2's sync time and rollout rate per seed, read from its logs next
   to session 1's (0 h);
2. interpretability on seed 0, one question in three parts, each with a
   control (about 5 h);
3. the replication of SimpleRL-Zoo's Qwen2.5-0.5B row, training on MATH
   levels 1 to 4 as the paper did for this model (about 10 h);
4. a one-page report, `docs/rl_report.md` (0 h).

The reward-design study and Countdown in the table above wait behind
these.

## Update (2027-01-02): GRPO with vLLM's rollouts, not run

A GRPO step with nanoserve's rollouts against one with vLLM's, target 1.3x
faster, was proposed and closed without a run. In session 1 the update takes
43.8 of a 73.0 s step, so the target needs vLLM's rollout and sync to take
about 1.75 times ours (results/rl_s1_t4/summary.json). The one comparison of
the two engines at 0.5B, an August engine at matched load, has nanoserve at
0.86 of vLLM's throughput, interval 0.71 to 1.07 (README, "Against vLLM").
Nothing measured here says how the two compare inside the loop.
