# Draft length against vLLM on grounded-edit: the last lever for 1.15x

## Why

The roadmap asks for one workload where nanoserve serves at least 1.15
times vLLM's tokens per second on the same model and GPU. The candidate
is grounded-edit (`bench/grounded_edit.py`): 32 passages handed back with
one rename, 256 tokens each, so most output tokens are already in the
prompt. Both servers speculate there by prompt lookup. nanoserve runs
`spec_graph`, which verifies the drafts as extra rows of the CUDA-graphed
decode step, with the `earliest2-6` lookup. vLLM runs its n-gram proposer
(min 2, max 4). Both draft at most 8 tokens per step.

The best session so far serves nanoserve at 1.03 times vLLM at
concurrency 1 in both orders, and level at 4
([stream close](../README.md#results-on-a-t4-gpu)). The two servers are
close on everything that sets that number:

- **Drafts.** nanoserve takes 1,738 verify steps per run. vLLM's drafts
  counter reads 1,803, which is also what `bench/draft_sim.py`'s replay of
  vLLM's lookup (`longest2-4`) gives. So nanoserve needs about 3.6% fewer
  steps.
- **Step cost.** From the committed served means, each server spends about
  20 ms per step at concurrency 1. This is an estimate: per-request time,
  less time to first token, over the steps.

So 1.15 over a vLLM tuned as well as nanoserve needs about 12% more, and it
has to come from something vLLM does not also get.

One lever could still do that: the draft length k. With exact greedy
verification a drafting choice changes only the number of steps, so it can
be replayed on a CPU. On `results/grounded_edit_ref_cpu.json`,
`earliest2-6` takes:

| k             | 4     | 8     | 12    | 16    | 24    | 32    |
| ------------- | ----- | ----- | ----- | ----- | ----- | ----- |
| steps per run | 2,325 | 1,738 | 1,498 | 1,380 | 1,260 | 1,191 |

At k=16 that is 0.794 of the steps at k=8. On a T4 at batch 1, the
verify rows cost spec_graph almost nothing: a step with 9 rows takes 18.1 ms
against 17.7 ms for the plain one-row step
([profile](../results/stepprof_t4_spec.json)). If that holds to 17 rows,
nanoserve at k=16 serves about 1.2 times itself at k=8.

vLLM's replayed steps drop by the same share (`longest2-4`: 1,803 at k=8,
1,431 at k=16). The lever is a win only if vLLM's step cost grows with k
and nanoserve's does not. Nothing committed says which way that goes, so
this run measures it.

Two other levers were replayed and set aside:

- **Several candidate drafts per step, verified as extra rows.** With up to
  4 continuations per step, steps fall by at most 3.8% for about 60% more
  rows (k=16: 1,380 to 1,327), so this was not built.
- **A custom small-M GEMV.** Matrix multiplies are 13.9 of the 18.1 ms
  step. The weight-read floor is about 9.7 ms at the T4's 320 GB/s peak, an
  estimate. That bounds the gain at about 2.5 ms a step, so it was not
  pursued here.

## The change

There is no serving-code change. `--draft-k` already sets spec_graph's
longest draft. The commit this run pins adds:

- **A `#kN` suffix on `bench.compare --servers` entries.** It applies to
  `nanoserve_spec`, `vllm_ngram` and `vllm_ngram_nopc`. It sets that
  server's longest draft for that entry only: `--draft-k N` for nanoserve,
  and `num_speculative_tokens` N in vLLM's `--speculative-config`, with
  every other field unchanged. The name records it as `+kN`, so several
  lengths run in one session.
- **Phases `draftk_tune` and `draftk_score`** in
  `scripts/kaggle_vllm_compare.py`, and `NANOSERVE_VLLM_PIN`.
- **`bench/draftk_summary.py`**: the k curve, the pick and the score.

## The run

There are two Kaggle sessions on one T4 each (Kaggle first; Modal T4 with
free credits as the backup), Qwen2.5-1.5B-Instruct fp16, vLLM pinned to
0.34.0 as in every earlier T4 session. Both use grounded-edit with 32
requests of 256 tokens per run, 8 warm-up requests per server, and
concurrency 1 and 4. nanoserve runs the paged engine with `spec_graph` and
`earliest2-6` named explicitly; vLLM runs n-gram, min 2 and max 4, with its
prefix cache on (its default).

1. **Tuning pass** (`NANOSERVE_PHASES=draftk_tune`,
   `NANOSERVE_DRAFTK_LIST=8,12,16`). Each server runs at k = 8, 12 and 16.
   One run per server and length goes into each of two passes, the second
   pass in reverse order: vLLM k8, k12, k16, nanoserve k8, k12, k16, then
   the same six backwards. That gives 2 runs per server, length and
   concurrency, and drift over the session lands on every length alike.
2. **The pick, by the rule fixed here before the tuning pass runs.** For
   each server and concurrency, the k with the highest mean tokens/s over
   its 2 tuning runs is chosen; on an exact tie, the smaller k.
   `bench.draftk_summary curve` applies it (its `picks`).
3. **The prediction.** It is appended to this file with the tuning curve
   and the picks, pushed, and cleared before the scored session. The picks
   are frozen there.
4. **Scored session** (`NANOSERVE_PHASES=draftk_score`,
   `NANOSERVE_DRAFTK_PICK` from the prediction, 5 runs). For each
   concurrency, vLLM and nanoserve at their frozen k run fresh, in both
   server orders. No tuning run is scored.

The budget is about 1 h per session on the T4, capped by
`NANOSERVE_GPU_CAP_MIN`, and logged in the GPU ledger.

## How it is scored

This is fixed here, before any tuning data exists:

- **Ratio.** For each concurrency and order, nanoserve's mean tokens/s
  over vLLM's.
- **Win.** A win at a concurrency needs the ratio at or above 1.15 in both
  orders, with nanoserve's min-max range above vLLM's in both orders.
- **Other verdicts.**
  - "lead below target": nanoserve is above with ranges apart in both
    orders, but not by 1.15.
  - "behind": vLLM is above with ranges apart in both.
  - "level": anything else with both orders complete.
- **The mechanism.** It is reported from the tuning curve whatever the
  verdict: tokens/s, verify steps per request and the wall time of one
  verify step, for each server, length and concurrency. Steps come from
  each server's speculation counters (see `bench/draftk_summary.py` for
  why vLLM's come from its drafts counter).
- **Closing rule.** If neither concurrency is a win, grounded-edit is
  closed as the 1.15 candidate on this card and model. The measured win on
  record stays shared-prefix serving at concurrency 32 (1.110 and 1.109
  times vLLM with fused attention on; [report](report.md)), and the 1.15
  target is reported as not met.

## Tuning pass (2026-12-13)

A Kaggle T4 session ran phase `draftk_tune` at `2a10b06` (clean tree), with
vLLM 0.34.0 and torch 2.15.0+cu132. The kernel log spans 47.5 minutes from
09:30Z. Every cell finished with 0 errors. All 32 prompts returned one and
the same text in all 24 cells, on both servers and at every k
([pass a](../results/draftk/tune/draftk_tune_t4_pass_a.md),
[pass b](../results/draftk/tune/draftk_tune_t4_pass_b.md),
[curve](../results/draftk/tune_curve.json)):

<!-- draftk-curve:start -->

| Concurrency | Server | k | tok/s (runs) | mean | verify steps/request | tokens/step | step ms (mean) | picked |
|---|---|---|---|---|---|---|---|---|
| 1 | nanoserve | 8 | 223.8, 221.6 | 222.7 | 54.3, 54.3 | 4.70, 4.70 | 19.95 |  |
| 1 | nanoserve | 12 | 239.9, 239.9 | 239.9 | 46.8, 46.8 | 5.45, 5.45 | 21.36 | yes |
| 1 | nanoserve | 16 | 235.5, 236.0 | 235.8 | 43.1, 43.1 | 5.91, 5.91 | 23.63 |  |
| 4 | nanoserve | 8 | 514.5, 514.7 | 514.6 | 54.3, 54.3 | 4.70, 4.70 | 33.42 |  |
| 4 | nanoserve | 12 | 544.2, 545.1 | 544.6 | 46.8, 46.8 | 5.45, 5.45 | 36.38 | yes |
| 4 | nanoserve | 16 | 529.7, 530.2 | 529.9 | 43.1, 43.1 | 5.91, 5.91 | 40.39 |  |
| 1 | vllm | 8 | 222.0, 214.2 | 218.1 | 56.3, 56.3 | 4.53, 4.53 | 19.45 |  |
| 1 | vllm | 12 | 238.1, 239.0 | 238.5 | 49.0, 49.0 | 5.20, 5.20 | 20.25 | yes |
| 1 | vllm | 16 | 224.8, 223.4 | 224.1 | 44.8, 44.8 | 5.69, 5.69 | 23.59 |  |
| 4 | vllm | 8 | 506.0, 504.1 | 505.0 | 56.3, 56.3 | 4.53, 4.53 | 32.49 |  |
| 4 | vllm | 12 | 541.6, 538.8 | 540.2 | 49.0, 49.0 | 5.20, 5.20 | 34.37 | yes |
| 4 | vllm | 16 | 507.9, 504.5 | 506.2 | 44.8, 44.8 | 5.69, 5.69 | 39.97 |  |

<!-- draftk-curve:end -->

**What the curve shows.**
- **Steps.** nanoserve's served steps per request match the replay at
  every k (54.3, 46.8 and 43.1 are 1,738, 1,498 and 1,380 over 32).
- **Step cost.** Step time rises with k on both servers, by similar
  amounts.
  - nanoserve: 19.95, 21.36 and 23.63 ms at c1.
  - vLLM: 19.45, 20.25 and 23.59 ms at c1.
- **The asymmetry the lever needed is not there.** From k=8 to 12, vLLM's
  step grows by less than nanoserve's (0.80 against 1.41 ms). From 12 to
  16, vLLM's grows by more (3.34 against 2.27 ms), but by then both have
  passed their best k.
- **Gain from tuning.** At k=12 nanoserve serves 1.077 times its k=8 at
  c1, and vLLM 1.094 times its own.
- **The "Why" projection was wrong.** It projected about 1.2 for nanoserve
  at k=16 against k=8, assuming the extra verify rows stay nearly free.
  Served, k=16 gives 1.059: the step costs 18.4% more (23.63 against 19.95
  ms), and that eats most of the 0.794 steps. The batch-1 profile's 9-row
  step at 18.1 ms does not carry over to 17 rows served.
- **Ratio at the picks.** At each server's pick, nanoserve's tuning mean is
  1.006 times vLLM's at c1 (239.9 against 238.5) and 1.008 at c4 (544.6
  against 540.2). These are 2 runs each; the scored session below decides.
- **Limits.** The GPU reading in these files is the one taken before each
  run (585 MHz, idle), so whether the card slowed under load is not
  recorded. vLLM's two k=8 runs at c1 differ by 3.6% (222.0 and 214.2).

### The picks, frozen

By the rule above (`bench.draftk_summary curve`, `picks` in
[the curve](../results/draftk/tune_curve.json)):

| Concurrency | vLLM k | nanoserve k |
|---|---|---|
| 1 | 12 | 12 |
| 4 | 12 | 12 |

The scored session runs phase `draftk_score` with
`NANOSERVE_DRAFTK_PICK=1=12/12,4=12/12`, `NANOSERVE_RUNS=5` and vLLM 0.34.0,
at the merge commit of this prediction.

## Prediction

Written after the tuning pass and before the scored session. The scored
runs are fresh: no tuning run is scored.

1. **No win.** At neither concurrency is nanoserve at or above 1.15 times
   vLLM in both orders. The closing rule applies: grounded-edit is closed as
   the 1.15 candidate on this card and model.
2. **Ratio.** In each order, at c1 and at c4, nanoserve's mean tokens/s is
   0.97 to 1.04 times vLLM's.
3. **Drafting is unchanged by the session.** Text is deterministic here
   (the tuning pass returned one text per prompt in every cell). So tokens
   per step at k=12 are again 5.45 for nanoserve and 5.20 for vLLM, within
   0.02.
4. **Step cost.** nanoserve's mean step time at c1 is 20.0 to 22.5 ms, and
   vLLM's 19.0 to 21.5 ms.

If item 1 holds, the result section records 1.11x at shared-prefix c32 as
the measured win and states the roadmap's 1.15 as not met on the T4 with
Qwen2.5-1.5B.

### Addendum: how items 2 to 4 are scored (2026-12-13, before the scored session)

The verifier pointed out that items 3 and 4 above did not say how they are
computed. The items themselves are unchanged; this fixes their scoring
before any scored run exists. `bench.draftk_summary predict`, run on the
scored session's four files, returns each item held or missed:

- **Item 1** holds when `score()` finds no win and both orders are present
  at both concurrencies.
- **Item 2** uses `score()`'s ratio per concurrency and order: all four must
  lie within 0.97 to 1.04.
- **Item 3** takes each server's tokens per step in each file on its own
  (each concurrency and order), counted as in `cell_row`. All eight must lie
  within 0.02 of 5.45 (nanoserve) and 5.20 (vLLM).
- **Item 4** pools each server's step time at c1 over both orders: the mean
  of `cell_row`'s per-run step times over the 10 runs.

On the tuning runs cut into that shape (pass a as `vllm_first`, pass b as
`nanoserve_first`), all four items hold. A test pins that, along with cases
where each one misses.

One clarification for "The run": the Kaggle machine reports two T4s
(`2x Tesla T4`). Each server ran on one of them: vLLM's command sets no
tensor parallelism, and nanoserve's sets no `--tp`.

### Addendum: the first scored push never started (2026-12-13, 18:50Z, before any scored run exists)

The scored session was pushed to Kaggle as kernel version 2 at 10:47:09Z,
pinned to main `cd8a386` with the frozen settings
(`NANOSERVE_DRAFTK_PICK=1=12/12,4=12/12`, `NANOSERVE_RUNS=5`, vLLM 0.34.0).
Kaggle kept it queued. Eight hours later, at 18:47Z, it had still not
started: all 94 logged status polls, five minutes apart, read `QUEUED`, and the
account's GPU quota read 04:41 of 30 h at 15:25Z, which is the tuning pass
alone. No scored file exists and nobody has seen a scored number.

The same script is pushed again as version 3. Nothing in it changes: it is
`scripts/kaggle_vllm_compare.py` at `cd8a386` with the same five pinned
defaults (commit, phase, picks, vLLM pin, a 90-minute GPU cap).

The scored session is version 3. If Kaggle also starts version 2, that is
reported, and its files are scored alongside with the same commands if
Kaggle still serves them; they do not replace version 3's.

### Addendum: version 2 started after all (2026-12-13, 19:37Z, before any scored file was opened)

Version 2 left the queue between 18:47:22Z (a status check read `QUEUED`)
and 18:52:00Z (the check just before version 3's push read `RUNNING`).
Version 3 was pushed at 18:52:03Z anyway: the push command printed that
status and did not stop on it. That was a mistake in the push step, and it
costs a second session of GPU time.

Version 2 finished between 19:18Z and 19:36Z. A watcher downloaded its
output at 19:36:47Z. As this is written, nobody has opened those files or
the kernel log, and version 3 is still queued.

The rule in the addendum above was pushed at 18:51:52Z, before version 2
was seen running, and it stands: version 3 is the scored session, and
version 2's files are scored alongside with the same commands and reported
in full. Both run the same script at `cd8a386`. If the two disagree on any
item's held or missed, the result says so in its first line.

### Addendum: if version 3 never completes (2026-12-13, 19:42Z, before version 3 has output)

The verifier pointed out that the rule above does not say what happens if
version 3 never finishes. This closes that:

- If version 3 has not started by 00:52Z on 2026-12-14 (six hours after its
  push), or it ends in an error or without all four score files, version 2
  is the scored session. It is the original push of the same script.
- If version 3 has started by then, it is left to finish and stays the
  scored session.
- There is no version 4, and no run on another host stands in for this
  prediction.

This was written with version 2's numbers already seen. They were opened
after the previous addendum was pushed at 19:40:23Z, and `predict --runs 5`
on them returns item 1 held, item 2 missed, items 3 and 4 held, with no
win. Version 3 was still queued and had produced nothing.

## Outcome (2026-12-13)

**Scored session (Kaggle version 3): item 1 held, item 2 missed, item 3
held, item 4 held. Version 2: item 1 held, item 2 missed, item 3 held,
item 4 held. The two sessions agree on every item.**

There is no win. In every cell of both sessions nanoserve serves 0.94 to
0.98 of vLLM's tokens per second, so the closing rule applies:
grounded-edit is closed as the 1.15 candidate on this card and model.

<!-- draftk-outcome:start -->
| Item | version 3 (scored) | version 2 |
|---|---|---|
| 1 | held | held |
| 2 | missed | missed |
| 3 | held | held |
| 4 | held | held |

| Session | Concurrency | Order | nanoserve tok/s (runs) | mean | vLLM tok/s (runs) | mean | nanoserve / vLLM | verdict |
|---|---|---|---|---|---|---|---|---|
| version 3 (scored) | 1 | vllm first | 240.0, 240.9, 240.0, 240.1, 240.0 | 240.2 | 247.8, 250.0, 244.8, 248.1, 246.0 | 247.3 | 0.971 | level |
| version 3 (scored) | 1 | nanoserve first | 239.3, 241.2, 240.2, 240.2, 240.3 | 240.3 | 238.1, 247.0, 247.3, 246.4, 247.1 | 245.2 | 0.980 | level |
| version 3 (scored) | 4 | vllm first | 535.0, 530.6, 538.2, 537.6, 532.2 | 534.7 | 535.9, 575.3, 573.3, 578.7, 577.1 | 568.0 | 0.941 | level |
| version 3 (scored) | 4 | nanoserve first | 536.0, 529.3, 538.3, 541.0, 530.1 | 534.9 | 531.1, 571.2, 573.6, 579.5, 573.6 | 565.8 | 0.946 | level |
| version 2 | 1 | vllm first | 251.3, 247.6, 246.0, 246.2, 245.4 | 247.3 | 253.2, 259.4, 254.8, 254.2, 253.3 | 255.0 | 0.970 | behind |
| version 2 | 1 | nanoserve first | 247.1, 246.7, 244.6, 245.9, 244.5 | 245.8 | 248.1, 254.1, 253.9, 252.5, 252.4 | 252.2 | 0.974 | behind |
| version 2 | 4 | vllm first | 560.4, 562.0, 557.5, 558.8, 555.6 | 558.8 | 556.8, 603.5, 603.2, 599.4, 599.7 | 592.5 | 0.943 | level |
| version 2 | 4 | nanoserve first | 562.3, 558.5, 553.3, 558.5, 553.1 | 557.1 | 558.0, 602.5, 597.9, 601.0, 595.6 | 591.0 | 0.943 | level |

| Session | Server | tokens/step (all four files) | step ms at c1 (10 runs) |
|---|---|---|---|
| version 3 (scored) | nanoserve | 5.447 | 21.34 |
| version 3 (scored) | vllm | 5.204 | 20.16 |
| version 2 | nanoserve | 5.447 | 20.85 |
| version 2 | vllm | 5.204 | 19.55 |

| Session | Concurrency | Order | Server | TTFT p50 ms by run | TPOT p50 ms by run |
|---|---|---|---|---|---|
| version 3 (scored) | 1 | vllm first | vllm | 85.7, 47.6, 48.0, 48.5, 47.5 | 3.34, 3.43, 3.52, 3.45, 3.50 |
| version 3 (scored) | 1 | vllm first | nanoserve | 66.3, 66.0, 65.3, 65.7, 66.2 | 3.46, 3.43, 3.43, 3.43, 3.44 |
| version 3 (scored) | 1 | nanoserve first | nanoserve | 65.9, 65.6, 66.1, 65.4, 65.4 | 3.45, 3.42, 3.43, 3.43, 3.43 |
| version 3 (scored) | 1 | nanoserve first | vllm | 92.1, 48.6, 48.1, 48.1, 48.6 | 3.46, 3.49, 3.46, 3.49, 3.47 |
| version 3 (scored) | 4 | vllm first | vllm | 148.9, 101.5, 101.3, 101.0, 100.7 | 5.97, 5.75, 5.79, 5.77, 5.76 |
| version 3 (scored) | 4 | vllm first | nanoserve | 93.9, 96.1, 94.6, 94.9, 96.0 | 6.05, 6.05, 5.97, 6.00, 6.04 |
| version 3 (scored) | 4 | nanoserve first | nanoserve | 93.3, 96.1, 92.1, 93.3, 96.7 | 6.01, 6.07, 5.99, 5.94, 6.07 |
| version 3 (scored) | 4 | nanoserve first | vllm | 146.9, 102.5, 102.2, 101.2, 101.5 | 6.04, 5.80, 5.90, 5.74, 5.82 |
| version 2 | 1 | vllm first | vllm | 84.5, 46.1, 47.6, 47.3, 48.1 | 3.28, 3.31, 3.37, 3.38, 3.42 |
| version 2 | 1 | vllm first | nanoserve | 58.7, 60.5, 61.8, 61.7, 62.3 | 3.32, 3.34, 3.37, 3.35, 3.38 |
| version 2 | 1 | nanoserve first | nanoserve | 60.7, 61.0, 61.9, 61.5, 62.2 | 3.37, 3.35, 3.38, 3.36, 3.37 |
| version 2 | 1 | nanoserve first | vllm | 87.1, 47.7, 47.6, 47.3, 47.6 | 3.35, 3.38, 3.39, 3.41, 3.39 |
| version 2 | 4 | vllm first | vllm | 139.1, 96.6, 96.0, 96.9, 97.1 | 5.79, 5.52, 5.53, 5.55, 5.58 |
| version 2 | 4 | vllm first | nanoserve | 88.4, 87.6, 88.7, 87.5, 89.9 | 5.74, 5.73, 5.77, 5.79, 5.77 |
| version 2 | 4 | nanoserve first | nanoserve | 86.5, 87.5, 89.9, 88.4, 88.5 | 5.76, 5.77, 5.81, 5.79, 5.85 |
| version 2 | 4 | nanoserve first | vllm | 136.1, 96.9, 98.2, 96.9, 98.0 | 5.82, 5.54, 5.63, 5.54, 5.59 |

| Session | Concurrency | Server | SM clock MHz during runs, mean (range over 10 runs) | nanoserve / vLLM | power W | throttle (share of samples) |
|---|---|---|---|---|---|---|
| version 3 (scored) | 1 | nanoserve | 1,015 (990 to 1,029) | 0.903 | 65.6 | sw_power_cap (0.98) |
| version 3 (scored) | 1 | vllm | 1,124 (1,090 to 1,231) |  | 66.2 | sw_power_cap (0.98) |
| version 3 (scored) | 4 | nanoserve | 1,079 (1,051 to 1,132) | 0.927 | 65.2 | sw_power_cap (0.96) |
| version 3 (scored) | 4 | vllm | 1,164 (1,145 to 1,186) |  | 65.4 | sw_power_cap (0.96) |
| version 2 | 1 | nanoserve | 1,128 (1,094 to 1,181) | 0.916 | 66.6 | sw_power_cap (0.98) |
| version 2 | 1 | vllm | 1,232 (1,188 to 1,316) |  | 67.3 | sw_power_cap (0.98) |
| version 2 | 4 | nanoserve | 1,204 (1,182 to 1,226) | 0.944 | 66.4 | sw_power_cap (0.96) |
| version 2 | 4 | vllm | 1,275 (1,251 to 1,291) |  | 66.8 | sw_power_cap (0.96) |
<!-- draftk-outcome:end -->

`python -m bench.draftk_summary outcome` writes these tables
([json](../results/draftk/outcome.json),
[md](../results/draftk/outcome.md)) from the two sessions' files
([version 3](../results/draftk/score_v3/),
[version 2](../results/draftk/score_v2/)). Each folder holds the four
score files and the kernel log.

### The sessions

Both ran the same script on a Kaggle `2x Tesla T4` machine, one GPU per
server, at commit `cd8a386` with a clean tree, vLLM 0.34.0, k=12 for both
servers and 5 runs per cell. Neither had an error. Every run of every
server in both sessions returned the same text for each of the 32 prompts,
and it is the tuning pass's text.

| | Version 3 (scored) | Version 2 |
|---|---|---|
| Pushed | 18:52:03Z | 10:47:09Z |
| First cell stamped | 22:24Z | 18:51Z |
| Kernel log | 2,286 s | 2,322 s |

Version 3 started before the 00:52Z limit of the last addendum, so it is
the scored session. The script that ran is
`scripts/kaggle_vllm_compare.py` at `cd8a386` with five defaults replaced
(commit, `draftk_score`, `1=12/12,4=12/12`, vLLM `0.34.0`, a 90-minute GPU
cap); its sha256 is
`dae1538d07c4d4db62070fff08b0e65230ea6da2c672d5d4955619c6e08e22db`.

### Item by item

1. **Held in both.** No cell reaches 1.15, and nanoserve's range is above
   vLLM's in none. The verdicts are level at c1 and c4 in version 3, and
   behind at c1 and level at c4 in version 2.
2. **Missed in both, on the low side.** Version 3's ratios are 0.971 and
   0.980 at c1, inside the predicted 0.97 to 1.04, and 0.941 and 0.946 at
   c4, below it. Version 2's are 0.970 (0.9698, just under the band) and
   0.974 at c1, and 0.943 in both orders at c4.
3. **Held in both.** Tokens per step are 5.447 for nanoserve and 5.204 for
   vLLM in all eight files of each session, the tuning pass's values.
4. **Held in both.** At c1 nanoserve's step takes 21.34 ms and vLLM's
   20.16 ms in version 3, and 20.85 and 19.55 ms in version 2.

### What it shows

**Drafting helps nanoserve and its step takes that back.** nanoserve's
lookup commits 5.447 tokens per verify step against vLLM's 5.204, which is
4.5% fewer steps for the same text. Its step is 5.9% longer than vLLM's at
c1 in version 3 and 6.7% longer in version 2. Both servers peak at k=12
(the tuning curve), so a longer draft does not change this.

**The card clocked lower during nanoserve's runs.** Every run of both
servers in both sessions had the card at its software power cap
(`sw_power_cap` in 96% to 98% of the samples taken during a run, at 65 to
67 W for either server). Under that cap the mean SM clock during
nanoserve's runs was 0.903 to 0.944 of the clock during vLLM's, and the two
servers' ten-run ranges are apart at both concurrencies in both sessions
(the last table above). So the 5.9% and 6.7% longer step was measured with
the card clocking nanoserve 6% to 10% lower. This run does not say why the
clock differs, or how much of the step it accounts for. The tuning
section's limit said the reading under load is not recorded. That was
wrong: each run's `gpu_during` holds it, in the tuning files too.

**vLLM's first run of a cell is its slowest, and the tuning pass measured
only first runs.** In every vLLM cell the first run's median time to first
token is 84.5 to 92.1 ms at c1 and 136.1 to 148.9 ms at c4. On runs 2 to 5,
which send the same 32 prompts again, it is 46.1 to 48.6 ms and 96.0 to
102.5 ms. nanoserve's stays at 58.7 to 66.3 ms and 86.5 to 96.7 ms on every
run. At c4 vLLM's first run is level with nanoserve (531.1 to 558.0 tok/s,
inside nanoserve's range in all four cells) and its other runs are 571.2 to
603.5 tok/s. That one run is why the c4 verdict reads level and not behind.
The tuning pass ran each cell once, so each of its vLLM numbers was a first
run (91.9 and 143.7 ms to first token at k=12 in pass a). That is why the
tuning pass read parity and why item 2's band sat too high.

A prompt seen before is what vLLM's prefix cache serves, and the
pre-registration left that cache on as vLLM's default. This run does not
isolate it: the launch without the cache (`vllm_ngram_nopc`) was not run.
nanoserve's launch here sets no prefix cache.

### What is closed

Grounded-edit is closed as the 1.15 candidate on the T4 with
Qwen2.5-1.5B. The measured win against vLLM stays 1.11x at shared-prefix
serving, concurrency 32. The roadmap's 1.15 is not met on this card and
model.

### Limits

- One card and one model, two sessions on the same day. Cell by cell,
  version 2's tokens per second were 2.3% to 4.5% above version 3's for
  both servers, and its clocks were higher too.
- The step-time comparison is not at equal clocks: the card ran nanoserve
  6% to 10% slower than vLLM under its power cap, as above.
- The picks came from a tuning pass with one run per cell and pass. For
  vLLM those were first runs, so the pass did not see the speed vLLM
  reaches on repeated prompts. The picks may still be right (k=12 led for
  both servers), but the pass could not tell.
- Each concurrency has 5 runs per order. A cell's verdict can turn on one
  run, as at c4.
- The GPU time was three sessions: 0.79 h for the tuning pass, 0.65 h for
  version 2 and 0.63 h for version 3. Version 2 and version 3 both ran
  because of the push mistake recorded above.
