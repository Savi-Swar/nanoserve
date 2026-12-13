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
