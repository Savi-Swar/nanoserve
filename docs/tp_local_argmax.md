# Local argmax on the vocabulary-split head (2026-12-23)

Status: code and CPU tests only. The switch is off by default and nothing
here has been measured on a GPU. A Kaggle session gets its own frozen
prediction and a verifier clear first, after PR 109's replication.

## Why

With the LM head split by vocabulary ([tp7b_gap.md](tp7b_gap.md)), every
decode step all-gathers both GPUs' halves of the logits so that each rank
holds the full row. For Qwen2.5-7B at batch 32 in fp16, that is 152,064 ×
32 × 2 bytes = 9.7 MB in all, 4.9 MB from each rank. On PR 109's two T4s
the step A/B measured the gather at 1.56 ms of a 54 to 61 ms step.

A greedy step needs only each row's argmax. With this switch, each rank
takes the argmax of its own slice, and the ranks all-gather one (value,
global index) pair per row. At batch 32 that is 64 numbers per rank, 256
bytes in float32.

## How

`server/tp_argmax.py`:

- **`local_max`:** each row's maximum on this rank and its global index,
  the lowest among equal values. The zero rows that pad the last rank,
  when the world size does not divide the vocabulary, are masked to -inf
  so they never win.
- **`pick`:** per row, the largest value across ranks, with ties going to
  the lowest rank. Ranks hold vocabulary rows in order, and each rank's own
  argmax is already the lowest index among its ties. So the result is
  `torch.argmax` over the joined row: the lowest global index of the
  maximum.
- **NaNs:** a NaN wins and the first NaN's index is taken, as in
  `torch.argmax`.
- **The pair's type:** the pair travels as float32. That holds any fp16,
  bf16 or fp32 logit exactly, and any index below 2^24. A larger
  vocabulary is refused.
- **`LocalArgmaxHead`:** the split head that, while its `ids` flag is set,
  returns each row's token id (`[..., 1]`, long) in place of the logits.
  It shares the split head's weights.

`server/paged_exec.py`:

- **When it is used:** with `NANOSERVE_TP_LOCAL_ARGMAX=1` (or
  `local_argmax=True`), under tensor parallel, with the split head and no
  LoRA adapters. A decode step takes the local argmax only when every row
  is greedy and has no decoding constraint (`ids_step_ok`).
- **Every other step falls back:** a sampled row needs the full logits,
  and a JSON-schema constraint masks them before the argmax. Those steps,
  and every prefill, gather the full logits as before.
- **The workers follow rank 0:** rank 0 decides each step and sends the
  decision with it (`("step", tokens, ids)`), and each worker sets it
  on its state (`ids_from_lead`) before stepping. The workers can't decide for
  themselves: they never see the constraints. The two modes run different
  collectives, so every rank must make the same choice.
- **CUDA graphs:** with the switch on, each bucket gets a second recording
  with the head in ids mode. It reuses the alternate-recording slot that
  LoRA's skip-idle uses, which the switch excludes. All-greedy steps replay
  it; the rest replay the full-logits recording.
- **`ids_steps`** counts the steps that took the local argmax.

`server/batched.py`: `_sample_batch` takes a long `[B, 1]` tensor as the
step's tokens. It refuses one if any row samples or is constrained.

## Tests

`tests/test_tp_argmax.py`:

- **Single process:** each rank's pair, picked across ranks, equals
  `torch.argmax` over the joined row for 2, 3 and 4 ranks. The cases are:
  - vocabularies of 7, 8, 258 and 1,001, so some leave padding;
  - fp32, fp16 and bf16;
  - random and coarse values (many ties within and across ranks);
  - ties placed on both sides of a rank boundary and at the ends;
  - negative logits beside a zero padding column, and a rank holding only
    padding;
  - NaNs on one or both ranks, all -inf rows, and +inf ties.
- **Two and three gloo processes:** `gathered_argmax` on split random
  logits equals the full argmax, and every rank gets the same tokens. That
  includes vocabularies of 4,099 and 151,936 (Qwen's) with every winner at
  an odd index above 2,048. fp16 holds integers exactly only to 2,048 and
  bf16 to 256, so an index carried in either would round those away.
- **The split head in ids mode:** on two gloo processes, its token ids
  equal the full head's argmax, with a large bias that decides most rows.
- **The graph-replay choice, with a stub graph on CPU:** the ids recording
  is replayed on exactly the all-greedy steps, and the logits recording
  while a sampled row is live.
- **Serving on two gloo processes, the tiny model:**
  - with the switch on, both decode paths (gather and fused) give the
    unsharded model's tokens, with a request admitted mid-decode. Every
    decode step took the local argmax, and the worker adopted no token from
    rank 0;
  - with a sampled request in the batch, the output equals the switch-off
    run under the same seed. The local argmax was skipped for exactly the 3
    steps the sampled row was live.
- **The switch's parsing** and the guards: the state, the sampler (it
  takes token ids only as one column), and `enable`, which refuses a
  vocabulary of 2**24 or more at startup and logs the head it installed.

Not tested on CPU: the CUDA-graph recording itself in ids mode, and
NCCL's `all_gather_into_tensor` path. Both are exercised only by the GPU
session, which should also check that the ids recording's replays equal
the ids steps.

## Limits

- **Expected gain:** at most the gather's cost, about 1.5 ms of a 55 ms T4
  step at 7B batch 32 by PR 109's step A/B. Not measured yet.
- **Greedy only:** sampled and constrained traffic takes the full gather.
  A batch with one sampled row takes it for every row.

## Status since (2026-12-24)

- **Two Kaggle sessions have measured it on two T4s.**
  [docs/tp_local_argmax_t4.md](tp_local_argmax_t4.md) found no measurable
  per-step saving across separate runs.
  [docs/tp_argmax_alt_t4.md](tp_argmax_alt_t4.md) alternated both arms in
  one process after a steady warm-up and found 0.93 ms of GPU time saved a
  step.
- **The default:** on at two ranks since Control's approval after the second
  session. `NANOSERVE_TP_LOCAL_ARGMAX=0` turns it off. Other sizes stay off
  unless `=1`.
- **Unchanged:** sampled and constrained steps, and prefill, still take the
  full gather.
