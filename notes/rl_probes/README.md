# Sparse-reward and sampler probes (PR 117 review, 2026-12-24)

**Why these exist:** while writing PR 117, a loop on a sparse synthetic reward
(the share of 'a' bytes, ~1% of completions have one) learned on the HF
backend and not on nanoserve, in 2 of 2 seeds each. Verifier 2 asked for the
evidence that this was luck and not a sampler bias. These two scripts are
the evidence. They run on CPU on the tiny model (tests/tiny.py) and write a
log and a JSON file each.

- `sparse_probe.py` → `sparse_probe.log`, `sparse_probe.json`
- `sparse_probe2.py` → `sparse_probe2.log`, `sparse_probe2.json`

## What they show

1. **The sampler is the reference sampler.** With top-p 1.0,
   `server/batched.py`'s `_sample_rows` returns the same tokens as
   `torch.multinomial(torch.softmax(logits / T), 1)` under the same seed (5
   seeds × 512 rows, temperature 0.7).
2. **No tail bias.** Each sampler drew 400,000 tokens from one fixed logit
   row, and tokens with probability in [1e-3, 2e-2] were compared with
   their exact softmax probability (99 tokens, 46% of the mass).
   - **The first run** gave χ² 134.5 for `_sample_rows` (p ≈ 0.01) and 86.1
     for the reference.
   - **Repeated at seeds 0-4,** the p-values were 0.48, 0.40, 0.26, 0.07,
     0.43 for `_sample_rows` and 0.34, 0.51, 0.92, 0.28, 0.24 for the
     reference.
   - The first run was a draw. Given item 1, the two differ only in their
     random numbers.
3. **Same outputs from both backends.** Over 1,280 completions each, mean
   length was 11.95 for both, EOS share 1.09% vs 1.17%, and the share of
   completions containing an 'a' 0.0109 for both (by position:
   sparse_probe.log).
4. **The engine equals the policy after every step.** The max absolute logit
   difference between engine and policy, after every one of 30 steps of
   every nanoserve run, is 0.
5. **First draws do not match token for token under one seed**; their counts
   agree (e.g. token 49: 144 vs 145 of 256). An earlier note in the PR said
   they match; that was wrong.
6. **The learning gap is within noise.**
   - **Setup:** the loop on the sparse reward, 30 steps, at seeds 0-31 on
     each backend.
   - **Last-5 mean reward:** nanoserve median 0.134 (mean 0.213), HF median
     0.178 (mean 0.272).
   - **Rose by more than 0.05:** 28 of 32 seeds on nanoserve, 31 of 32 on HF.
   - **Test (stated before the run, in sparse_probe2.py):** two-sided
     Mann-Whitney on the last-5 means, p = 0.12, so not a difference.
   - **The 24 seeds run after the question was raised (8-31):** p = 0.39,
     and HF ends higher in 13 of 24 paired seeds.
   - 32 seeds can't exclude a small effect; they exclude the 0-of-2 vs
     2-of-2 reading.
