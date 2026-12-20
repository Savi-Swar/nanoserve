# Compiled layers without per-layer recompiles, on a T4: the prediction

Written 2026-12-20, before the session it predicts. The text up to the
outcome is frozen once pushed; corrections go in dated addenda.

## The change

`kernels/graph_step.compiled_layers` compiles each decoder layer's forward.
The layers share one code object, so they should share one compiled graph
per batch bucket. With fused attention off (`spec_graph`, and the draft
model's graphed verify and plain decode in `scripts/spec_draft_profile.py`),
the attention module passes its int `layer_idx` to `NanoPagedCache.update`
inside the traced code. Dynamo guards that int as a constant, so every
layer took its own cache entry for every bucket. At 28 layers (Qwen2.5-1.5B)
and `spec_graph`'s 9 buckets that is past dynamo's limit of 64 entries.
After the limit, the remaining layers ran eager inside the CUDA graph
capture. The fused path, which the served default uses, was never affected.

The fix: while the layers are compiled, each `layer_idx` is a 0-d CPU tensor,
which becomes a graph input instead of a guarded constant, and
`NanoPagedCache.update` runs outside dynamo. On CPU with dynamo's eager backend
(`tests/test_compiled_layers.py`):

| unfused attention, compiled capture | before                          | after            |
| ----------------------------------- | ------------------------------- | ---------------- |
| 4 layers, 3 buckets                 | 33 graphs                       | 24               |
| 8 layers, 3 buckets                 | 45 graphs                       | 24               |
| 28 layers, 9 buckets                | 103 graphs, recompile limit hit | 72, no limit hit |

## What the session measures

`scripts/kaggle_recompiles.py`, one Kaggle T4 session, has two clones: main
before the fix (2e8e617) and the fix. Each part runs PR 91's compiled
setting of `scripts/spec_draft_profile.py`: graphed and compiled draft,
verify and plain decode, merged catch-up and paired plain timing. Each part
has 3 served runs at fixed length 6. The part order is main1, fix1, fix2,
main2. main1 then fix1 is the main-first order, and fix2 then main2 is the
fix-first order. Each part counts the log lines where dynamo hit its
recompile limit.

The speed figures are the median verify cost for 7 rows (`verify7_ms`), the
median draft step (`draft_step_ms`), the graphed plain decode step on code
(1 / `graphed_plain_tok_s`), and the code group's mean paired speedup over
that plain decode.

## How it is scored

1. Mechanism. Both main parts log at least one recompile-limit hit, and
   neither fix part logs any.
2. Each figure gets two order ratios, fix1 / main1 and fix2 / main2. Its
   noise floor is the larger same-code spread, |main2 / main1 − 1| or
   |fix2 / fix1 − 1|.
3. A figure changed only if both order ratios fall on the same side of 1,
   and each is further from 1 than the noise floor.
4. If no figure changed, the fix is speed-neutral on this path, and nothing
   is claimed beyond the recompile counts.
5. If a figure changed, the change is stated with both order ratios and the
   noise floor beside it.

Prediction: item 1 holds. `verify7_ms` (28-layer target, many verify buckets)
is the figure most likely to move. Its direction is not predicted: compiled
layers in place of eager ones should be faster, but `update` now runs
outside the graph region, which adds a graph break per layer during
capture. The replayed CUDA graph records kernels either way.
