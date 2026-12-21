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

## 2026-12-20: the outcome

The session ran on one Kaggle T4 (torch 2.15.0, Triton 3.9.0), with main at
2e8e617 and the fix at c4e81de, clean clones of both. The tests passed (45),
and every part exited 0. Scored by `bench/compile_recompiles_summary.py`:
[results/compile_recompiles_t4/summary.json](../results/compile_recompiles_t4/summary.json),
from the [session](../results/compile_recompiles_t4/session).

Item 1 holds. Each main part logged one recompile-limit hit, and neither fix
part logged any.

| figure | main1 | fix1 | fix2 | main2 | fix / main, main first | fix / main, fix first | noise floor | changed |
|---|---|---|---|---|---|---|---|---|
| verify, 7 rows (ms) | 17.66 | 16.97 | 16.97 | 17.96 | 0.960 | 0.945 | 1.7% | yes |
| draft step (ms) | 6.05 | 6.20 | 6.22 | 6.16 | 1.024 | 1.010 | 1.7% | no |
| graphed plain step, code (ms) | 15.90 | 15.72 | 15.80 | 15.85 | 0.989 | 0.997 | 0.5% | no |
| paired speedup, code | 1.565 | 1.571 | 1.577 | 1.556 | 1.004 | 1.014 | 0.6% | no |

The fix changes one figure. The target's verify for 7 rows is 4.0% faster
when main runs first and 5.5% faster when the fix runs first, against a
same-code spread of 1.7%. The direction the prediction left open is faster.
The other three figures stay within their noise floors. That includes the
served speedup over the compiled plain decode on code, which rose in both
orders but by less than the floor in the main-first order, so no served
speedup is claimed. main1 ran at a lower mean SM clock (1,167 MHz against
1,263 to 1,290 for the other parts). The fix-first pair ran at about equal
clocks (1,290 and 1,263 MHz) and shows the larger gain, 5.5%.

The plain-step row is scored as the prediction names it: 1000 / the part
result's `graphed_plain_tok_s`, which the wrapper rounds to 0.1 tok/s. That
rounding decides this row. The unrounded steps from each profile's
`plain_graph.step_s` (15.887, 15.731, 15.790, 15.856 ms in the order main1,
fix1, fix2, main2) give ratios of 0.9902 and 0.9958 against a floor of
0.0037. The scored ratios are 0.9890 and 0.9968 against 0.0047. Unrounded,
the compiled plain decode is 1.0% and 0.4% faster with the fix in the two
orders. The verdict stays as the rule scores it, no change, and the
unrounded figures are reported beside it in the summary (`plain_step_ms_raw`).

Token exactness against the eager plain decode, three rows per group (the
summary's `exactness`). Code and rewrite: 3 of 3 rows exact in every arm of
every part. Prose differs in one row. On main, the compiled graphed plain
decode matched 2 of 3 prose rows and the speculative arms 3 of 3; with the
fix, the plain decode matched 3 of 3 and the speculative arms (every served
run and the fixed length) 2 of 3. So on the T4 the fix changes one prose
row's greedy text on the compiled speculative path, and one on the compiled
plain decode, the other way. Both parts of each clone agree, so this is the
compiled code's arithmetic, not run-to-run noise.
