# Compiled layers on the speculative path, on a T4: the prediction

Written 2026-12-17, before the session it predicts. The text up to the
outcome is frozen once pushed; corrections go in dated addenda.

## What changes

PR 90's session ran the speculative path with torch.compile'd layers in
the draft and the target's verify in one unscored part. Code reached 1.66x
there, but against the target's graphed plain decode _without_ compiled
layers. If compiled layers become the setting, the plain decode they are
scored against gets them too, so this session scores against a compiled
graphed plain decode and reports the uncompiled one beside it.

- `DraftSpecEngine(graph_compile=True)` records compiled layers in the
  graphed drafter and verifier the engine builds, and
  `merge_catchup=True` passes PR 90's merged catch-up to that drafter.
  Both are off by default, and neither changes a drafter or verifier
  passed in.
- `scripts/spec_draft_profile.py --plain-compile` records compiled layers
  in the graphed plain decode. `--pair-graphed` times that decode inside
  every served run, next to the speculative one: the arms run eager plain,
  graphed plain, speculative in even runs and the reverse in odd ones. Each
  run's speedup is its own graphed plain step over its speculative step,
  and a group's speedup is the mean of those.
- Every arm's wall-clock start and end is recorded, along with the
  machine's offset from UTC. The scorer pools the GPU samples (every
  0.5 s: SM clock, power) that fall inside each arm's windows. That gives
  a clock and power reading per arm, where PR 90 had one per part, and
  PR 90's part-to-part comparison lost 4.7% to the clock.

## Where the bands come from

From PR 90's committed session ([results/spec_catchup_t4](../results/spec_catchup_t4)):

- The graphed plain step was 0.950 and 0.966 of the one-token graphed
  verify in the two uncompiled parts (16.82 against 17.71 ms, 17.64
  against 18.26). The compiled verify took 16.35 ms, so a compiled
  graphed plain step should take about 15.66 ms. That is 1.109x faster
  than the uncompiled one measured in the same part (17.37 ms).
- Dividing that part's 1.66x, 1.48x and 1.18x by 1.109 gives 1.49x on
  code, 1.34x on rewrites and 1.07x on prose against a compiled plain
  decode.
- The speculative step on code was 10.49 ms compiled and 11.90 ms
  uncompiled, 1.135x, across parts at different clocks.

## Is 1.8x reachable?

No, not with these two models on a T4, and not by any further cut to the
drafting cost.

- A code token costs 10.49 ms with compiled layers. 1.8x against a 15.66
  ms compiled plain step needs 8.70 ms, so each 4.82-token round would
  have to lose 8.6 ms of its 50.6. That is 28% of its 31.2 ms of drafting
  with the verify unchanged.
- The catch-up is 6.37 ms of each code round (1.32 ms a token). With it
  free, a token would cost 9.17 ms: 1.71x.
- The served draft length already matches the best fixed length, and the
  0.5B is the smallest model that shares the tokenizer.

So the code row stays under 1.8x. Getting there would take a draft that
agrees with the target more often, or a cheaper target step, which this
session does not try. I predict the best this line reaches against a fair
baseline is about 1.5x.

## The prediction

| item | predicted                                                                                                                                                                                                                                                                                                                                                       |
| ---- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1    | the session as written: setup clean at the pushed commit, the tests pass with the CUDA tests run, both parts return 0 with the arguments below; every graphed draft, verify and plain forward replays a graph, catch-ups are merged in both parts, every served run times its three arms in the order written, and every arm has GPU samples inside its windows |
| 2    | the graphed plain decode, part uc's step over part cc's: 1.04x to 1.18x                                                                                                                                                                                                                                                                                         |
| 3    | code against the compiled graphed plain decode (part cc, paired): 1.4x to 1.6x                                                                                                                                                                                                                                                                                  |
| 4    | rewrites: 1.25x to 1.45x                                                                                                                                                                                                                                                                                                                                        |
| 5    | prose: 0.98x to 1.16x                                                                                                                                                                                                                                                                                                                                           |
| 6    | code at least 1.4x in each run order                                                                                                                                                                                                                                                                                                                            |
| 7    | the lever: the speculative step on code, part uc's over part cc's: 1.06x to 1.2x                                                                                                                                                                                                                                                                                |
| 8    | in each part, the speculative arm's mean SM clock is 0.97 to 1.03 of the graphed plain arm's, with at least 10 samples in each                                                                                                                                                                                                                                  |
| 9    | the row, code against the compiled graphed plain decode at 1.8x or more: missed                                                                                                                                                                                                                                                                                 |

Unscored: part uc's code against its own uncompiled graphed plain decode
(PR 90 measured 1.48x, timed once per group, not paired), the power per
arm, the speedup against eager plain, the fixed draft lengths, and the
rows that match plain greedy token for token.

## The session

One Kaggle T4 session, `scripts/kaggle_spec_compile.py` at the commit that
pushes this text, scored by `bench/spec_compile_t4_summary.py` as
committed with it. Both parts run `--draft-graph --verify-graph
--plain-graph --merge-catchup --pair-graphed`:

- **uc:** no compiled layers; 3 served runs, fixed length 4 (cap 15 min).
- **cc:** `--draft-compile --verify-compile --plain-compile`; 5 served
  runs, fixed lengths 2, 4 and 6 (cap 25 min).

The tests part comes first (cap 10 min). About 0.45 GPU-hours, capped at
1.0, logged in the ledger before the push.
