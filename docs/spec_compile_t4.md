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


## 2026-12-17: the outcome

**8 of 9 items hit; the 1.8x row is missed, as predicted.** One Kaggle T4
session at `8dfef5a`, the commit that pushed the text above (kernel log
1.9 s to 1,320.3 s, about 0.37 GPU-hours, in the ledger).
Files in [results/spec_compile_t4](../results/spec_compile_t4), scored by
`bench/spec_compile_t4_summary.py` as committed with the prediction.

| item | predicted | measured | hit |
| --- | --- | --- | --- |
| 1 | the session as written | setup clean at the commit, 94 tests passed with the CUDA tests run, both parts rc 0; every graphed forward replayed; 681 and 1,415 merged catch-ups; every served run timed its three arms in order, with samples in every arm | yes |
| 2 | graphed plain, uc over cc, 1.04x to 1.18x | 1.06x (16.73 to 15.74 ms) | yes |
| 3 | code 1.4x to 1.6x | 1.53x | yes |
| 4 | rewrites 1.25x to 1.45x | 1.38x | yes |
| 5 | prose 0.98x to 1.16x | 1.10x | yes |
| 6 | code at least 1.4x in each order | 1.53x with graphed plain first, 1.52x with spec first | yes |
| 7 | the lever 1.06x to 1.2x | 1.12x (11.64 to 10.35 ms) | yes |
| 8 | spec's SM clock 0.97 to 1.03 of graphed plain's | 1.25 in uc, 1.28 in cc | no |
| 9 | the row missed | missed | yes |

What it shows:

- With compiled layers in the draft, the verify and the plain decode they
  are scored against, speculation gives 1.53x on code, 1.38x on rewrites and
  1.10x on prose. Each figure is the mean of per-run ratios against a
  graphed plain decode timed in the same run. Without compiled layers the
  same paired measure gives 1.44x, 1.30x and 1.04x.
- The compiled plain step took 15.74 ms, near the 15.66 estimated. The
  uncompiled one took 16.73 ms here, not the 17.37 of PR 90's compiled
  part that the estimate started from, so the gain was 1.06x rather than
  1.109x, and code came out above the 1.49x expected.
- Item 8 missed because the T4 holds its power, not its clock. Every
  sample in the speculative and graphed plain arms carries the software
  power-cap reason, at 67.0 and 67.1 W in part cc. The graphed plain decode
  keeps the card busier and draws that power at a lower clock: 933 MHz
  against 1,191 for the speculative arm and 1,567 for eager plain. The clock
  gap is a property of each workload under the cap, not drift over time.
  The speedups above are at equal power; at equal clock they would differ,
  by an amount this session cannot give. A part's mean clock mixes its
  arms' clocks, so the part-to-part clocks PR 90 compared said less than
  they seemed to.
- 1.8x is out of reach, as predicted. A code token costs 10.35 ms against
  the 8.75 ms that 1.8x of a 15.74 ms plain step needs.
- The round on code is 48.4 ms for 4.82 tokens, 30.7 of them drafting. The
  merged catch-up took 6.11 ms and a single draft step 6.08.
- Against eager plain, the best fixed length in part cc was 4 on code
  (3.42x), 2 on rewrites (3.03x) and 2 on prose (2.58x); the served
  policy gave 3.41x, 3.06x and 2.46x.
- Rows that match eager plain token for token: 3 of 3 on code and
  rewrites in every arm of both parts. On prose the graphed plain decode
  matched 2 of 3 in both parts, as did every speculative arm in part uc
  and fixed length 2 in part cc; the served policy and fixed lengths 4
  and 6 in part cc matched 3.
