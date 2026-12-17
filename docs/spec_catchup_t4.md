# The drafter's two catch-up tokens in one step, on a T4: the prediction

Written on 2026-12-17, before the session, and pushed before it starts.
Text above the first dated addendum is never edited after the push; a test
holds it to its pushed bytes.

## What the last session's rounds say, and the one lever

With both models on the CUDA-graphed step ([spec_verify_t4.md](spec_verify_t4.md)),
Qwen2.5-0.5B-Instruct drafting for the 1.5B on a T4 gave 1.36x on code
against the target's own graphed decode, short of the roadmap's 1.8x. A
code round took 58.5 ms for 4.82 tokens, 39.7 of them drafting. The
recorded rounds (`results/spec_verify_t4/session/gv`) show where:

- A draft forward costs 7.0 to 7.1 ms however it is fed: 7.09 timed
  alone, 7.04 as a round's one catch-up token, 14.15 for two catch-up
  tokens queued back to back. Each step is the GPU's own time, so neither
  queuing the steps into one recording nor feeding them without a wait
  takes much off it.
- The served policy's drafts are as good as the best fixed length (2.76x
  against 2.73x at length 4 on code): tuning the length has under 3% to
  give on any group.
- No smaller model shares the tokenizer: the 0.5B is the family's
  smallest.
- After a fully accepted round the drafter is two tokens behind (the
  draft's last and the target's bonus) and feeds them one step each: 58%
  of code rounds, 56% of rewrites and 40% of prose, at 14.15 ms against
  7.04 for one.

The lever is that last point and nothing else: `GraphedDrafter(merge_catchup=True)`
(`server/spec_draft.py`) feeds the two catch-up tokens as two virtual rows
of one replay, as the target's verify does (`server/spec_graph.py`). The
fused attention launch writes a row's KV and attends in one kernel, so the
two-row step is recorded without it, while the one-row step keeps it
(`GraphedDecode(before_capture=...)`). Drafts, acceptance and the target's
verify are unchanged.

## The session

One Kaggle T4 session (`scripts/kaggle_spec_catchup.py`) at the commit that
adds this file, in this order, each part `scripts/spec_draft_profile.py`
with Qwen2.5-1.5B-Instruct drafted by Qwen2.5-0.5B-Instruct, 128 tokens,
the served policy's longest draft 6, `--draft-graph --verify-graph
--plain-graph`:

1. setup: clone at the pinned commit, `uv sync`; the tree must be clean.
2. tests: `tests/test_spec_draft_graph.py` and
   `tests/test_spec_draft_profile.py`, the CUDA tests run. If any fails or
   is skipped, the session stops.
3. gv: the last session's lever alone (catch-up fed a token a step), 3
   served runs, fixed length 6.
4. mc: `--merge-catchup`, 5 served runs, fixed lengths 1, 2, 3, 4, 6, 8
   and 12.
5. compiled: mc with `--draft-compile --verify-compile`, 3 served runs,
   fixed length 6. Reported, not scored; its failure does not void the
   session.

Planned about 0.6 GPU-hours; the parts' time limits sum to under 1.2.
Logged in the GPU ledger.

## The baselines

As in the last two sessions. A part's speedup is its speculative engine's
seconds per token after the first against a plain greedy decode's, in the
same part. **Graphed plain** is the target's own greedy decode through the
one-row graphed step; the row is scored against it. **Eager plain** is the
naive engine on the eager forward.

## The prediction

Figures are means over the part's served runs unless a range is given.
Bands are inclusive.

| item | prediction |
| --- | --- |
| 1 | the session runs as written: setup at the pinned commit with a clean tree, the tests pass with the CUDA tests run, parts 3 and 4 return 0 as written, every graphed draft, verify and plain forward in both replayed a graph (`graph_steps` equals `feeds`), part 4 merged catch-ups and part 3 none |
| 2 | the two catch-up tokens in one step, the median of 30 timed steps: 6.5 to 10 ms (two single steps: 14.15 ms last session) |
| 3 | code, against graphed plain: 1.35x to 1.55x |
| 4 | structured rewrites, against graphed plain: 1.2x to 1.42x |
| 5 | open prose, against graphed plain: 0.95x to 1.15x |
| 6 | the lever's own effect: code against graphed plain in part 4 over the same in part 3: 1.03x to 1.12x |
| 7 | drafting per code round, part 3 minus part 4: 2.5 to 5.5 ms |
| 8 | the row: missed |

The arithmetic, from the last session's rounds: a two-row step costs about
what the target's does over its one-row step (18.2 against 16.9 ms, 1.08),
so 7.6 ms. A code round then saves (14.15 - 7.6) x 0.58 = 3.8 ms of its
58.5: 1.07x, and code goes from 1.36x to about 1.45x. The same gives about
1.31x on rewrites (3.7 ms saved of 50.7) and 1.05x on prose (2.6 of 40.5).
1.8x on code would need the round at about 45 ms: this lever cannot reach
it, and the row is predicted missed.

## The rule for the row

- **met**: item 1 holds and code against graphed plain in part 4 is 1.8x
  or more;
- **missed**: item 1 holds and it is under 1.8x;
- **not called**: item 1 fails.

Reported beside it, unscored: the merged step's cost beside one and two
single steps, the graphed verify's cost by length, each group's rows that
match plain decoding token for token, the fixed lengths, the round's
accounting, the compiled part, and the GPU's clock, power and throttle
reasons per part.

A session that fails in setup or in a part for a reason in the host, not in
the code (no GPU, a quota stop, a network failure), may be rerun once at
the same commit; a dated addendum says so before the rerun's results are
read.

## 2026-12-17: the outcome

**7 of 8 items hit; the 1.8x row is missed.** One Kaggle T4 session at
`3ef7ebb`, the commit that pushed the text above (kernel log 1.3 s to
1,544.4 s, about 0.43 GPU-hours, in the ledger). Files in
[results/spec_catchup_t4](../results/spec_catchup_t4), scored by
`bench/spec_catchup_t4_summary.py` as committed with the prediction.

`3ef7ebb` was pushed with one failing test, `tests/test_spec_graph_t4.py`,
which pins the runner's drafter line as text and which my edit had split;
the gate run's failure was not checked before the push. The session's
tests do not include that file. `161f649` restores the line and adds the
merged count beside it; the runner writes the same keys either way.

| item | predicted | measured | hit |
| --- | --- | --- | --- |
| 1 | the session as written, every graphed forward a replay, catch-ups merged in part 4 only | setup clean at the commit, 85 tests passed with the CUDA tests run, parts 3 and 4 rc 0; every draft, verify and graphed plain forward replayed; 2,202 merged catch-ups in part 4, none in part 3 | yes |
| 2 | the merged step 6.5 to 10 ms | 7.95 ms (two single steps in the same part: 14.28) | yes |
| 3 | code vs graphed plain 1.35x to 1.55x | 1.48x | yes |
| 4 | rewrites 1.2x to 1.42x | 1.34x | yes |
| 5 | prose 0.95x to 1.15x | 1.07x | yes |
| 6 | the lever on code, part 4 over part 3, 1.03x to 1.12x | 1.07x (1.38x in part 3) | yes |
| 7 | drafting per code round, part 3 minus part 4, 2.5 to 5.5 ms | 1.88 ms (38.88 to 37.00) | no |
| 8 | the row missed | missed | yes |

What it shows:

- The lever did what it was for. Two catch-up tokens took 7.95 ms in one
  step against 14.28 in two, and the catch-up per code round fell from
  10.97 ms to 7.99, the 3.0 ms item 7 was written for.
- Item 7 missed because the steps after the catch-up cost more in part 4:
  the same 4.03 a round at 7.21 ms each against 6.93 in part 3, 1.09 ms a
  round more. The card was slower in that part: the unchanged graphed
  plain decode ran 56.7 tokens/s against 59.5 in part 3, and the mean SM
  clock was 1,360 MHz against 1,405. The session cannot tell that apart
  from a cost of the new state's one-row step. The speedups are against
  graphed plain in the same part, so they carry the card's speed with
  them; item 7 is a difference in milliseconds across parts and does not.
- Against the target's own graphed decode, speculation now gives 1.48x on
  code, 1.34x on rewrites and 1.07x on prose. 1.8x on code is still out of
  reach: the round is 56.0 ms for 4.82 tokens, 37.0 of them drafting.
- With compiled layers in both recordings (part 5, unscored), the merged
  step took 6.22 ms, the single draft step 6.27, and code reached 1.66x
  against graphed plain (rewrites 1.48x, prose 1.18x).
- The best fixed draft length against eager plain was 4 on code (2.92x),
  2 on rewrites (2.59x) and 2 on prose (2.23x). The served policy (longest
  6) did as well on code and rewrites (2.93x and 2.61x) and 7% worse on
  prose (2.07x).
- Rows that match plain greedy token for token: 3 of 3 on code and
  rewrites in every served run of parts 3 and 4; 2 of 3 on prose, as in
  the graphed plain decode.
