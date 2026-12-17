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
