# The draft model through the CUDA-graphed step, on a T4: the prediction

Written on 2026-12-17, before the session, and pushed before it starts.
Text above the first dated addendum is never edited after the push; a test
holds it to its pushed bytes.

## What the profile found, and the one lever

The roadmap asks that speculative decoding give 1.8x or better on greedy
generation. With Qwen2.5-0.5B-Instruct drafting for the 1.5B at batch 1 the
Mac measured 1.40x on code. A Kaggle T4 session profiled the same engine
([summary](../results/spec_draft_profile_t4/summary.json)): there it is a
loss, 0.87x on code, 0.80x on structured rewrites and 0.68x on open prose.
The draft model is the limit. Both models run the eager Hugging Face
forward, which on this card is bound by the host, so a draft step costs 29.1
ms against 33.5 ms for a target step, 87% of it, and a round on code spends
147 of its 188 ms drafting. With a free draft the best fixed draft length
would give 6.1x on code; with perfect acceptance and the measured costs,
1.13x; with a verify forward at the price of one plain step, 1.01x.

The lever is the draft step's cost, and nothing else: `GraphedDrafter`
(`server/spec_draft.py`, `DraftSpecEngine(draft_graph=True)`) steps the
draft model through the one-row CUDA-graphed decode path, a replay per
drafted token. The drafting policy, the draft model, and the target's
verify forward (still the eager one) are unchanged.

## The session

One Kaggle T4 session (`scripts/kaggle_spec_graph.py`) at the commit that
adds this file, in this order, each part `scripts/spec_draft_profile.py`
with Qwen2.5-1.5B-Instruct drafted by Qwen2.5-0.5B-Instruct, 128 tokens,
the served policy's longest draft 6:

1. setup: clone at the pinned commit, `uv sync`; the tree must be clean.
2. tests: `tests/test_spec_draft_graph.py` and
   `tests/test_spec_draft_profile.py`. If any fails, the session stops.
3. eager1: the eager drafter, 3 served runs, fixed length 6 only.
4. graph: `--draft-graph --plain-graph`, 5 served runs, fixed lengths
   1, 2, 3, 4, 6, 8 and 12.
5. eager2: as eager1.
6. compiled: `--draft-graph --draft-compile`, 3 served runs, fixed length 6
   only. Reported, not scored; its failure does not void the session.

Planned about 0.7 GPU-hours; the parts' time limits sum to under 1.2. Logged
in the GPU ledger.

## Two baselines

A part's speedup is its speculative engine's seconds per token after the
first against a plain greedy decode's, in the same part.

- **Eager plain**: the naive engine on the same eager forward the verify
  step uses. This is the baseline of the README's Mac figure and of the
  profile above.
- **Graphed plain**: the target's own greedy decode through the same
  one-row graphed step (`--plain-graph`), the fastest plain decode this
  repository has at batch 1. Earlier sessions served 45.9 to 48.3
  tokens/s with the graphed engine at concurrency 1 on this card, about 21
  ms a token.

The roadmap row is scored against graphed plain: a speedup over a plain
decode the repository itself beats is not the row's speedup.

## The prediction

Figures are means over the part's served runs unless a range is given.
Bands are inclusive.

| item | prediction                                                                                                                                                                                                              |
| ---- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1 | the session runs as written: setup at the pinned commit with a clean tree, the tests pass with the CUDA test run, parts 3 to 5 return 0, and in part 4 every forward asked of the graphed draft model and of the graphed plain decode replayed a graph (`graph_steps` equals `feeds`) |
| 2 | the draft model's step through the graph, the median of 30 timed forwards as in the profile: 6 to 13 ms (the eager step was 29.1 ms) |
| 3    | code, against eager plain: 1.45x to 2.2x                                                                                                                                                                                |
| 4    | structured rewrites, against eager plain: 1.25x to 1.9x                                                                                                                                                                 |
| 5    | open prose, against eager plain: 1.0x to 1.4x                                                                                                                                                                           |
| 6    | the eager drafter is a loss on code in both eager parts: under 0.95x in each                                                                                                                                            |
| 7 | code, against graphed plain: 0.8x to 1.3x |
| 8    | the row: missed                                                                                                                                                                                                         |

Items 3 to 5 follow from the profile's rounds with only the draft forwards
repriced: a round on code feeds the drafter 5.65 tokens and spends
40.4 ms on the verify forward and the rest for 4.82 tokens committed, so at
a draft step of d ms it takes 5.65 d + 40.4 ms against 34.0 ms a plain
token: 1.44x at d = 13 and 2.21x at d = 6. The same arithmetic gives 1.27x
to 1.87x on rewrites and 1.00x to 1.38x on prose. Item 7 is the code round
against a graphed plain token of 17 to 21 ms: 0.72x to 1.36x at the ends,
1.07x at a draft step of 8 ms and a plain token of 19 ms, which is what I
expect. Either way the verify forward, still eager at about 40 ms, is then
most of the round, and the row needs it graphed as well.

## The rule for the row

- **met**: item 1 holds and the code speedup against graphed plain in part
  4 is 1.8x or more;
- **missed**: item 1 holds and it is under 1.8x;
- **not called**: item 1 fails.

Reported beside it, unscored: the same against eager plain, each group's
rows that match plain decoding token for token (in fp16 a verify forward of
several tokens rounds differently from one token at a time, and the profile
session already saw one prose row of three leave plain greedy), the fixed
lengths, the compiled part, and the GPU's clock, power and throttle reasons
per part.

A session that fails in setup or in a part for a reason in the host, not in
the code (no GPU, a quota stop, a network failure), may be rerun once at
the same commit; a dated addendum says so before the rerun's results are
read.

## 2026-12-17: the outcome

**8 of 8 items hit; the 1.8x row is missed.** One Kaggle T4 session at
`277d015`, the commit that pushed the text above (kernel log 1.1 s to
2,206.7 s, about 0.61 GPU-hours, in the ledger). Files in
[results/spec_graph_t4](../results/spec_graph_t4), scored by
`bench/spec_graph_t4_summary.py` as committed with the prediction.

| item | predicted | measured | hit |
| --- | --- | --- | --- |
| 1 | the session as written, every graphed forward a replay | setup clean at the commit, 59 tests passed with the CUDA test run, parts 3 to 5 rc 0; 19,043 of 19,043 draft forwards and every graphed plain forward replayed | yes |
| 2 | draft step 6 to 13 ms | 7.2 ms (eager in the same part: 32.3) | yes |
| 3 | code vs eager plain 1.45x to 2.2x | 2.14x (2.12 to 2.19) | yes |
| 4 | rewrites 1.25x to 1.9x | 1.85x (1.81 to 1.89) | yes |
| 5 | prose 1.0x to 1.4x | 1.36x (1.35 to 1.38) | yes |
| 6 | eager drafter under 0.95x on code in both eager parts | 0.86x and 0.90x | yes |
| 7 | code vs graphed plain 0.8x to 1.3x | 1.01x | yes |
| 8 | the row missed | missed | yes |

What it shows:

- The lever did what it was for. The draft step fell from 29.7 ms (eager1)
  to 7.2 ms, and a round on code from 204.3 ms to 80.5: 38.0 ms drafting,
  42.2 verifying. Acceptance did not move (4.82 tokens a round on code, as
  in the profile).
- Against the target's own graphed decode, 58.4 tokens/s (17.1 ms a token),
  draft-model speculation only breaks even on code (1.01x) and loses on
  rewrites (0.85x) and prose (0.63x). The verify forward is still the
  eager one and now costs more than the drafting: 42.2 of the 80.5 ms. That is
  the next lever, not this one.
- That baseline is the strongest plain decode here: a bare loop of graph
  replays with one host sync per request, while the speculative figure is
  the served engine, which syncs every round. Against the served graphed
  engine's 45.9 to 48.3 tokens/s at concurrency 1 in earlier sessions on
  this card (other sessions, so only a reading), the code figure would be
  about 1.22x to 1.28x: the row is missed either way.
- The best fixed draft length against eager plain was 8 on code (2.16x),
  6 on rewrites (1.96x) and 3 on prose (1.42x); the served policy is within
  2% of the best on code.
- Compiled layers inside the draft model's recording (part 6, unscored)
  took the draft step to 6.2 ms and code to 2.28x against eager plain.
- Rows that match plain greedy token for token: 3 of 3 on code and
  rewrites; 2 of 3 on prose in every speculative run, as in the profile.
  The graphed plain decode also matched 2 of 3 on prose: in fp16 the
  graphed step rounds differently from the eager one on that row.
- The GPU ran near its top clock in the graphed parts (mean 1,439 and
  1,445 MHz) and lower in the eager ones (1,189 and 1,231 MHz), where the
  host-bound forward leaves the card idle between launches. Each part's
  speedup is against plain decoding in the same part.
