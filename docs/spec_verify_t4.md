# The target's verify through the CUDA-graphed step, on a T4: the prediction

Written on 2026-12-17, before the session, and pushed before it starts.
Text above the first dated addendum is never edited after the push; a test
holds it to its pushed bytes.

## Where the last session left it, and the one lever

The roadmap asks that speculative decoding give 1.8x or better on greedy
generation. With the draft model stepping through the CUDA-graphed decode
path ([spec_graph_t4.md](spec_graph_t4.md)), Qwen2.5-0.5B-Instruct drafting
for the 1.5B at batch 1 on a T4 gave 2.14x on code against eager plain
decoding but 1.01x against the target's own graphed decode (58.4 tokens/s,
17.1 ms a token). A round on code took 80.5 ms for 4.82 tokens: 38.0 ms
drafting and 42.2 ms in the target's verify forward, which is still the
eager Hugging Face forward.

The lever is that verify forward, and nothing else: `GraphedVerifier`
(`server/spec_draft.py`, `DraftSpecEngine(verify_graph=True)`) verifies a
round's 1 + k tokens as virtual rows of one replay of the graphed decode
step, as `spec_graph` verifies prompt-lookup drafts
(`server/spec_graph.py`). The draft model stays on the graphed step of the
last session; the drafting policy and acceptance are unchanged.

## The session

One Kaggle T4 session (`scripts/kaggle_spec_verify.py`) at the commit that
adds this file, in this order, each part `scripts/spec_draft_profile.py`
with Qwen2.5-1.5B-Instruct drafted by Qwen2.5-0.5B-Instruct, 128 tokens,
the served policy's longest draft 6, `--draft-graph --plain-graph`:

1. setup: clone at the pinned commit, `uv sync`; the tree must be clean.
2. tests: `tests/test_spec_draft_graph.py` and
   `tests/test_spec_draft_profile.py`, the CUDA tests run. If any fails or
   is skipped, the session stops.
3. dg: the eager verify (the last session's lever alone), 3 served runs,
   fixed length 6.
4. gv: `--verify-graph`, 5 served runs, fixed lengths 1, 2, 3, 4, 6, 8
   and 12.
5. compiled: gv with `--draft-compile --verify-compile`, 3 served runs,
   fixed length 6. Reported, not scored; its failure does not void the
   session.

Planned about 0.6 GPU-hours; the parts' time limits sum to under 1.2.
Logged in the GPU ledger.

## The baselines

As in the last session. A part's speedup is its speculative engine's
seconds per token after the first against a plain greedy decode's, in the
same part. **Graphed plain** is the target's own greedy decode through the
one-row graphed step, a bare replay loop and the strongest plain decode
here; the row is scored against it. **Eager plain** is the naive engine on
the eager forward.

## The prediction

Figures are means over the part's served runs unless a range is given.
Bands are inclusive.

| item | prediction |
| --- | --- |
| 1 | the session runs as written: setup at the pinned commit with a clean tree, the tests pass with the CUDA tests run, parts 3 and 4 return 0 as written, every graphed draft forward in both and every graphed verify and graphed plain forward in part 4 replayed a graph (`graph_steps` equals `feeds`) |
| 2 | the graphed verify of 7 tokens, the median of 30 timed steps: 15 to 26 ms (the eager one was 42.7 ms in the last session's graphed part) |
| 3 | code, against graphed plain: 1.2x to 1.6x |
| 4 | structured rewrites, against graphed plain: 1.0x to 1.4x |
| 5 | open prose, against graphed plain: 0.75x to 1.15x |
| 6 | the lever's own effect: code against graphed plain in part 4 over the same in part 3: 1.2x to 1.6x |
| 7 | code, against eager plain: 2.5x to 3.6x |
| 8 | the row: missed |

The arithmetic, from the last session's rounds with the verify repriced:
a verify of 1 + k tokens runs as up to 8 virtual rows with the weights read
once, and costs about 1.2 graphed plain steps, near the eager verify's own
ratio (42.7 ms for 7 tokens against 37.8 for one): 17.1 x 1.2 = 20.5 ms.
A round on code is then 38.0 + 20.5 + 0.3 ms for 4.82 tokens: 12.2 ms a
token, 1.40x against graphed plain, 1.39x over part 3's 1.01x, and 3.0x
against eager plain (about 36.6 ms a token in the served plain runs). The
same gives 1.25x on rewrites (30.5 ms drafting, 3.74 tokens) and 0.98x on
prose (20.9 ms, 2.40 tokens). The bands hold the
verify between 15 and 26 ms and the rest within the last session's spread.

## The rule for the row

- **met**: item 1 holds and code against graphed plain in part 4 is 1.8x
  or more;
- **missed**: item 1 holds and it is under 1.8x;
- **not called**: item 1 fails.

Reported beside it, unscored: the graphed and eager verify cost by length,
each group's rows that match plain decoding token for token, the fixed
lengths, the round's accounting, the compiled part, and the GPU's clock,
power and throttle reasons per part.

A session that fails in setup or in a part for a reason in the host, not in
the code (no GPU, a quota stop, a network failure), may be rerun once at
the same commit; a dated addendum says so before the rerun's results are
read.

## 2026-12-17: the outcome

**8 of 8 items hit; the 1.8x row is missed.** One Kaggle T4 session at
`78927ef`, the commit that pushed the text above (kernel log 1.1 s to
1,587.4 s, about 0.44 GPU-hours, in the ledger). Files in
[results/spec_verify_t4](../results/spec_verify_t4), scored by
`bench/spec_verify_t4_summary.py` as committed with the prediction.

| item | predicted | measured | hit |
| --- | --- | --- | --- |
| 1 | the session as written, every graphed forward a replay | setup clean at the commit, 73 tests passed with the CUDA tests run, parts 3 and 4 rc 0; 4,774 of 4,774 verify steps, 19,123 of 19,123 draft forwards and every graphed plain forward in part 4 replayed | yes |
| 2 | graphed verify of 7 tokens 15 to 26 ms | 19.2 ms (eager in the same part: 40.7) | yes |
| 3 | code vs graphed plain 1.2x to 1.6x | 1.36x | yes |
| 4 | rewrites 1.0x to 1.4x | 1.22x | yes |
| 5 | prose 0.75x to 1.15x | 0.98x | yes |
| 6 | the lever on code, part 4 over part 3, 1.2x to 1.6x | 1.36x (1.00x in part 3) | yes |
| 7 | code vs eager plain 2.5x to 3.6x | 2.76x (2.70 to 2.82) | yes |
| 8 | the row missed | missed | yes |

What it shows:

- The lever did what it was for. The graphed verify costs 18.2 to 21.3 ms
  for 1 to 13 tokens, 1.08 to 1.26 graphed plain steps, against 34.7 to 42.2
  ms eager. A round on code fell from 79.9 ms to 58.5: 39.7 ms drafting,
  18.8 verifying. Acceptance did not move (4.82 tokens a round on code).
- Against the target's own graphed decode, 59.2 tokens/s (16.9 ms a
  token), speculation now wins on code (1.36x) and rewrites (1.22x) and
  breaks even on prose (0.98x). Drafting is now two thirds of the round.
  At 4.82 tokens a round, 1.8x on code needs a round of 45.2 ms or less:
  the drafting would have to fall from 39.7 ms to about 26.4 with the
  verify as it is. That is the next lever, not this one.
- With compiled layers inside both recordings (part 5, unscored) the
  graphed verify of 7 tokens took 17.7 ms, the draft step 6.1 ms, and
  code reached 1.50x against graphed plain (3.26x against eager plain).
  Still under 1.8x.
- The best fixed draft length against eager plain was 4 on code (2.73x),
  4 on rewrites (2.51x) and 2 on prose (2.12x): with the verify this cheap,
  shorter drafts pay more than they did. The served policy (longest 6)
  did as well on code and rewrites (2.76x and 2.53x) and 3% worse on
  prose (2.05x).
- Rows that match plain greedy token for token: 3 of 3 on code and
  rewrites in every served run; 2 of 3 on prose, as in the graphed plain
  decode, as in the last session.
- Mean SM clock: 1,451 MHz in part 3, 1,395 in part 4 and 1,242 in part
  5. Each part's speedup is against plain decoding in the same part.
