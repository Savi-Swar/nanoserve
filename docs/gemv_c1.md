# The skinny-GEMM table at concurrency 1, against vLLM

Pre-registration. Everything down to the first dated section below was
pushed before the session it predicts was spawned and is not edited
afterwards; corrections and results are appended under their dates.

## Why

The roadmap's first row asks, on a 1B to 3B model, for 100% of vLLM's
tokens per second at concurrency 1. The last session that measured it
([ttft_repeat](ttft_repeat.md#2026-12-16-the-outcome), T4, Qwen2.5-1.5B,
the engine's defaults) served 0.981 and 0.979 of vLLM's: 67.5 against
68.9 tokens per second, a time per output token of 14.68 ms against
14.36. The row is not met by about 2 points, 0.3 ms a token.

A decode step at batch 1 is weight reads. The T4 skinny-GEMM dispatch
table ([gemv_dispatch_t4.json](../results/gemv_dispatch_t4.json), DESIGN.md
item 18) routes a projection to a Triton kernel where a per-shape benchmark
found it faster than cuBLAS. At batch 1 that is the lm_head (151936 x 1536,
467 MB: 3.84 ms in cuBLAS, 1.78 ms in the kernel, 2.16 times), q, o, gate
and up. It was measured on the graphed engine on 12-04: with the
projections merged, the table took the GEMMs of a batch-1 step from 13.29 to
12.24 ms and the engine from 56.0 to 60.7 tokens per second, every row
token-exact. It is off by default and has never been served against vLLM,
nor run on the compiled engine the defaults serve.

## The lever

None in code: `NANOSERVE_GEMV_TABLE=results/gemv_dispatch_t4.json` on the
engine's defaults (`paged_fused_graph_compiled`, the captured prefill, the
fused attention launch). Merging stays off, as in the defaults; with the
fused launch on it would merge gate/up only. This branch adds what the
measurement needs: the comparison server `nanoserve_default_gemv` (the
default with the table in that server's environment alone), the server reporting what the table
applied (`decode_gemm` in its info), the harness parts `gemv_gate` and
`short_gemv`, the wrapper and the scorer.

## The run

`scripts/t4_gemv_c1.py` at this branch's head (session mode, parts
`gemv_gate,short_gemv`, its pin `REF`), unmodified, on a Modal T4C4 on free
credits (the $0 spend limit), the host type of the 2026-12-16 session.

1. `gemv_gate`: `bench.gemv_check` on `paged_fused_graph_compiled` at
   batch 1, 2, 4 and 8, 128 greedy tokens, 3 runs: the table (`gemv`)
   against no table (`off`), token for token, and the engine's tokens/s.
2. `short_gemv`: `bench.compare`, Qwen2.5-1.5B-Instruct fp16, vLLM
   0.34.0, short prompts, 128 tokens, concurrency 1 and 8, 3 runs per
   cell; vLLM, the default and the default with the table, in two orders
   (vLLM first; the table first), the default in the middle both times.

Scored by `python -m bench.gemv_c1_summary <session> --ref <REF>`.

## The card check

The card passes when both hold:

- vLLM's tokens per second is within 0.96 to 1.04 of its mean in the
  2026-12-16 session ([summary](../results/ttft_repeat/summary.json)) in
  every cell and order;
- every arm at concurrency 1, in each order, ran at a mean loaded SM clock
  of at least 1,000 MHz.

## Prediction

An item is hit only when it holds in each order.

1. The run is what this doc says: the pinned commit with a clean tree;
   setup and both compare parts rc 0 and complete; vLLM 0.34.0 on a T4;
   three runs and no failed request in every cell; none of
   `NANOSERVE_GRAPH_PREFILL`, `NANOSERVE_FUSED_ATTN`, `NANOSERVE_MERGE_PROJ`
   or `NANOSERVE_GEMV_TABLE` in the compare process; the default server
   applying no table and no merge, the table's server the table; both on
   the captured prefill and the fused launch.
2. The gate runs: rc 0 on a T4, one row per batch, three runs of each
   variant, the table loaded in every `gemv` row and nothing applied in
   every `off` row.
3. The card passes its check.
4. Tokens per second at concurrency 1, table over default: 1.04 to 1.12.
   The lm_head cell alone saves 2.06 ms in the per-shape benchmark and the
   five batch-1 cells 2.68 ms; in the graphed step of 12-04 the table saved
   1.05 ms of GEMM time once merging is taken out. Against the default's
   14.68 ms a token that is 1.04 to 1.14 times; the first token, which the
   table does not touch much, takes a little off.
5. Tokens per second at concurrency 1, table over vLLM: 1.02 to 1.10
   (item 4 times 0.98).
6. Time per output token p50 at concurrency 1, table minus default: −1.8
   to −0.6 ms.
7. The gate's rows are token-exact against `off` at every batch (1, 2, 4
   and 8 rows). The kernel reduces in a fixed order, and on the graphed
   engine every row was exact at batch 1, 2 and 4.
8. Tokens per second at concurrency 8, table over default: 0.98 to 1.02.
   The table has no batch-8 cells; only the smaller buckets a step takes
   as requests start and end can use it.
9. The row is met with the table (item 5's ratio at least 1.00 in each
   order).

## The row

Written before the run:

- If item 1, 2 or 3 fails, the session decides nothing about the row. If
  the card check alone failed, one rerun of the same session is allowed;
  both are reported. If the rerun fails it too, the row stays undecided
  and the README says so.
- Otherwise the row is **met with the table** when the table's tokens per
  second at concurrency 1 is at least vLLM's in each order, and
  **missed** otherwise. The README states the outcome either way with the
  session's figures, and that the table is not yet the default: making it
  the default on a T4 is a separate change with its own check.
- Item 7 decides nothing about the row; flipped tokens are reported with
  where they first diverge.

## Limits

- One card, one model, short prompts, one session per order. The table
  was built for this card and model and is refused on any other GPU.
- The table's cells were chosen on 12-04 with that day's Triton and
  cuBLAS; the session's versions are recorded, not matched.
- The card check reads the clock and vLLM's speed; it cannot show the card
  matches the reference in every respect.
- Cost: about one GPU hour of Modal's free credit, logged in the ledger
  before the spawn.

## 2026-12-18: addendum, the band by arithmetic

Written while the session ran and before any of its output was fetched.
Control asked for item 5's band to come from the per-shape benchmark
rather than a judgement. The bands above stay as pushed and the scorer
scores them; the outcome also states where the session falls against the
band below. `tests/test_gemv_c1_arith.py` recomputes every figure here
from committed files.

The method: each table cell's share of a batch-1 decode step, times what
its speedup takes off it.

- The step's GEMM time and the lm_head's share come from the 12-04
  batch-1 step profile ([stepprof_t4_gemv_small.json](../results/stepprof_t4_gemv_small.json),
  `off`, three repeats): 13.59 ms of GEMMs, of which cuBLAS's lm_head takes
  2.25 ms. The per-shape benchmark timed that lm_head at 3.84 ms, so its
  times are not used as shares. The other 11.35 ms are split over the
  projections by their weight bytes.
- Each cell's speedup is its `speedup_mean` in
  [gemv_dispatch_t4.json](../results/gemv_dispatch_t4.json); a cell the
  table does not use (k, v and down at batch 1) saves nothing.
- Saved per decode step, with merging off as the session runs it:
  lm_head 1.21 ms, gate 0.72, up 0.21, q 0.08, o 0.07; **2.28 ms** in all.
- The same arithmetic for the merged configuration 12-04 measured
  predicts 1.74 ms; the step profile measured 1.05 ms (merge 13.29 ms of
  GEMMs, merge plus the table 12.24), **0.60** of it. Scaled by that, the
  session's saving is **1.37 ms**.
- Served, from the 12-16 session's concurrency-1 cells (128 tokens per
  request, the default at 67.5 tokens/s, vLLM at 68.9): the request's
  127 decode steps each lose the saving.

| | table over default | table over vLLM | TPOT, table minus default |
| --- | --- | --- | --- |
| arithmetic, as is | 1.18 | 1.15 to 1.16 | −2.28 ms |
| scaled by the 12-04 check | 1.10 | 1.08 | −1.37 ms |

So the arithmetic band for item 5 is **1.08 to 1.16** of vLLM, and for
item 4 1.10 to 1.18 of the default. The pushed band, 1.02 to 1.10, is
lower at both ends. The row's threshold, 1.00, is under both bands.

Assumed, not measured: that the compiled engine's GEMMs at batch 1 take
what the graphed engine's took on 12-04 (the same cuBLAS calls; the
compiled engine changes the work between them), and that the
table's realized share of the arithmetic on the compiled engine is the
graphed engine's 0.60. As before, a gain counts only if it holds in each
run order.

## 2026-12-18: the outcome

The prediction was pushed at 18:08:47Z and the addendum at 18:17:23Z. The
session was spawned at 18:09:01Z on a Modal T4C4 on free credits (spend
limit $0, read on the dashboard at 18:10Z): call
`fc-01MA55FMTW9R7407V88A55FKCQ`, `0c67b79`'s wrapper unmodified, checked
out at its pin `f8235aa` with a clean tree. Setup took 1.7 minutes and the
parts 28.6, every part rc 0. It was fetched at 18:44:14Z, after the
addendum. Files are in [session](../results/gemv_c1/session/), scored into
[summary.json](../results/gemv_c1/summary.json). It cost $0.50 of credit,
billed $0.

**The card passed its check.** vLLM served 0.995 to 0.999 of its 12-16
tokens per second in every cell and order. Every arm at concurrency 1 ran
at a mean loaded clock of 1,184 to 1,296 MHz.

| item | prediction | vLLM first | table first | hit |
| --- | --- | --- | --- | --- |
| 1 | the run as written | yes | yes | yes |
| 2 | the gate runs | yes | yes | yes |
| 3 | the card passes its check | yes | yes | yes |
| 4 | c1 tok/s, table / default: 1.04 to 1.12 | 1.078 | 1.078 | yes |
| 5 | c1 tok/s, table / vLLM: 1.02 to 1.10 | 1.055 | 1.055 | yes |
| 6 | c1 TPOT p50, table − default: −1.8 to −0.6 ms | −1.07 | −1.08 | yes |
| 7 | the gate token-exact at batch 1, 2, 4, 8 | 1/1, 2/2, 4/4, 8/8 | (one gate) | yes |
| 8 | c8 tok/s, table / default: 0.98 to 1.02 | 1.000 | 1.001 | yes |
| 9 | the row met with the table | 1.055 | 1.055 | yes |

Nine of nine.

**The row is met with the table.** At concurrency 1 the table serves 72.5
tokens per second in both orders against vLLM's 68.7, 1.055 times, with
the ranges apart; the engine's defaults serve 67.2, 0.979 times vLLM's, as
on 12-16. The table is not the default yet, so the defaults alone still
miss the row by 2 points. Making it the default on a T4 is the next change,
with its own check.

**The addendum's arithmetic band is missed.** It put the table at 1.08 to
1.16 times vLLM; the session measured 1.055, under its low end. The
arithmetic said 2.28 ms a token and, scaled by 12-04's 0.60, 1.37 ms; the
session saved 1.07 and 1.08 ms, 0.47 of the unscaled figure. The pushed
band, 1.02 to 1.10, held.

Reported, not predicted:

- The gate, in one process with the variants interleaved: batch 1 from
  67.4 to 72.5 tokens per second with the table, batch 2 from 133.6 to
  141.5, batch 4 from 261.1 to 262.1, batch 8 from 493.7 to 494.7. The
  served gain at concurrency 1 matches the gate's.
- The table reached 197 modules (every q, k, v, o, gate, up and down
  projection and the lm_head) with 13 kernel cells; the default server
  applied none.
- At concurrency 8 the table serves 0.977 and 0.976 times vLLM, the same
  as the default.
- First token at concurrency 1, table minus default: −0.9 ms in each
  order.
- Every arm ran at the T4's 70 W cap (`sw_power_cap` in all 36 runs, a mean of 66.4 to 69.2 W
  per run). At concurrency 1 the table's server held 1,291 and 1,296 MHz
  against the default's 1,210 and 1,203 at the same power, so part of the
  gain may come through the clock. This session cannot separate the two.
- The text is not the same on every prompt. Served at concurrency 1, one
  of the 8 prompts (prompt 1) comes out differently with the table, the
  same way in every run of both orders; each server is self-consistent.
  At concurrency 8, 29 and 31 of 32 prompts match. The gate's prompts were
  all token-exact. A default that changes greedy text on some prompts
  needs that stated where the default changes.
