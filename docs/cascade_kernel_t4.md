# Can an attention kernel take 0.94 ms off the T4 shared-prefix step

The roadmap's 1.15x-vLLM target is not met: the best result is 1.11x on
shared-prefix serving at concurrency 32 on a T4. The prefix profile
(docs/prefix_ceiling_t4.md) was a go on 2026-12-25: at batch 32 the served
kernel spends 3.35 ms of a step on the 320 tokens every row shares, and the
target needs 0.94 ms. This session times 18 candidate kernels alone on a
T4 and asks whether any of them takes that 0.94 ms. It is not a served
result and changes no README row.

## What the profile's session says about the candidates

All from results/prefix_ceiling_t4/s2, batch 32, 28 layers a step.

- **The served per-head kernel** runs one program for each row and head. It
  took 2.02 ms at 80 tokens and 5.37 ms at 396 with 320 shared: 3.35 ms for
  316 more tokens, which is 869.8 million multiply-adds, or 259 billion a
  second.
- **The grouped kernel** (flag 2) runs one program for each row and KV head
  and does its products as `tl.dot` over 16 query rows, 6 of them real. It
  took 2.41 ms and 7.93 ms. Counting all 16 rows that is 420 billion
  multiply-adds a second, 1.6 times the per-head kernel's rate, and it is
  slower only because 10 of every 16 rows are padding.
- **Split-K costs.** The per-head kernel at two splits took 3.46 ms at 80
  tokens against 2.02 at one. More programs, a second launch and states
  passed through memory are not free at this batch.
- **A dot on a T4** is not a tensor-core product. Triton 3.9.0 lowers it to
  multiply-adds over operands staged in shared memory as fp32
  (docs/fused_default.md), and a T4 allows a program 65,536 bytes of it.
  Session 1 of the profile died on a variant that needed 73,728. Compiled
  for the T4's target without a card
  (results/cascade_kernel_t4/compile_sm75.json), the dot candidates here
  need 26,624 to 57,600 bytes and the others 512 to 18,432.

## The candidates

`server/kernels/cascade_attention.py` and one option of the grouped kernel.
None is served. None is bit-exact against the per-head kernel: the sums run
in another order.

- **cs_ (7): the cascade pair with dots.** A prefix pass runs one program
  for each KV head, tile of 16, 32 or 64 queries and stretch of the prefix.
  A query tile holds queries of any rows, since the prefix K/V is the same
  for all of them, so no row of a dot is padding at batch 32. It stores the
  online-softmax state of each query. A row pass, the per-head kernel
  started from that state, covers each row's own tokens.
- **cb_ (7): the cascade pair without dots.** The same two launches, with
  the prefix pass's products as broadcast multiplies. No operand is staged
  in shared memory, and a tile can hold 8 queries.
- **gb_ (4): the grouped kernel without dots.** One launch and no cascade:
  the grouped kernel with broadcast multiplies, 8 query rows for the 6
  heads of a group. It reads each row's K/V once for six heads, and would
  help unshared rows too.

The names carry the tile shapes (`bench.fused_attn_bench`): M queries a
tile, L keys a K/V tile, p programs along the prefix, w warps.

## The session

One Kaggle T4, `scripts/kaggle_cascade_kernel_t4.py`, running
`scripts/repro_t4.py` at the pinned commit with parts
`setup,cuda,cascade_sweep,cascade_confirm`:

- **cuda:** the cascade kernel's tests on the GPU, without the per-shape
  reference checks and without the two that run the fp16-dot mode, which
  no candidate uses.
- **cascade_sweep:** `bench.fused_attn_bench micro` at the 1.5B attention
  shape, batch 32, in three cells: 396 tokens with 320 shared first, then
  80 tokens and 396 tokens. The served kernels and the 18 candidates, 7
  repeats in rotating order. Each finished cell is written to disk, so a
  later failure keeps the earlier cells. Each candidate's output in each cell is first checked
  against the per-head kernel's and the torch reference's. A candidate the
  card cannot compile is recorded with its error and left out.
- **cascade_confirm:** the same three cells in a new process with one
  candidate, the pick, next to the served kernels, 15 repeats.

**The pick** is the candidate with the lowest mean in the sweep's shared
cell among those timed there whose check passed there; the earlier name on
a tie. Everything scored below is read from the confirm part, so the choice
among 18 is not scored on the numbers that made it.

## The prediction

Scored by `bench/cascade_kernel_summary.py`, frozen with this text. "The
served kernel" is `fused_s1`.

1. **Complete.** The pinned commit, a clean tree, a T4, every part rc 0;
   the sweep has all three cells with the served kernel timed and each
   candidate either timed or recorded with an error; the confirm part timed
   the pick the rule above gives, at 15 repeats, in all three cells.
2. **Correct.** In every confirm cell the pick wrote the same K/V as the
   per-head kernel, and its output is within 0.004 of the per-head kernel's
   and of the torch reference's.
3. **The saving.** At 396 tokens with 320 shared the pick is 0.4 to 2.0 ms
   a step faster than the served kernel, ranges apart.
4. **Which kind.** The pick is a cascade pair (cs_ or cb_), not gb_.
5. **What it costs with nothing shared.** At 80 tokens the pick is 0.05 to
   0.9 ms a step slower than the served kernel: the second launch and the
   states.

Where item 3 comes from: the prefix is 880.8 million multiply-adds a step.
At the grouped kernel's rate, with no padding, that is 2.09 ms against the
3.35 ms the per-head kernel spends, a saving near 1.26 ms before the second
launch and the states are paid for. My estimate after them is 1.0 ms. The
broadcast forms have no T4 figure behind them and could land on either
side.

## The go rule

Not a prediction: the decision this session exists for.

- **Go** if items 1 and 2 hold and the pick is at least 0.94 ms a step
  faster than the served kernel at 396 tokens with 320 shared, ranges
  apart, in the confirm part. A go under 1.20 ms is a narrow go.
- **No-go** otherwise. The 1.15x target then stays missed at 1.11x, with
  the candidates' table as the record of what was tried.
- **Void** if item 1 fails.

Predicted: go, and a narrow one. The estimate is 1.0 ms against a line at
0.94, so a no-go would not surprise me.

A go starts the served build, not a result: the pick behind a flag in the
compiled engine, its token agreement with the default kernel measured on
the benchmark's prompts, and a prediction of its own before a session
against vLLM with its prefix cache on, in both orders. After a narrow go
that prediction has to say that 1.15x is more likely missed than met.

## Budget

About 0.35 h of one T4 (setup 10 min, the tests 5, the two timing parts
under 10). The session stops itself at 1.25 h. Logged in the Kaggle ledger
before the push.

## Limits

- The micro bench replays the kernel alone, 28 launches a step, or 56 for
  a cascade pair. In the engine the kernel runs between other launches,
  and the shared length has to be kept on the device at each step. Neither
  cost is in these figures.
- No candidate is bit-exact against the per-head kernel. A served result
  with one carries its measured token agreement, and the default kernel
  stays the per-head one.
- Item 5 is a cost on unshared batches. A served build can keep the
  per-head kernel for them; this session does not time that choice.
- 18 candidates is a small corner of the tile shapes. A no-go says these
  do not reach 0.94 ms, not that no kernel can.
- One card, one model shape, one prefix length, batch 32 only.

## Outcome (2026-12-25)

**No-go.** The session is valid and all five items held, but the pick
saves 0.62 ms a step, under the 0.94 ms line, with the ranges apart. The
1.15x target stays missed at 1.11x.

One Kaggle T4 at the pin (2730ee93, tag `cascade-kernel-pin`), kernel
version 1. The parts took 13.5 minutes and the kernel 0.23 h by its log.
The session's files are in `results/cascade_kernel_t4/session`, scored by
the frozen scorer into `results/cascade_kernel_t4/summary.json`.

| Item | Predicted | Measured | Held |
| --- | --- | --- | --- |
| 1. Complete | | every part rc 0, 4 GPU tests passed, none skipped; all 18 candidates compiled and were timed in every cell | yes |
| 2. Correct | within 0.004 | at most 0.00012 from the per-head kernel and from the reference, the same K/V | yes |
| 3. The saving | 0.4 to 2.0 ms | 0.62 ms, ranges apart | yes |
| 4. Which kind | a cascade pair | cs_M16_L64_p5_w4, with dots | yes |
| 5. Cost with nothing shared | 0.05 to 0.9 ms | 0.62 ms, ranges apart | yes |

Every figure is at batch 32, from the confirm part (15 repeats), as mean
(min to max):

- **The scored cell**, 396 tokens with 320 shared: the served kernel took
  5.19 ms a step (5.13 to 5.28) and the pick 4.56 (4.46 to 4.63). In the
  sweep the same pick saved 0.73 ms; only the confirm part is scored.
- **Nothing shared.** At 80 tokens 2.11 ms (2.05 to 2.26) against the
  pick's 2.72 (2.57 to 2.79); at 396 tokens 6.45 against 7.11.
- **Against the line.** 0.62 ms is 66% of the 0.94 needed. I predicted a
  narrow go at about 1.0 ms. That was wrong.

**Where the estimate went wrong.** The prediction put the prefix pass's
saving near 1.26 ms before the second launch and the states, and those at
about 0.26 ms. With nothing shared the pick costs 0.62 ms a step more than
the served kernel, though its prefix pass has no work there. If that cost
is the same with 320 tokens shared, the prefix pass saves about 1.24 ms,
close to the estimate, and the miss is the overhead. That split is
inferred: the session did not time the two passes apart.

**The broadcast forms.** The seven cb_ pairs were 0.5 to 1.1 ms slower
than the served kernel with nothing shared, but took 10.9 to 39.9 ms in
the shared cell. The four gb_ kernels took 12.1 to 390.5 ms in every cell.
In this form they are no route around the T4's dots.

**What it means for the target.** No served build starts: that step needed
a go. The 1.15x row stays missed at 1.11x, with this attempt dated beside
it. By the same inference, a cascade kernel at this prefix rate would need
its second launch and states to cost under about 0.30 ms a step to reach
0.94; this session does not test one.

**Budget.** Predicted about 0.35 h; the session ran 0.23 h.
