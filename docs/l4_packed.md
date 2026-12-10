# Packed prefill and the idle-step skip, served on the L4

## Why

With the prefill-first rule on, nanoserve's time to first token on the
L4 is below vLLM's at concurrency 8. At 32 it still trails, by 27.6 ms on
short prompts and 83.9 ms on shared prefix
([rule-on result](l4_pf_serve.md#result)). Its median request at 32
waits for the second prefill of the burst, about 30 requests in one
batch. The admission run timed that batch at 31 requests
([admission result](l4_admit.md#result)):

- Miss path (short prompts): 247.4 ms. The prompts are left-padded to the
  longest, so the forward runs 713 rows for 515 real tokens. GEMMs are
  209.2 ms of it.
- Hit path (shared prefix): 271.8 ms. 496 rows for 368 suffix tokens.
  GEMMs are 168.6 ms. Gathering 31 copies of the cached prefix takes
  13.3 ms, and two copy kernels another 42.0 ms; by their names, most
  of that is the 31 copies going into the attention cache.

The same run showed a second cost. With the rule on, every row in a wave
ends on the same step. The engine has already issued the next decode
step by then, makes nothing with it, and waits for it before it returns
the wave. Each wave's tail ran 128 step-times where 127 make tokens.

## The change

The code this run pins (`486445f7b869`) adds two engine changes, each
behind its own flag and off by default:

- `NANOSERVE_PACKED_PREFILL=1`. A batched prefill that the captured graph
  does not take (more than 192 tokens once padded) runs its prompts end to end in
  one row. Each prompt keeps its own positions, and a block-diagonal
  causal mask stops it from seeing the others. No padded rows reach the
  GEMMs. On the hit path, rows whose cached blocks are the same share one
  gathered copy of that prefix. Each suffix sees its own prefix and itself.
  The tiny model gives the same tokens and the same pool KV as the padded
  paths, plain and fused (tests/test_packed_prefill.py).
- `NANOSERVE_SKIP_IDLE_STEP=1`. With overlapped decode, step N+1 is not
  issued when every active row reaches its length limit at step N. Same
  tokens, one launch fewer per such batch (tests/test_skip_idle_step.py).

It also adds `nanoserve_prefix_ps` to `bench.compare`: the rule on with
both flags. `/info` reports both flags. Repro gains the parts
`admitprof_packed`, `short_ps` and `headline_ps`, and their summary
(tests/test_packed_code.py).

## The run

`scripts/l4_packed.py` runs repro parts
`admitprof_packed,short_ps,headline_ps,summary` at the commit it pins, on
one L4 (Modal):

- Qwen2.5-7B-Instruct served with the tensor-core kernel
  (`NANOSERVE_FUSED_ATTN=3`) and captured prefill, the prefix cache on.
- `admitprof_packed`: the admission run's bench, with
  `NANOSERVE_PACKED_PREFILL=1`. It times batches of 1, 7 and 31 on both
  paths, in process, about 3 minutes.
- Three servers per `bench.compare` session: vLLM 0.34.0, rule on (`pf`)
  and rule on with both flags (`ps`). Each serves concurrency 8 and 32, 3
  runs each, 128 tokens per request, as in the last session.
- Two sessions per workload: `vllm nanoserve_prefix_pf
  nanoserve_prefix_ps` and the reverse. Results are pooled over the two
  orders, six runs per server per cell.
- About 95 minutes on the card, about 1.6 L4-hours.

One server carries both flags because they move different numbers.
Packing changes how long admission takes, so it shows in time to first
token. The skip changes what happens after the last first token, so it
shows in each wave's tail and in time per output token. The in-process
part times packing alone.

The last session's rule-on server and vLLM, pooled over both orders:
time to first token p50 and tokens/s, mean (min–max); time per output
token p50, ms; and the tail, the median over the waves of the time from
a wave's last first token to its last finished request, ms:

<!-- ps-baseline:start -->

| Workload      | Concurrency | Rule on TTFT, ms    | vLLM TTFT, ms       | Rule on, tok/s      | vLLM, tok/s         | Rule on TPOT | Rule on tail |
| ------------- | ----------- | ------------------- | ------------------- | ------------------- | ------------------- | ------------ | ------------ |
| shared prefix | 8           | 186.5 (177.9–204.1) | 209.5 (179.4–271.7) | 133.1 (132.9–133.3) | 135.0 (134.1–135.5) | 59.11        | 7507.6       |
| shared prefix | 32          | 361.8 (357.8–365.0) | 277.9 (241.2–321.5) | 483.2 (481.0–484.6) | 479.1 (471.9–483.6) | 63.67        | 8092.8       |
| short prompts | 8           | 161.6 (158.1–163.3) | 180.9 (180.4–181.8) | 134.4 (134.3–134.5) | 136.2 (136.1–136.2) | 58.69        | 7453.2       |
| short prompts | 32          | 303.2 (287.3–315.4) | 275.6 (249.9–287.8) | 492.1 (491.1–492.8) | 491.7 (490.3–493.4) | 63.06        | 8015.9       |

<!-- ps-baseline:end -->

## How much packing should save

The kernel names in the admission profile (`..._256x128_..._tn`,
`..._128x128_..._tn`) suggest the GEMMs tile the token dimension by 128.
If so, GEMM time falls by whole tiles, not in proportion to the rows. That
is an inference from the names, not a measurement:

- Miss at 31: 713 rows take 6 tiles; 515 take 5. That saves about a
  sixth of 209.2 ms, 35 ms. The elementwise kernels scale with rows and
  save about 8 ms more. Attention over one 515-token row with a mask
  costs a few ms more than 31 short rows. Net: about 30 to 60 ms.
- Hit at 31: 496 rows take 4 tiles; 368 take 3, about 42 ms of GEMM. The
  prefix is gathered and copied once per distinct block list (two here:
  the prompts cache 320 or 336 tokens) instead of 31 times. That should
  remove most of the 13.3 ms gather and the 42.0 ms of copies. Net:
  about 70 to 120 ms.
- At concurrency 8 the short prompts' batch of 7 fits a captured graph,
  so packing does not apply. The shared-prefix batch of 7 takes the hit
  path: 112 rows and 84 tokens both fit one tile. Only the gather and
  copies shrink, a few ms.

The served second prefill holds 29 to 31 requests, not always 31, so the
tile counts vary from wave to wave. The ranges below are wide for that
reason.

## Prediction

`pf` and `ps` below are the two nanoserve servers in this session, pooled
over both orders (mean, and min–max over six runs). A range is apart when
the two min–max ranges do not overlap. The tail is as in the table above.

1. The session matches the last one: `pf` tokens/s within 2% of the last
   session's rule-on mean in each of the four cells, and time to first
   token p50 within 15%.
2. The skip: in each cell, the `ps` tail is 50 to 75 ms shorter than
   `pf`'s, and `ps` tail / 127 is within 0.5 ms of `pf` tail / 128.
3. The skip: in each cell, `ps` time per output token p50 is 0.5% to 1.1%
   below `pf`'s, with the ranges apart.
4. Packing, time to first token p50, `ps` against `pf`:
   - short prompts at 32: lower by 25 to 70 ms, ranges apart;
   - shared prefix at 32: lower by 60 to 120 ms, ranges apart;
   - shared prefix at 8: lower by 0 to 25 ms;
   - short prompts at 8: within 10 ms either side (no packing there).
5. Both: the `ps`/`pf` tokens/s ratio is 1.005 to 1.013 at concurrency 8
   and 1.008 to 1.025 at 32, with the ranges apart in at least three of
   the four cells.
6. Against vLLM's mean in this session:
   - `ps` time to first token p50 at concurrency 8 is below vLLM's in
     both workloads;
   - at 32, on short prompts, below vLLM's or above it by at most 10 ms;
     on shared prefix, within 40 ms either side;
   - the `ps`/vLLM tokens/s ratio is 0.990 to 1.002 at concurrency 8 and
     1.008 to 1.035 at 32, in both workloads.
7. In process (`admitprof_packed`, median of five): at batch 31 the miss
   admission takes 185 to 220 ms and the hit admission 150 to 205 ms; at
   batch 7 the hit admission takes 88 to 102 ms.
8. In process, the paths packing does not touch (miss at 1 and 7 on the
   captured graph, hit at 1) are within 7% of the admission run's
   figures.
9. In process, the hit admission at 31 spends at most 5 ms gathering the
   prefix.
10. Every server reports the flags it was given (`prefill_first`,
    `packed_prefill`, `skip_idle_step` in `/info`). Every part ends with
    rc 0, and the run ends within 115 minutes of the wrapper's start.

What the result decides:

- If items 2 and 3 hold, the skip becomes the default, and the rule with
  it, in one PR. The rule's misses last time (time per token +0.8%, no
  throughput gain) were the step the skip removes, and item 3 checks that
  step directly.
- If item 4 holds at 32 in both workloads, short prompts at 8 is not
  more than 10 ms slower, and item 8 holds, packing becomes the default
  in its own PR, with a cap: a batch with more prompt tokens than the
  largest packed batch this run measured falls back to the padded path.
  The packed row's attention and mask grow with the square of its total
  tokens (31 prompts of 512 tokens would make a 15.9k by 15.9k mask), so
  the default covers only the sizes measured here. The cap gets its own
  CPU test in that PR.
- If both become the default, the README's 7B L4 rows move to this run's
  `ps` figures. A flag that misses stays opt-in, and the result says
  which item missed and what the in-process split shows.

## Limits

- `ps` carries both flags. Their effects are told apart by what they
  move (admission against the tail), and the in-process part times
  packing alone. No server runs either flag alone.
- The comparison with vLLM and with the last session is across sessions
  for item 1, and within this session for the rest. vLLM's time to first
  token varied widely last time (179.4 to 271.7 ms on shared prefix at
  concurrency 8).
- Items 7 to 9 compare one session's in-process figures with another's
  (`results/l4_admit`, a different card instance).
- The tile reasoning comes from kernel names. If the GEMMs do not tile
  tokens by 128, the savings in items 4 and 7 could be smaller or larger.
- Packing shares a cached prefix only between rows with the same block
  list. A row whose prefix is a shorter run of the same blocks gets its
  own copy.
- The result covers short and shared-prefix prompts only: at most 515
  packed tokens on a miss and 368 suffix tokens against 656 cached ones
  on a hit. Long prompts are not measured, which is why the decision
  rule caps the default.
- Packing is not tested under tensor parallelism; this run is one GPU.

## Result

Run files: [results/l4_packed/](../results/l4_packed/). One L4 (Modal
L4C4), commit `486445f7b869` with a clean tree, every part rc 0. The
in-process part started at 09:27 UTC on 2026-12-10, after the prediction
was merged (`828474c`, 09:22 UTC). It took 2.6 minutes. The four serving
sessions took 21.1 to 23.5 minutes each, 90.1 minutes for all parts,
after 1.8 minutes of setup. The card was at its power limit
(`sw_power_cap`) in all 72 runs.

<!-- ps-score:start -->
| # | Predicted | Measured | Verdict |
|---|---|---|---|
| 1 | `pf` within 2% (tokens/s) and 15% (TTFT) of the last session | tokens/s -0.1% to +0.1%; TTFT -1.9% to +1.6% | hit |
| 2 | `ps` tail 50–75 ms shorter; tail/127 within 0.5 ms of `pf` tail/128 | 58.6 to 66.0 ms shorter; per step within 0.03 ms | hit |
| 3 | `ps` TPOT p50 0.5–1.1% below `pf`, ranges apart | 0.78% to 0.82% below, apart in all 4 | hit |
| 4 | TTFT `ps` − `pf`: short c32 -25 to -70 (apart); shared c32 -60 to -120 (apart); shared c8 0 to -25; short c8 within 10 | short c32 -29.6 (apart); shared c32 -0.8; shared c8 -2.1; short c8 -0.1 | miss |
| 5 | `ps`/`pf` tokens/s 1.005–1.013 at c8, 1.008–1.025 at c32, apart in at least 3 | c8 1.0076, 1.0076; c32 1.0079, 1.0112; apart in 3 | miss |
| 6 | TTFT against vLLM: below at c8; short c32 at most +10; shared c32 within 40; tokens/s 0.990–1.002 at c8, 1.008–1.035 at c32 | c8 -21.2 and -19.1 ms; short c32 -14.0; shared c32 +86.8; tokens/s c8 0.993, 0.996, c32 1.012, 1.013 | miss |
| 7 | in process: miss 31 185–220 ms, hit 31 150–205, hit 7 88–102 | miss 31 191.0, hit 31 251.7, hit 7 101.3 | miss |
| 8 | paths packing does not touch within 7% of the admission run | miss 1 +0.11%, miss 7 -7.02%, hit 1 +0.33% | miss |
| 9 | gather at hit 31 at most 5 ms | 8.8 ms | miss |
| 10 | flags as given, every part rc 0, within 115 minutes | as given, rc 0, ended within 97 minutes | hit |
<!-- ps-score:end -->

Four of ten hit. The skip did what the prediction said: each wave's tail
lost one step, and time per output token fell by the 0.8% the rule had
added. Tokens/s rose 0.76% to 0.79% in the three cells where packing
changed little, and 1.12% on short prompts at 32.

Packing worked on short prompts and not on shared prefix. On short
prompts at 32, time to first token fell 29.6 ms with the ranges apart.
On shared prefix at 32 it fell 0.8 ms. In process, the packed hit batch
lost 55 ms of GEMM and gained 50 ms of attention.

In the score, pairs of figures are shared prefix first, then short
prompts. Item 5 missed by a hair: the shared c32 ratio is 1.00794, under
the 1.008 floor.

### Time to first token

Time to first token p50, mean over six runs (min–max), ms:

<!-- ps-ttft:start -->
| Workload | Concurrency | pf | ps | ps − pf | Apart | vLLM | ps − vLLM |
|---|---|---|---|---|---|---|---|
| shared prefix | 8 | 188.6 (181.2–202.6) | 186.5 (180.7–196.6) | -2.1 | no | 207.7 (172.9–267.4) | -21.2 |
| shared prefix | 32 | 367.4 (354.1–383.4) | 366.6 (353.4–393.9) | -0.8 | no | 279.8 (257.6–311.1) | +86.8 |
| short prompts | 8 | 162.1 (160.7–164.2) | 162.0 (161.0–165.4) | -0.1 | no | 181.1 (180.2–182.3) | -19.1 |
| short prompts | 32 | 297.3 (292.4–301.3) | 267.7 (256.6–277.5) | -29.6 | yes | 281.7 (261.7–289.4) | -14.0 |
<!-- ps-ttft:end -->

On short prompts, `ps`'s time to first token is now below vLLM's mean at
both concurrencies. At 32 the ranges overlap, so that is not a measured
lead. On shared prefix at 32, nanoserve still trails vLLM by 86.8 ms.

### Throughput and time per token

Tokens/s, mean over six runs (min–max), and time per output token p50, ms:

<!-- ps-tps:start -->
| Workload | Concurrency | pf | ps | vLLM | ps/pf | ps/vLLM | ps/vLLM apart | TPOT pf | TPOT ps |
|---|---|---|---|---|---|---|---|---|---|
| shared prefix | 8 | 133.0 (132.8–133.2) | 134.0 (133.8–134.2) | 135.0 (134.2–135.3) | 1.0076 | 0.993 | yes | 59.11 | 58.64 |
| shared prefix | 32 | 482.8 (479.0–484.8) | 486.6 (483.3–488.3) | 481.0 (473.9–484.5) | 1.0079 | 1.012 | no | 63.70 | 63.20 |
| short prompts | 8 | 134.5 (134.4–134.6) | 135.5 (135.4–135.6) | 136.1 (136.0–136.2) | 1.0076 | 0.996 | yes | 58.66 | 58.21 |
| short prompts | 32 | 492.4 (491.2–493.0) | 498.0 (495.8–499.1) | 491.4 (489.8–492.8) | 1.0112 | 1.013 | yes | 63.05 | 62.53 |
<!-- ps-tps:end -->

On short prompts at concurrency 32, `ps` serves 1.3% more tokens/s than
vLLM, with the ranges apart: its slowest run (495.8) beat vLLM's fastest
(492.8). On shared prefix at 32 the 1.2% lead is inside the noise. At
concurrency 8 nanoserve is 0.4% to 0.7% behind, with the ranges apart.

### The skip

Time from a wave's last first token to its last finished request, median
over the waves, ms:

<!-- ps-tail:start -->
| Workload | Concurrency | pf | ps | Shorter by | pf / 128 | ps / 127 |
|---|---|---|---|---|---|---|
| shared prefix | 8 | 7507.6 | 7448.5 | 59.1 | 58.65 | 58.65 |
| shared prefix | 32 | 8094.6 | 8031.7 | 63.0 | 63.24 | 63.24 |
| short prompts | 8 | 7451.4 | 7392.7 | 58.6 | 58.21 | 58.21 |
| short prompts | 32 | 8012.4 | 7946.4 | 66.0 | 62.60 | 62.57 |
<!-- ps-tail:end -->

With the skip, the tail is 127 step-times, the 127 tokens each late row
makes after its first. The step the rule moved to the end of the wave is
gone.

### Packing, in process

Admission time, median of five, ms (`admitprof_packed` against the
admission run, a different card instance):

<!-- ps-admit:start -->
| Path | Batch | Packing runs | Admission run, ms | This run, ms | Change |
|---|---|---|---|---|---|
| miss | 31 | yes | 247.4 | 191.0 | -22.78% |
| hit | 31 | yes | 271.8 | 251.7 | -7.39% |
| hit | 7 | yes | 103.2 | 101.3 | -1.87% |
| miss | 1 | no | 68.7 | 68.8 | +0.11% |
| miss | 7 | no (captured graph) | 96.8 | 90.0 | -7.02% |
| hit | 1 | no | 75.9 | 76.2 | +0.33% |
<!-- ps-admit:end -->

Where the batch-31 time went, GPU ms per admission, admission run →
this run. Attention is the memory-efficient attention kernel; copies are
the `direct_copy` and `CatArrayBatchedCopy` kernels. The admission run's
profiler filed the attention kernel under GEMM (a fault
[its result](l4_admit.md#result) records), so its GEMM figures here have
the attention kernel taken out:

<!-- ps-split:start -->
| Path | Batch | GEMM | Attention | Copies | Gather | Admission |
|---|---|---|---|---|---|---|
| miss | 31 | 203.8 → 150.9 | 5.4 → 7.7 | 2.7 → 1.8 | – | 247.4 → 191.0 |
| hit | 31 | 146.7 → 91.6 | 21.8 → 72.1 | 42.0 → 31.4 | 13.3 → 8.8 | 271.8 → 251.7 |
<!-- ps-split:end -->

On the miss path GEMM time fell 52.9 ms, more than the one tile in six
(35 ms) the kernel names suggested, and attention grew 2.3 ms. Part of
the 22.78% drop in admission time is the card instance, not packing
(below).

On the hit path GEMM time fell 55.1 ms, also more than predicted, but
attention grew 50.3 ms: it took back 91% of the GEMM saving. The packed
row puts 368 suffix queries against all 1,024 keys (both prefixes and
every suffix) under one mask: 376.8k query-key pairs, where the 31
padded rows held 174.6k (16 queries against 352 keys each). The kernel
computes the masked pairs too. That is arithmetic on the shapes; why the
kernel takes 3.3 times as long for 2.2 times the pairs is not measured.
The copies fell 10.6 ms, not most of 42.0, and the gather of two
prefixes took 8.8 ms against 4.0 ms for one at batch 1.

Item 8 missed on a path packing does not run: the miss batch of 7 goes
through the captured graph in both runs, and it was 7.02% faster here.
That this is the card instance and not the change is an inference. The
data fit it: that batch ran the same 12 top kernels and 1,422 kernels per
admission in both runs, and during the in-process part this card's mean
SM clock was 1,724 MHz against 1,594 (8.2% higher), at most 62.5 C
against 80.6. It is still a miss against the written range.

The same card effect would reach the batch-31 rows. 7.02% of the hit
batch's old 271.8 ms is 19.1 ms, nearly all of the 20.1 ms it saved in
process, so in process packing's net effect on the hit path is not told
apart from the card's. The served shared-prefix TTFT moved 0.8 ms.
`ps`'s runs there spread over 40.5 ms (353.4 to 393.9), so the served
figure could not resolve a 20 ms change either.

### What follows

By the rule written with the prediction:

- Items 2 and 3 hold, so the skip becomes the default, and the
  prefill-first rule with it, in one PR.
- Item 4 missed on shared prefix at 32 (and item 8 missed), so packing
  stays opt-in. The in-process split above is why: packed attention on
  the hit path costs most of what packed GEMMs save.
- Only one flag becomes the default, so the README's 7B L4 rows do not
  move to `ps` figures; `ps` carries packing.

The next packing change is to keep the GEMMs packed and run attention
per prompt, so each suffix computes only against its own prefix and
itself. On the miss path the packed attention cost 2.3 ms; on the hit
path it is the 50 ms that cancelled the GEMM saving.

### Limits

- `ps` carries both flags. The skip's share is read from the tail and
  time per token, packing's from time to first token and the in-process
  part; no server ran either alone.
- The in-process comparison is across two card instances; the
  captured-graph batch of 7 moved 7.02% with no code change on its path.
- Why the masked attention kernel is slower per pair is not measured.
- The wall time in item 10 is bounded from control's spawn record (09:22
  UTC), the in-process part's start and the parts' minutes; the weight
  fetch is not timed in the bundle.
- One card, one session per order, at the card's power limit throughout.
