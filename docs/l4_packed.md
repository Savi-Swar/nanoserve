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
