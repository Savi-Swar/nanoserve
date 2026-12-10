# The shipped default and attention per prompt, served on the L4

## Why

This session measures two things.

**The default as shipped has not been measured.** Since PR 54, the engine runs the
prefill-first rule and the idle-step skip by default, with packing off. The
[packed run](l4_packed.md#result) measured the skip only together with
packing, so the README says the default is not measured on any device.
This run serves it on its own, as `nanoserve_prefix_default`.

**Packing's hit path.** In the packed run, the hit batch of 31 lost 55.1
ms of GEMM and gained 50.3 ms of attention. The packed row put 368
suffix queries against 1,024 keys under one mask: 376.8k query-key
pairs, where the 31 padded rows held 174.6k. The kernel computes the
masked pairs too. Packing stayed opt-in. This run keeps the GEMMs packed
and runs attention per prompt, the next change that result named.

## The change

The code this run pins (`616af1c4e4d9`) adds:

- `NANOSERVE_PACKED_ATTN=per_prompt` (server/packed_attention.py), used
  with `NANOSERVE_PACKED_PREFILL=1`.
  - The projections and the MLP run on the packed row, as before.
  - In each layer, attention scatters the packed queries into one padded
    row per prompt. Each row's keys are its own cached prefix and its own
    suffix, gathered from the packed keys.
  - One SDPA call runs on those rows. Each key/value head's 7 query heads
    are folded into its query rows, so no key is copied per query head.
    Transformers' masked SDPA path copies every key and value 7 times
    (`repeat_kv`).
  - The outputs are gathered back into the packed row.
  - Tests (tests/test_packed_attention.py):
    - each query sees exactly the keys the block-diagonal mask allows,
      checked column by column;
    - the output matches SDPA over the masked row;
    - the tiny model gives the same tokens as the padded paths, plain and
      fused.

  The default, `mask`, is unchanged.

- `nanoserve_prefix_pp` in `bench.compare`: `nanoserve_prefix_default`
  with `NANOSERVE_PACKED_PREFILL=1` and `NANOSERVE_PACKED_ATTN=per_prompt`.
  Every nanoserve server now sets `NANOSERVE_PACKED_ATTN`, and `/info`
  reports `packed_attn`.
- Repro parts `admitprof_abba`, `short_pp` and `headline_pp`, and their
  summary (tests/test_pack_attn_code.py).

## The run

`scripts/l4_pack_attn.py` runs repro parts
`admitprof_abba,short_pp,headline_pp,summary` at the commit it pins, on
one L4 (Modal):

- Qwen2.5-7B-Instruct is served with the tensor-core kernel
  (`NANOSERVE_FUSED_ATTN=3`) and captured prefill, with the prefix cache
  on.
- `admitprof_abba`: the admission run's bench four times on the same
  card, in process: the defaults (`d1`), per prompt (`pp1`), per prompt
  (`pp2`), the defaults (`d2`). Each arm runs first in one pair. About 11
  minutes.
- Three servers per `bench.compare` session: vLLM 0.34.0, `d`
  (`nanoserve_prefix_default`) and `pp` (`nanoserve_prefix_pp`). Each
  serves concurrency 8 and 32, 3 runs each, 128 tokens per request.
- Two sessions per workload: `vllm d pp`, then `pp d vllm`. `d` is in the
  middle both times.
- About 105 minutes on the card, about 1.8 L4-hours.

## How much attention per prompt should save

The estimates are in process, against the defaults on the same card. The
packed run's in-process part ran on a different card instance from the
admission run's. There, the captured batch of 7, which packing does not
touch, ran 7.02% faster. The estimates below take that 7.02% off the
admission run's figures to get the defaults on one card. That correction
is an inference. The ABBA part measures `d` and `pp` on one card, so the
prediction does not depend on it.

- **Hit path.** Padded, the admission took 271.8 ms, or about 252.7 ms on
  the packed run's card. Packing with the mask took 251.7 ms, 72.1 ms of
  it attention. Per prompt, attention runs the padded shapes again: 31
  rows of 2 to 16 suffix queries against a 320- or 336-token prefix
  each. Padded, that attention took 21.8 ms. Gathering each row's keys
  writes about 0.6 GB per forward (31 rows × up to 352 keys × 4 heads ×
  128 × 2 bytes, keys and values, 28 layers). Allowing 5 ms for that,
  the estimate is 251.7 − 72.1 + 21.8 + 5 = 206.4 ms, 0.817 of the
  default.
- **Miss path.** Packing with the mask took 191.0 ms, 7.7 ms of it
  attention, against 5.4 padded. Allowing 1 ms for the gather, the
  estimate is 191.0 − 7.7 + 5.4 + 1 = 189.7 ms, against about 230.0 for
  the default: 0.825.
- **Hit at 7.** Packing with the mask took 101.3 ms. The default on that
  card would take about 96.0 ms. Attention per prompt takes back only
  the 1.6 ms the mask added (4.5 ms against 2.9), so the estimate is
  still about 1.04 of the default.

Without the card correction, the batch-31 estimates are 0.759 of the
default on the hit path and 0.767 on the miss path. Item 2's band holds
the estimate either way.
- **Served.** In the packed run, the miss batch's in-process saving was
  about 39.0 ms on one card (230.0 to 191.0). Served time to first token
  on short prompts at 32 fell 29.6 ms, 0.76 of that saving. The same
  share of this estimate's hit saving (46.3 ms) is about 35.2 ms on
  shared prefix at 32. The same share of its miss saving (40.3 ms) is
  about 30.6 ms on short prompts at 32.

## Prediction

`d` and `pp` are the two nanoserve servers. Served figures are taken in
each order (three runs) and pooled over both (six runs). A range is
apart when the two min–max ranges do not overlap.

**An item holds only if it holds in each order and pooled.** A gain that
shows in one order only is not a result. In process, each ABBA pair (`d1`
with `pp1`, and `pp2` with `d2`) is scored on its own, using the median
of five per batch.

1. **The session matches the last one.** vLLM's tokens/s is within 2% of
   the last session's vLLM mean, in each cell. `d`'s time to first token
   p50 is within 15% of the last session's rule-on server (`pf`).
2. **In process, batch 31.** In each pair, the `pp`/`d` admission ratio is
   0.74 to 0.90 on the hit path and 0.74 to 0.90 on the miss path.
3. **In process, the hit batch of 31.** In each pair, `pp`'s attention
   kernel time is at most 1.15 times `d`'s, and its GEMM time is 25% to
   45% below `d`'s.
4. **In process, the other paths.** In each pair:
   - where `pp` changes nothing (miss at 1, miss at 7 on the captured
     graph, hit at 1), `pp`/`d` is 0.97 to 1.03;
   - at hit 7, `pp`/`d` is 0.98 to 1.08.
5. **Served, time to first token p50, `pp` − `d`:**
   - short prompts at 32: −20 to −45 ms, with the ranges apart;
   - shared prefix at 32: −15 to −60 ms;
   - shared prefix at 8: within 15 ms either side;
   - short prompts at 8: within 10 ms either side (no packing there).
6. **Served, throughput.** In every cell, the `pp`/`d` tokens/s ratio is
   0.997 to 1.008, and `pp` time per output token p50 is within 0.5% of
   `d`'s.
7. **The default against vLLM, the first measurement:**
   - the `d`/vLLM tokens/s ratio is 0.988 to 0.999 at concurrency 8 and
     1.000 to 1.022 at 32, in both workloads;
   - `d` time to first token p50 is below vLLM's mean at 8 in both
     workloads;
   - at 32, `d` is −10 to +40 ms from vLLM's mean on short prompts, and
     +50 to +125 ms above it on shared prefix.
8. **`pp` against vLLM, at concurrency 32:**
   - time to first token p50 is below vLLM's mean on short prompts, and
     20 to 90 ms above it on shared prefix;
   - the `pp`/vLLM tokens/s ratio is 1.002 to 1.030 in both workloads.
9. **The run itself.** Every server reports the flags it was given
   (`prefill_first`, `packed_prefill`, `skip_idle_step` and `packed_attn`
   in `/info`). Every part ends with rc 0. The run ends within 120
   minutes of the wrapper's start.

What the result decides:

- **The default.** If item 1 holds and every `d` session ends with rc 0,
  the README's 7B L4 rows move to `d`'s figures, labelled as the
  engine's defaults. The README limit that says the default is not
  measured comes out. Both happen in one PR, whatever items 2 to 8
  show. If item 1 misses, the rows stay and the result says why.
- **Packing.** Packing with attention per prompt
  (`NANOSERVE_PACKED_PREFILL=1`, `NANOSERVE_PACKED_ATTN=per_prompt`)
  becomes the default in its own PR only if items 2, 4, 5 and 6 all hold,
  each in every order and every pair.
  - That PR adds a cap: a batch with more prompt tokens than the largest
    packed batch this run measured falls back to the padded path. The cap
    gets its own CPU test.
  - Otherwise packing stays opt-in, and the result says which item missed
    and what the in-process split shows.
  - The `mask` mode stays opt-in either way.
- **Items 3, 7 and 8** explain the result; they license nothing.

## Limits

- One card, and one session per order: a per-order figure is three runs.
- `d` runs in the middle both times. `pp` is first in one order and last
  in the other.
- In process, the arms alternate once (ABBA). A drift between parts is
  split between the arms, not removed.
- The 7.02% card correction in the estimates is an inference from the last
  run. Items 2 to 4 compare `d` and `pp` on one card and do not use it.
- vLLM's time to first token varied widely in the last session (172.9 to
  267.4 ms on shared prefix at concurrency 8). Items 7 and 8 compare
  against means.
- Attention per prompt pads the attention batch to the longest suffix and
  the longest past. A batch of very different prompt lengths would pay
  that padding in attention, though not in the GEMMs. This run's prompts
  are close in length.
- The result covers short and shared-prefix prompts only. It is one GPU,
  not tensor parallelism.
- With attention per prompt, the forward still builds the full packed mask
  (`packed_mask`), which per-prompt attention does not use. Building it is
  charged to `pp`'s admission time.
- The per-prompt plan is module state, set for the duration of one packed
  forward. That is safe in this engine because a packed admission's forward
  finishes before any other forward runs. An engine that decodes on another
  thread during a packed admission would need the plan to be thread-local.

## Result

Run files: [results/l4_pack_attn/](../results/l4_pack_attn/). One L4 (Modal
L4C4), commit `616af1c4e4d9` with a clean tree, every part rc 0. The
prediction was merged at 15:24:40 UTC on 2026-12-10 (`a6faece`); the run
was spawned at 15:25:05 and its in-process part started at 15:29. The
parts took 94.4 minutes after 1.8 minutes of setup. The only throttle
reason the card reported was its power limit (`sw_power_cap`), in all 72
served runs and in each in-process part.

<!-- pa-score:start -->
| # | Predicted | Measured | Verdict |
|---|---|---|---|
| 1 | vLLM tokens/s within 2%, `d` TTFT within 15% of the last session's `pf` | vLLM tokens/s -0.14% to +0.12%; `d` TTFT -3.3% to +1.3% | hit |
| 2 | batch 31 `pp`/`d`: hit 0.74–0.90, miss 0.74–0.90 | hit 0.722, 0.710; miss 0.866, 0.856 | miss |
| 3 | hit 31: `pp` attention ≤ 1.15× `d`; GEMM 25–45% below | attention 0.25×, 0.25×; GEMM 25.4%, 25.6% below | hit |
| 4 | miss 1, miss 7, hit 1 within 0.97–1.03; hit 7 0.98–1.08 | miss 1 1.003, 1.005; miss 7 1.015, 1.008; hit 1 0.996, 1.004; hit 7 0.951, 0.946 | miss |
| 5 | TTFT `pp` − `d`: short c32 −45 to −20 (apart); shared c32 −60 to −15; shared c8 within 15; short c8 within 10 | shared prefix c8 -5.6 to -5.3; shared prefix c32 -67.5 to -62.1 (apart in each); short prompts c8 -1.9 to +0.9; short prompts c32 -34.8 to -24.1 (apart in each) | miss |
| 6 | `pp`/`d` tokens/s 0.997–1.008; TPOT within 0.5% | `pp`/`d` 0.9985 to 1.0073; TPOT within 0.03% | hit |
| 7 | `d`/vLLM c8 0.988–0.999, c32 1.000–1.022; TTFT below vLLM at c8; short c32 −10 to +40; shared c32 +50 to +125 | c8 0.9923 to 0.9949, c32 1.0088 to 1.0152; TTFT c8 -23.5 to -18.6, short c32 +2.7 to +18.6, shared c32 +73.3 to +88.1 | hit |
| 8 | c32: TTFT short below vLLM, shared +20 to +90; `pp`/vLLM 1.002–1.030 | TTFT short -21.4 to -16.2, shared +11.2 to +20.6; `pp`/vLLM 1.0107 to 1.0226 | miss |
| 9 | flags as given, every part rc 0, within 120 minutes | as given, rc 0, ended within 99 minutes | hit |
<!-- pa-score:end -->

Five of nine hit. Items 2, 4 and 5 missed, and item 8 with them, and
every miss is a larger saving than predicted:

- the hit batch of 31 went from 264.2 to 190.7 ms in the first pair and
  268.2 to 190.4 ms in the second, 0.722 and 0.710 of `d` against a band
  of 0.74 to 0.90 (the miss batch, 0.866 and 0.856, is inside it);
- the hit batch of 7, which was to stay about 4% slower, ran about 5% faster;
- served time to first token at concurrency 32 fell 62.1 to 67.5 ms on
  shared prefix, past the band's −60, and 24.1 to 34.8 ms on short prompts,
  inside its band, with the ranges apart in each order and pooled;
- on shared prefix at 32, `pp` came within 11.2 to 20.6 ms of vLLM's mean,
  where the band started at 20.

The shipped default, `d`, matches the last session (item 1) and is the
first measurement of the engine's defaults on the L4 (item 7, all hit).

In the score, `pp`/`d` pairs are the first ABBA pair then the second;
served ranges run over vLLM first, nanoserve first and pooled.

### Time to first token

Time to first token p50, mean (min–max), ms; three runs per order, six
pooled:

<!-- pa-ttft:start -->
| Workload | Concurrency | Order | d | pp | pp − d | Apart | vLLM | d − vLLM | pp − vLLM |
|---|---|---|---|---|---|---|---|---|---|
| shared prefix | 8 | vLLM first | 186.8 (180.3–198.7) | 181.5 (174.4–193.7) | -5.3 | no | 210.3 (178.6–270.3) | -23.5 | -28.7 |
| shared prefix | 8 | nanoserve first | 185.9 (177.6–199.9) | 180.3 (172.8–193.8) | -5.6 | no | 209.3 (179.6–266.7) | -23.4 | -29.0 |
| shared prefix | 8 | pooled | 186.3 (177.6–199.9) | 180.9 (172.8–193.8) | -5.4 | no | 209.8 (178.6–270.3) | -23.5 | -28.9 |
| shared prefix | 32 | vLLM first | 355.3 (347.1–362.7) | 287.7 (274.3–301.0) | -67.5 | yes | 267.1 (231.1–299.6) | +88.1 | +20.6 |
| shared prefix | 32 | nanoserve first | 359.2 (349.5–370.6) | 297.0 (279.1–329.2) | -62.1 | yes | 285.8 (273.3–296.0) | +73.3 | +11.2 |
| shared prefix | 32 | pooled | 357.2 (347.1–370.6) | 292.4 (274.3–329.2) | -64.8 | yes | 276.5 (231.1–299.6) | +80.7 | +15.9 |
| short prompts | 8 | vLLM first | 161.8 (161.1–162.9) | 162.7 (161.1–164.5) | +0.9 | no | 181.4 (181.2–181.7) | -19.6 | -18.7 |
| short prompts | 8 | nanoserve first | 162.3 (160.7–163.7) | 160.4 (159.7–161.0) | -1.9 | no | 180.9 (180.1–181.4) | -18.6 | -20.5 |
| short prompts | 8 | pooled | 162.0 (160.7–163.7) | 161.6 (159.7–164.5) | -0.5 | no | 181.2 (180.1–181.7) | -19.1 | -19.6 |
| short prompts | 32 | vLLM first | 293.5 (292.5–295.4) | 269.4 (264.2–277.4) | -24.1 | yes | 290.7 (272.8–303.6) | +2.7 | -21.4 |
| short prompts | 32 | nanoserve first | 301.2 (290.7–308.2) | 266.5 (258.5–276.2) | -34.8 | yes | 282.6 (281.1–284.5) | +18.6 | -16.2 |
| short prompts | 32 | pooled | 297.4 (290.7–308.2) | 267.9 (258.5–277.4) | -29.4 | yes | 286.7 (272.8–303.6) | +10.7 | -18.8 |
<!-- pa-ttft:end -->

### Throughput and time per token

Tokens/s, mean (min–max), and time per output token p50, ms:

<!-- pa-tps:start -->
| Workload | Concurrency | Order | d | pp | vLLM | pp/d | d/vLLM | d/vLLM apart | pp/vLLM | pp/vLLM apart | TPOT d | TPOT pp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| shared prefix | 8 | vLLM first | 134.1 (133.8–134.3) | 133.9 (133.0–134.4) | 135.1 (134.3–135.6) | 0.9985 | 0.9923 | yes | 0.9908 | no | 58.63 | 58.63 |
| shared prefix | 8 | nanoserve first | 134.1 (133.9–134.4) | 134.1 (133.6–134.4) | 135.1 (134.4–135.5) | 1.0000 | 0.9930 | yes | 0.9930 | no | 58.62 | 58.60 |
| shared prefix | 8 | pooled | 134.1 (133.8–134.4) | 134.0 (133.0–134.4) | 135.1 (134.3–135.6) | 0.9992 | 0.9927 | no | 0.9919 | no | 58.62 | 58.61 |
| shared prefix | 32 | vLLM first | 487.6 (485.7–488.9) | 491.1 (488.2–492.9) | 480.3 (473.7–483.9) | 1.0073 | 1.0152 | yes | 1.0226 | yes | 63.16 | 63.17 |
| shared prefix | 32 | nanoserve first | 487.1 (484.7–488.5) | 489.5 (482.9–492.8) | 480.7 (473.8–484.5) | 1.0049 | 1.0132 | yes | 1.0182 | no | 63.17 | 63.16 |
| shared prefix | 32 | pooled | 487.3 (484.7–488.9) | 490.3 (482.9–492.9) | 480.5 (473.7–484.5) | 1.0061 | 1.0142 | yes | 1.0204 | no | 63.17 | 63.16 |
| short prompts | 8 | vLLM first | 135.5 (135.5–135.6) | 135.5 (135.4–135.6) | 136.2 (136.1–136.2) | 0.9999 | 0.9949 | yes | 0.9948 | yes | 58.22 | 58.22 |
| short prompts | 8 | nanoserve first | 135.5 (135.5–135.6) | 135.5 (135.5–135.6) | 136.2 (136.2–136.3) | 1.0002 | 0.9948 | yes | 0.9950 | yes | 58.21 | 58.21 |
| short prompts | 8 | pooled | 135.5 (135.5–135.6) | 135.5 (135.4–135.6) | 136.2 (136.1–136.3) | 1.0001 | 0.9949 | yes | 0.9949 | yes | 58.21 | 58.22 |
| short prompts | 32 | vLLM first | 496.4 (495.9–496.9) | 497.3 (495.4–498.3) | 490.9 (490.1–491.8) | 1.0019 | 1.0111 | yes | 1.0131 | yes | 62.56 | 62.57 |
| short prompts | 32 | nanoserve first | 496.2 (495.5–496.8) | 497.1 (494.6–498.6) | 491.8 (490.9–493.1) | 1.0019 | 1.0088 | yes | 1.0107 | yes | 62.57 | 62.56 |
| short prompts | 32 | pooled | 496.3 (495.5–496.9) | 497.2 (494.6–498.6) | 491.4 (490.1–493.1) | 1.0019 | 1.0100 | yes | 1.0119 | yes | 62.56 | 62.56 |
<!-- pa-tps:end -->

`pp`'s tokens/s is within 0.73% of `d`'s in every cell and order, with the
ranges overlapping. At concurrency 32 both nanoserve servers serve more
tokens/s than vLLM with the ranges apart, except `pp` on shared prefix
nanoserve first and pooled. At concurrency 8 both trail vLLM by 0.5% to
0.9%.

### In process

Admission time, median of five, ms, in the order the arms ran:

<!-- pa-admit:start -->
| Path | Batch | d1 | pp1 | pp2 | d2 | pp1/d1 | pp2/d2 |
|---|---|---|---|---|---|---|---|
| miss | 1 | 68.6 | 68.8 | 68.9 | 68.6 | 1.003 | 1.005 |
| miss | 7 | 91.6 | 92.9 | 93.4 | 92.7 | 1.015 | 1.008 |
| miss | 31 | 235.8 | 204.3 | 202.0 | 236.2 | 0.866 | 0.856 |
| hit | 1 | 76.4 | 76.2 | 75.9 | 75.6 | 0.996 | 1.004 |
| hit | 7 | 103.5 | 98.4 | 97.9 | 103.5 | 0.951 | 0.946 |
| hit | 31 | 264.2 | 190.7 | 190.4 | 268.2 | 0.722 | 0.710 |
<!-- pa-admit:end -->

Where the time went, GPU ms per admission, `d` → `pp`. Attention is the
memory-efficient attention kernel. Copies (`direct_copy`,
`CatArrayBatchedCopy`) and indexing (`index_elementwise`,
`vectorized_gather`) count only the kernels among each profile's top 12,
so a 0.0 means not in the top 12. Gather is the prefix gather phase:

<!-- pa-split:start -->
| Path | Batch | Pair | GEMM | Attention | Copies | Indexing | Gather | Admission |
|---|---|---|---|---|---|---|---|---|
| miss | 31 | d1 → pp1 | 188.7 → 157.8 | 5.0 → 2.2 | 2.5 → 1.9 | 0.0 → 2.3 | – | 235.8 → 204.3 |
| miss | 31 | d2 → pp2 | 192.7 → 158.6 | 5.1 → 2.3 | 2.6 → 1.9 | 0.0 → 2.3 | – | 236.2 → 202.0 |
| hit | 7 | d1 → pp1 | 68.8 → 67.1 | 2.8 → 0.8 | 6.8 → 3.4 | 0.0 → 1.9 | 5.7 → 3.7 | 103.5 → 98.4 |
| hit | 7 | d2 → pp2 | 68.5 → 67.3 | 2.9 → 0.9 | 7.3 → 3.5 | 0.0 → 1.9 | 5.7 → 3.8 | 103.5 → 97.9 |
| hit | 31 | d1 → pp1 | 137.4 → 102.4 | 21.3 → 5.3 | 40.5 → 14.5 | 2.0 → 9.1 | 13.4 → 8.7 | 264.2 → 190.7 |
| hit | 31 | d2 → pp2 | 137.7 → 102.5 | 21.4 → 5.3 | 40.5 → 14.6 | 2.0 → 9.0 | 14.5 → 8.8 | 268.2 → 190.4 |
<!-- pa-split:end -->

On the hit batch of 31, GEMM time fell 34.9 to 35.2 ms, at the bottom of
item 3's 25% to 45%. The estimate had attention per prompt costing what
padded attention costs, 21.8 ms. It cost far less: attention fell from
21.3 ms to 5.3 in the first pair and 21.4 ms to 5.3 in the second, the
same kernel about four times faster. Copies fell about 26 ms.

Why the same kernel is four times faster is arithmetic on the shapes and
the kernel's name (`fmha_cutlassF_f16_aligned_64x128`, 64-query tiles), not
a profile of its tiling. Padded, each of a row's 28 query heads brings
about 16 queries, a quarter of a 64-query tile: 31 × 28 = 868 tiles per
key block. Folded, each of the 4 key/value heads brings 7 × 16 = 112
queries, which fill two tiles: 31 × 4 × 2 = 248. That is 3.5 times fewer
tiles over the same keys, against 4.0 times less kernel time measured. The
112 direct-copy calls in `d`'s padded forward (24.6 ms) are not among
`pp`'s top 12 kernels. That they are `repeat_kv`'s copies of keys and
values for each query head is an inference.

The hit batch of 7 is packed too, and the same fold took its attention
from 2.8 ms to 0.8 and its copies from about 7 ms to 3.5. The estimate of
1.04 there came from the mask mode's attention cost.

On the miss batch of 31, GEMM time fell 30.9 to 34.0 ms and attention
2.7 to 2.8 ms. Its ratio, 0.866 and 0.856, is inside the band, above the estimate of 0.825.

`d` took 264.2 and 268.2 ms at hit 31, between the 252.7 the estimate used
after its card correction and the 271.8 of the admission run. The ABBA
pairs compare `pp` with `d` on one card, so the misses do not come from
that correction: against the uncorrected estimate (0.759) the hit ratios
still miss.

### What follows

By the rule written with the prediction:

- Item 1 holds and every `d` session ended rc 0, so the README's 7B L4
  rows move to `d`'s figures, labelled as the engine's defaults, and the
  README limit that says the default is not measured comes out, in one
  PR.
- Items 2, 4 and 5 missed, so packing with attention per prompt stays
  opt-in. The misses are all on the side of a larger saving, but the rule
  names bands, not directions, and this result does not license the
  default. Making it the default needs a new prediction, written from
  these figures, and a run that scores it.
- The `mask` mode stays opt-in.

### Limits

- One card, one session per order: a per-order figure is three runs. `d`
  ran in the middle both times.
- The in-process arms alternate once (ABBA); a drift between parts is
  split between the arms, not removed. The two pairs agree within 4.0 ms
  on every batch-31 admission.
- Copies and indexing count only each profile's top 12 kernels. At hit 31
  the 12th kernel takes 2.03 to 2.04 ms in `d` and 1.87 to 1.88 ms in `pp`, so
  a copy kernel under that cutoff in either arm is not counted, and "about
  26 ms" is a top-12 figure.
- Why the attention kernel is four times faster is inferred from the
  shapes and the kernel's tile size; its tiling is not profiled. That the
  copies `pp` drops are `repeat_kv`'s is also inferred.
- The prompts are close in length (suffixes of 2 to 16 tokens, prefixes of
  320 and 336), so attention per prompt pays little padding here. A batch
  of very different lengths was not measured.
- The wall time in item 9 is bounded from control's spawn record, the
  in-process part's start (to the minute) and the parts' minutes.
