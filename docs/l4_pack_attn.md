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
