# Where a LoRA hot swap's cost goes, on a T4: the prediction

Written on 2026-12-17, before the session, and pushed before it starts.
Text above the first dated addendum is never edited after the push; a test
holds it to its pushed bytes.

## What this session measures

The roadmap row is 50 LoRA adapters hot-swapped at under 5% throughput
cost. The last session ([lora_kdef_t4.md](lora_kdef_t4.md)) measured 6.5%
with every row on a different adapter (mixed_k) and 9.0% while
hot-swapping (hotswap_k), through the delta kernel under CUDA graphs. In
each of its five runs hotswap_k trailed mixed_k by 2.2% to 3.0%, about 7 to
9 ms of decode loop per swap (15 swaps in a run of 4,096 tokens).

A swap does two pieces of work on the decode loop's thread.
`LoRABank.load()` stages the adapter on the host: it zeroes a buffer per
packed tensor, stacks and casts the weights, about 8.7 MB. At the next
step, `apply_pending()`, called from `set_rows()` before every forward,
copies each staged tensor into the slot from pageable memory, and each
copy blocks.

This branch adds two changes, both off by default:

- `LoRABank(async_copy=True)`: `load()` stages into pinned buffers kept in
  a pool, and `apply_pending()` copies them on a side CUDA stream. The
  slot is committed (named in `slots`, its scale set) only once the copy's
  event has completed. Until then no row can name it. A request that names
  the adapter waits for that one copy.
- `bench.lora_study --swap-ab`: three more hot-swap arms on the kernel path,
  making a 2x2 with hotswap_k. `hotswap_kt` calls `load()` on a worker
  thread, as a server's HTTP thread does. `hotswap_ka` uses the async
  copy, and `hotswap_kat` uses both. Every timed run records the host time
  inside its window spent in `load()` and in `apply_pending()`.

**This lever cannot meet the row on its own.** At best it brings a hot
swap down to the mixed_k cost, and mixed_k was 6.5% and 5.5% in the last
two sessions. The kernel's base-model rows alone (idle_k) cost 4.3%.

## The session

One Kaggle T4 session (`scripts/kaggle_lora_swap.py`) at the commit that
adds this file, in this order:

1. setup: clone at the pinned commit, `uv sync`; the tree must be clean.
2. tests: on CUDA, `tests/test_lora_graphs.py`, `tests/test_lora_study.py`,
   `tests/test_lora_delta.py`, `tests/test_lora.py` and
   `tests/test_lora_async_copy.py`. If any fails, the session stops.
3. graphs: `bench.lora_study --device cuda --graphs --kernel-ab --swap-ab
--batch 32 --runs 10` with `Qwen/Qwen2.5-1.5B-Instruct` and 50 rank-16
   adapters on q/k/v/o. The ten conditions (base, idle, mixed, hotswap,
   idle_k, mixed_k, hotswap_k, hotswap_kt, hotswap_ka, hotswap_kat) run in
   rotation, so over ten runs each takes every position once. The kernel
   config is the earlier sessions' (`block_k 256, block_n 256, n_split 0,
num_warps 4`). Each timed run records the GPU's SM clock, power and
   throttle reasons (`nvidia-smi`, every 0.5 s).

Planned about 0.25 GPU-hours, cap 1.0, logged in the GPU ledger.

## The prediction

A cost is the study's `cost_vs_base`: one minus a condition's mean
tokens/s over the plain model's. An arm's swap gap is paired by run: the
mean over the ten runs of one minus the arm's tokens/s over mixed_k's in
the same run, in percentage points. Host time per swap is an arm's mean
per-run host seconds, minus mixed_k's for `apply_pending()`, divided by
the swaps in a run.

| item | prediction                                                                                                                                                                                                                   |
| ---- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1    | the session runs as written: setup at the pinned commit with a clean tree, the CUDA tests pass, the study returns rc 0 and writes `"valid": true`, and every timed run of a hot-swap arm makes 15 swaps and records 15 loads |
| 2    | hotswap_k's swap gap: 1.8 to 3.8 points (the last two sessions: 2.6 and 3.4)                                                                                                                                                 |
| 3    | hotswap_kat's swap gap: at most 1.0 point, and below hotswap_k's in every run                                                                                                                                                |
| 4    | hotswap_kt's and hotswap_ka's swap gaps are each at least 0.4 points below hotswap_k's: moving the staging and making the copy async each help                                                                               |
| 5    | host time per swap: hotswap_k's `apply_pending()` is at least 1.0 ms per swap; hotswap_ka's is under 0.3 ms per swap; hotswap_k's `load()` is 1 to 8 ms per swap                                                             |
| 6    | mixed_k's cost: 4.5% to 8.5%                                                                                                                                                                                                 |
| 7    | hotswap_kt's cost (a server's thread split, with the current blocking copy): 5.5% to 9.5%; hotswap_kat's cost: 4.5% to 9.0%                                                                                                  |
| 8    | the row: missed                                                                                                                                                                                                              |

Item 7's first half answers whether hot-swapping with a server's thread
split costs more than the study's inline swap. The prediction is that it
costs less, because staging leaves the decode thread (torch releases the
GIL inside its ops). If staging contends for the host instead, hotswap_kt
comes out above hotswap_k, and the outcome says so.

## The rule for the row

- **met**: item 1 holds and the mixed_k and hotswap_kat costs are both
  under 5.0%;
- **missed**: item 1 holds and either is 5.0% or more;
- **not called**: item 1 fails.

hotswap_kat decides the row because it is how a server would hot-swap with
the lever on: `load()` on the HTTP thread and the copy async. The flag stays
off by default in this change. Turning it on in the served engine is a
separate change, made only if item 3 holds. That change must also keep
pinned allocation out of a CUDA graph capture (a `load()` on the HTTP
thread while the engine captures a bucket), which this session does not
test.

## How a clock difference is scored

Items are scored on tokens/s as measured, the throughput a server gets at
the clock its power cap allows. Beside each cost the outcome reports,
unscored, each arm's mean SM clock and power. The swap gaps are paired
within a run, so a clock that drifts across the session moves both arms of
a pair together.

A session that fails in setup or in a step for a reason in the host, not in
the code (no GPU, a quota stop, a network failure), may be rerun once at
the same commit; a dated addendum says so before the rerun's results are
read.

## If the row stays missed: the next lever

idle_k shows that the delta kernel costs 4.3% with no adapter row at all,
which is most of mixed_k's 6.5%. The next lever is that fixed cost:

- one launch for the q, k and v deltas, which share their input, in place
  of three per layer;
- then segment batching for mixed rows, so that each adapter's weights are
  read once per segment rather than gathered per row.

Neither is measured here.

## 2026-12-17: the outcome

The session ran once, as written: Kaggle version 1, pushed at 19:21:34Z
after the prediction (19:21:08Z), at d156181 with a clean tree. It used a
Tesla T4, passed 104 CUDA tests, and the study returned rc 0 with
`"valid": true`. It used 0.20 GPU-hours. The files are in
[results/lora_swap_t4/session](../results/lora_swap_t4/session) and the
scorer's output is
[results/lora_swap_t4/summary.json](../results/lora_swap_t4/summary.json).
**Seven of eight items hit; the row is missed, as predicted.**

| item | result                                                                                                | hit |
| ---- | ----------------------------------------------------------------------------------------------------- | --- |
| 1    | as written; every timed run of a swap arm made 15 swaps and recorded 15 loads                         | yes |
| 2    | hotswap_k's swap gap 2.94 points                                                                      | yes |
| 3    | hotswap_kat's swap gap 0.38 points, below hotswap_k's in all ten runs                                 | yes |
| 4    | below hotswap_k's gap: hotswap_kt by 2.14 points, hotswap_ka by 0.58                                  | yes |
| 5    | apply_pending() per swap: hotswap_k 2.34 ms, hotswap_ka 0.49 ms (predicted under 0.3); load() 6.79 ms | no  |
| 6    | mixed_k's cost 5.49%                                                                                  | yes |
| 7    | hotswap_kt's cost 6.24%, hotswap_kat's 5.86%                                                          | yes |
| 8    | missed: mixed_k 5.49% and hotswap_kat 5.86%, both 5.0% or more                                        | yes |

**Where a swap's cost went.** Staging was the larger part, not the copy.
`load()` spent 6.79 ms per swap on the host, which is zeroing, stacking
and casting 8.7 MB. The blocking copy added 2.34 ms per swap in
`apply_pending()`.

- Moving `load()` to a worker thread (hotswap_kt) took the gap from 2.94
  points to 0.80. The staging still ran, on the other thread (7.21 ms per
  swap there), but the decode loop no longer waited for it.
- The async copy alone (hotswap_ka) took the gap to 2.36. It cut the copy's
  decode-thread time to 0.49 ms per swap, but not under the predicted 0.3:
  issuing the copies, the stream wait and the event still cost about half a
  millisecond on the host.
- Both together (hotswap_kat) left 0.38 points.

The first two runs carry the largest gaps for both worker-thread arms
(1.20 and 1.56 points for hotswap_kt, 1.45 and 1.37 for hotswap_kat). Over
runs 2 to 9, hotswap_kat's gap is -0.04 to 0.43 points.

**What answers item 7's question.** A server's thread split with the
current blocking copy (hotswap_kt, 6.24%) costs less than the study's
inline swap (hotswap_k, 8.27%), not more.

**The row.** With the lever, a hot swap costs about what mixed rows cost,
and mixed_k itself is 5.49%, so the row stays missed on the mixed cost
alone. Base-model rows through the kernel (idle_k) cost 3.52%, most of
that. The next lever stays as written above: the delta kernel's fixed
cost, then segment batching.

**Clock (unscored).** The kernel arms ran at 1,179 to 1,202 MHz against the
plain model's 1,295, at 63 to 65 W against its 61 W. The swap gaps are
paired within a run against mixed_k, which ran at 1,181 MHz, the same
clock as hotswap_k (1,179). The other three swap arms ran faster than
mixed_k: hotswap_kt at 1,193 MHz, hotswap_ka at 1,202 and hotswap_kat at
1,194, 1.0% to 1.8% above it. That is about the size of hotswap_kt's
0.80-point and hotswap_kat's 0.38-point gaps, so if throughput follows the
clock even in part, those two gaps are understated.

**What did not change.** `async_copy` stays off by default. Serving it is
the separate change the rule names: item 3 held, so that change is now in
order, and it must keep pinned allocation out of a graph capture.
