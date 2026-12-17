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
