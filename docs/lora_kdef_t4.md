# The delta kernel as the graphed LoRA default, on a T4: the prediction

Written on 2026-12-16, before the session, and pushed before it starts.
Text above the first dated addendum is never edited after the push; a test
holds it to its pushed bytes.

## What changed, and what this session measures

The first graphed session ([lora_graphs_t4.md](lora_graphs_t4.md)) found
the two-matmul path costing 27.0% under CUDA graphs against 5.5% for the
delta kernel, and base-model rows paying 23.4% on the two-matmul path.
This branch makes the kernel the default once the graphed engine captures
(`LoRABank.make_static`, unless the kernel was chosen by argument or by
`NANOSERVE_LORA_KERNEL`), and adds `idle_k` to `bench.lora_study`: every
row on the base model, through the kernel. That session also ran at the
T4's power cap, with the kernel arms at a lower SM clock than the plain
model. This one records the clock per arm and says below how a difference
is scored.

## The session

One Kaggle T4 session (`scripts/kaggle_lora_kdef.py`) at the commit that
adds this file, in this order:

1. setup: clone at the pinned commit, `uv sync`; the tree must be clean.
2. tests: on CUDA, `tests/test_lora_graphs.py`, `tests/test_lora_study.py`,
   `tests/test_lora_delta.py` and `tests/test_lora.py`. If any fails, the
   session stops.
3. graphs: `bench.lora_study --device cuda --graphs --kernel-ab --batch 32
--runs 5` with `Qwen/Qwen2.5-1.5B-Instruct`, 50 rank-16 adapters on
   q/k/v/o, the seven conditions (base, idle, mixed, hotswap, idle_k,
   mixed_k, hotswap_k) in rotation, and the kernel config of the earlier
   sessions (`block_k 256, block_n 256, n_split 0, num_warps 4`). Each
   timed run records the GPU's SM clock, power and throttle reasons
   (`nvidia-smi`, every 0.5 s).

Planned about 0.3 GPU-hours, cap 1.0, logged in the GPU ledger.

## The prediction

Costs are the study's `cost_vs_base`: one minus a condition's mean tokens/s
over the plain model's, in the same study. A condition's clock is the mean
of its runs' mean SM clocks.

| item | prediction                                                                                                                                                                                                      |
| ---- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1    | the session runs as written: setup at the pinned commit with a clean tree, the CUDA tests pass, the study returns rc 0 and writes `"valid": true` (every condition replayed a graph on every timed decode step) |
| 2    | base-model rows through the kernel (idle_k): 3% to 8%                                                                                                                                                           |
| 3    | every row on a different adapter, through the kernel (mixed_k): 4% to 8%                                                                                                                                        |
| 4    | hot-swapping through the kernel (hotswap_k): 6% to 11%                                                                                                                                                          |
| 5    | base-model rows on the two matmuls (idle): at least 15%                                                                                                                                                         |
| 6    | each kernel arm's clock is below the plain model's                                                                                                                                                              |
| 7    | the row: missed                                                                                                                                                                                                 |

## The rule for the row

- **met**: item 1 holds and the mixed_k and hotswap_k costs are both under
  5.0%;
- **missed**: item 1 holds and either is 5.0% or more;
- **not called**: item 1 fails.

## How a clock difference is scored

The row and items 2 to 5 are scored on tokens/s as measured: the card ran
each arm at the clock its power cap allowed, and that is the throughput a
server gets. Beside each cost the outcome reports, unscored, each arm's
clock and mean power, and a clock-adjusted cost: one minus the arm's
tokens/s per MHz over the plain model's. If the adjusted costs of mixed_k
and hotswap_k are both under 5% while the measured ones are not, the
outcome says so in those words, and the row stays missed.

A session that fails in setup or in a step for a reason in the host, not in
the code (no GPU, a quota stop, a network failure), may be rerun once at
the same commit; a dated addendum says so before the rerun's results are
read.

## 2026-12-17: the outcome

The session ran once, on a Kaggle T4, at `841eac0`, the commit that added
this file (pushed 00:45:32Z; the kernel was pushed after it, and its first
`nvidia-smi` line reads 00:45:44). Setup at the pinned commit with a clean tree, 78 CUDA tests
passed, the study rc 0 and valid, 418 s in all. Files are in
[session](../results/lora_kdef_t4/session/), scored into
[summary.json](../results/lora_kdef_t4/summary.json).

| item | prediction | result | hit |
| --- | --- | --- | --- |
| 1 | the run as written | yes; every timed decode step replayed a graph (635 of 635 in each condition) | yes |
| 2 | idle_k: 3% to 8% | 4.3% | yes |
| 3 | mixed_k: 4% to 8% | 6.5% | yes |
| 4 | hotswap_k: 6% to 11% | 9.0% | yes |
| 5 | idle: at least 15% | 23.7% | yes |
| 6 | each kernel arm's clock below the plain model's | 1,082, 1,045 and 1,054 MHz against 1,176 | yes |
| 7 | the row missed | missed | yes |

Seven of seven.

**The row is missed: 1.5 points over 5% with every row on a different
adapter, 4.0 points over while hot-swapping.** On the graphed engine, 50
adapters with every row on a different one cost 6.5% through the delta
kernel (992.5 tokens/s, 967.0 to 1,024.4, against 1,062.0, 1,025.1 to
1,128.9, for the plain model), and 9.0% while hot-swapping (966.6). The
earlier session measured 5.5% and 8.7%; the plain model ran 7.4% slower
here than there (1,147.0), on a card running about 150 MHz slower
(1,176 against 1,322 MHz for the plain model).

With the kernel the graphed default, rows on the base model cost 4.3%
(1,016.3 tokens/s, 995.2 to 1,055.4), its runs overlapping the plain
model's range, against 23.7% on the two matmuls (810.5). The two-matmul path costs
27.7% with every row on a different adapter and 29.1% while hot-swapping;
the kernel is 25.4%, 29.3% and 28.4% faster than it in the three
conditions.

The clock, as the prediction says it is scored: every arm ran at the T4's
power cap (`sw_power_cap`, the only throttle reason seen, in 78% to 100% of
each run's clock samples; a mean of 60 to 66 W per run), and the kernel
arms ran at a lower mean clock (1,045 to 1,082 MHz) than the plain model
(1,176) and the two-matmul arms (1,156 to 1,206). Adjusted for clock (one
minus tokens/s per MHz over the plain model's), the adjusted costs of
mixed_k and hotswap_k are both under 5% while the measured ones are not:
-5.2% and -1.5%, and -4.0% for idle_k. The row stays missed. A cost below zero means the
adjustment over-corrects, so it bounds nothing: it does not say how much of
the measured cost the lower clock explains. As I read it, not measured,
tokens/s here does not fall in proportion to the SM clock: within each
condition, across its five runs, the slope of log tokens/s against log
clock is 0.31 to 1.03 (0.46 for the plain model, 0.62 for mixed_k), but
each condition's first run is both its fastest and its highest-clocked, so
the slope mixes the clock with the warm-up. Nor need the lower clock be a
separate cause: every arm sat at the same power cap, so the kernel arms may
draw more power per cycle and clock lower for it, and then the clock gap is
part of the kernel's cost on this card. That is not measured either.

Reported, not predicted:

- The card warmed from 63 C to 81 C over the first two rounds and every
  condition's first run was its fastest; each condition's first two runs
  fall in those two rounds, so the warm-up falls on all of them alike.
- Hot-swapping replaces one adapter every 8 steps, 15 swaps a run.
- GPU time: 418 s of kernel log, about 0.12 GPU-hours of the Kaggle week,
  logged in the ledger.
