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
