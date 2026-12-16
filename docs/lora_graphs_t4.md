# Multi-LoRA under CUDA graphs on a T4: the prediction

Written on 2026-12-16, before the session, and pushed before it starts.
Text above the first dated addendum is never edited after the push; a test
holds it to its pushed bytes.

## The row

The roadmap asks for 50 LoRA adapters, hot-swapped, at under 5% throughput
cost. On a T4 with `Qwen/Qwen2.5-1.5B-Instruct`, 50 rank-16 adapters on
q/k/v/o and a batch of 32 with every row on a different adapter, the eager
engine pays 19.4% (two batched matmuls per adapted projection) or 20.0%
(the delta kernel), and 24.3% or 21.4% while hot-swapping
([study](../results/lora_study_t4_kernel_ab.json)). The eager step issues
112 adapter launches from Python, so the README's next step was LoRA under
CUDA graphs. The branch this session runs adds that: a capturable adapter
path, `paged_fused_graph` serving adapters, and `bench.lora_study --graphs`,
where every condition, the plain model included, runs on the graphed state.

## The session

One Kaggle T4 session (`scripts/kaggle_lora_graphs.py`) at the commit that
adds this file, in this order:

1. setup: clone at the pinned commit, `uv sync`; the tree must be clean.
2. tests: on CUDA, `tests/test_lora_graphs.py`, `tests/test_lora_study.py`,
   `tests/test_lora_delta.py` and `tests/test_lora.py`. If any fails, the
   session stops: nothing after it would mean anything.
3. graphs: `bench.lora_study --device cuda --graphs --kernel-ab --batch 32
--runs 5`, the six conditions (base, idle, mixed, hotswap, mixed_k,
   hotswap_k) in rotation, the kernel config the earlier session picked
   (`block_k 256, block_n 256, n_split 0, num_warps 4`).
4. eager: the same study without `--graphs`, three runs per condition, as
   this host's reference. Reported, not predicted, except in item 2.

Planned about 0.5 GPU-hours, cap 1.0, logged in the GPU ledger.

## The prediction

Costs are the study's `cost_vs_base`: one minus a condition's mean tokens/s
over the plain model's, in the same study.

| item | prediction                                                                                                                                                                                                                  |
| ---- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1    | the session runs as written: setup at the pinned commit with a clean tree, the CUDA tests pass, both studies return rc 0, and in every condition of the graphed study at least 95% of the timed decode steps replay a graph |
| 2    | the plain model on the graphed state: 900 to 2,000 tokens/s, and above the eager study's plain model                                                                                                                        |
| 3    | every row on a different adapter, through the kernel (mixed_k): 5% to 15%                                                                                                                                                   |
| 4    | hot-swapping through the kernel (hotswap_k): 5% to 18%                                                                                                                                                                      |
| 5    | every row on a different adapter, two matmuls (mixed): 8% to 25%, and more than mixed_k                                                                                                                                     |
| 6    | adapters installed, every row on the base model (idle): at least 4%; under graphs the adapter math runs for every row, so this is no longer free                                                                            |
| 7    | the row: missed                                                                                                                                                                                                             |

Why these bands: the kernel's calls, timed as replayed graphs, come to
1.80 ms a step against 3.03 ms for the matmuls
([microbench](../results/lora_delta_bench_t4.json)), and a graphed 1.5B
step at a batch of 32 on a T4 should take somewhere near 15 to 30 ms, so
the kernel's share lands near 6% to 12%. The matmul arm also gathers each
row's adapter weights every step, which the eager engine cached.

## The rule for the row

- **met**: item 1 holds and the mixed_k and hotswap_k costs are both under
  5.0%;
- **missed**: item 1 holds and either is 5.0% or more;
- **not called**: item 1 fails.

The kernel arms decide the row because the kernel is the path built for
graphs; the matmul arms are reported beside them.

A session that fails in setup or in a step for a reason in the host, not in
the code (no GPU, a quota stop, a network failure), may be rerun once at
the same commit; a dated addendum says so before the rerun's results are
read.
