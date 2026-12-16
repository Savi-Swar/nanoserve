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

## 2026-12-16: the outcome

Kaggle kernel `saviturswarup1/nanoserve-lora-graphs` version 1, pushed at
about 21:15Z after this file's commit `87ab77b` was on GitHub: setup at
that commit with a clean tree, a Tesla T4, 67 CUDA tests passed with none
skipped, both studies rc 0, 537 s in all. Files are in
[session](../results/lora_graphs_t4/session/), scored into
[summary.json](../results/lora_graphs_t4/summary.json).

| item | prediction | result | hit |
| --- | --- | --- | --- |
| 1 | the run as written | yes; every timed decode step replayed a graph (635 of 635 in each condition) | yes |
| 2 | graphed plain model 900 to 2,000 tokens/s, above eager | 1,147.0, against 564.0 eager | yes |
| 3 | mixed_k: 5% to 15% | 5.5% | yes |
| 4 | hotswap_k: 5% to 18% | 8.7% | yes |
| 5 | mixed: 8% to 25%, more than mixed_k | 27.0% | no |
| 6 | idle: at least 4% | 23.4% | yes |
| 7 | the row missed | missed | yes |

Six of seven.

**The row is missed: half a point over 5% with every row on a different
adapter, 3.7 points over while hot-swapping.** On the graphed engine, 50 adapters with
every row on a different one cost 5.5% through the delta kernel (1,083.7
tokens/s, 1,075.4 to 1,101.5, against 1,147.0, 1,120.7 to 1,189.9, for
the plain model), and 8.7% while hot-swapping (1,047.4). Eager, in the
same session, they cost 19.5% and 20.9% through the kernel and 20.1% and
24.4% through the two matmuls, against a plain model at 564.0: close to
the earlier session's 20.0%, 21.4%, 19.4% and 24.3%. With adapters, the
graphed engine serves 1.92 times what the eager engine serves without
them.

Item 5 missed: the two-matmul path under graphs costs 27.0% (837.1
tokens/s), above the band's 25%; it was more than the kernel's, as
predicted. Under graphs it gathers every row's adapter weights on every
step, which the eager path cached; the kernel reads the bank by slot and is
29.5% faster here (28.4% hot-swapping). Eager, the two are within noise
with every row on a different adapter (0.7%); while hot-swapping the
kernel is 4.5% faster there, outside noise (446.1, 443.5 to 449.7,
against 426.7, 423.2 to 430.2).

Reported, not predicted:

- Idle costs 23.4% on the graphed engine: the recorded step runs the
  adapter math for every row, base rows on the zero adapter, and idle ran
  the two-matmul path. The session has no idle condition through the
  kernel.
- The graphed study ran at the T4's power cap: `sw_power_cap` in 67% to
  89% of each run's clock samples, at a mean of 59 to 70 W per run. The kernel arms ran at a
  lower clock (mean 1,218 to 1,290 MHz per run) than the plain model
  (1,270 to 1,391); the costs above are as the card ran, that lower clock
  included. The two-matmul arms ran at about the plain model's clock or
  above (1,268 to 1,452 MHz per run), so the gap can only have raised the
  kernel arms' costs, not theirs. The eager study ran at 1,536 to 1,577 MHz.
- Hot-swapping replaces one adapter every 8 steps, 15 swaps a run.
- GPU time: 537 s of kernel log, about 0.15 GPU-hours of the Kaggle week,
  logged in the ledger.
