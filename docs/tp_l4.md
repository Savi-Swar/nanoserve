# Tensor parallel at 7B on two L4s: the prediction

## Why

The roadmap's row is "2-GPU 8B serving at 1.7x single-GPU throughput". The
only measurement so far is `Qwen/Qwen2.5-3B-Instruct` on two Kaggle T4s,
where two GPUs were slower than one: 0.74x and 0.79x at concurrency 8 and 32
([results/compare_t4_tp.md](../results/compare_t4_tp.md)). At 3B on a T4 a
decode step is bound by launches, not memory bandwidth, so halving the
weights per GPU saved less than the two all-reduces per layer cost. That
run did not test the size the row names.

**From this session on, the row is measured on two L4s, not the earlier T4
setup.** A 7B or 8B model in fp16 (about 15 to 16 GB) does not fit one 16 GB
T4 with room for a KV cache, so a one-GPU baseline at that size cannot run
on the T4s. An L4 has 24 GB: `Qwen/Qwen2.5-7B-Instruct` (15.2 GB) fits one
L4 with a usable KV cache, so one GPU and two can be measured on the same
hardware in one session. Qwen2.5 has no 8B; 7B is the nearest size, and
this doc calls the result at 7B. nanoserve's int8 weights run on CPU and MPS
only, and the tensor-parallel path turns quantization off, so a quantized
8B is not an option.

## The run

`scripts/l4_tp.py` at its pin `a409f2c1e4b9` on Modal, one container with two
L4s, 8 CPU cores and 40 GB of memory (`gpu="L4:2"`), on free credits with the
workspace's $0 spend limit. The `tp_l4` part of `scripts/repro_t4.py`:

1. `nvidia-smi -L` and `nvidia-smi topo -m`: the two GPUs and how they are
   joined.
2. `bench.stepprof` of the eager `paged_fused` engine on one GPU at batch 8
   and 32 (context 80 and 396): its decode step and the CPU time per step.
3. `bench.tp_check`: the same 16 chat prompts, greedy, 128 tokens, through
   the engine on one GPU and split across two, 3 timed runs each, token for
   token.
4. Short prompts at concurrency 8 and 32, 3 runs per cell: `nanoserve` on
   one GPU against `nanoserve_tp` on two, both `paged_fused`, in one session
   per order (one GPU first, then two first).
5. The compiled engine with the tensor-core kernel (`paged_fused_graph_compiled`,
   `NANOSERVE_FUSED_ATTN=3`) on one GPU, same workload: the engine's best
   single-GPU configuration.

The tensor-parallel path serves `paged_fused` with no CUDA graphs, and a
tensor-parallel runner keeps the fused attention launch off, so steps 2 to 4
set `NANOSERVE_FUSED_ATTN=0` on both arms: the one-GPU arm runs what the
two-GPU arm runs. Step 5 is the fair single-GPU figure for the row.

**Cost.** Two L4s at $0.74/h each, 8 cores and 40 GB come to about $2.2/h of
credit. The session should take about 70 minutes: **about $2.5**. The TP work
is capped at $5 of free credit in total (this session plus any rerun); the
ledger records the actual.

## Prediction

Two GPUs halve the weights each GPU streams per step, but every layer adds
two all-reduces over PCIe, each rank launches every kernel itself, and rank
0 sends the step to rank 1 over the control channel. At 7B on an L4 a step
should be closer to bandwidth-bound than at 3B on a T4 (28 layers, not 36,
and 15 GB to read), so two GPUs should now help, but by much less than 2x.

| item | prediction                                                                                                                                 |
| ---- | ------------------------------------------------------------------------------------------------------------------------------------------ |
| 1    | the run as written: the pinned commit, a clean tree, every rc 0, two L4s, every cell with 3 runs, no errors and all 128 tokens per request |
| 2    | the TP check is clean: both ranks exit 0, the control channel sees no mismatch, fp16 on both paths, and no row diverges at its first token |
| 3    | the TP check's speedup (two GPUs over one, batch 16): 1.00 to 1.45                                                                         |
| 4    | serving, two GPUs over one on the same engine, tokens/s at concurrency 8: 0.95 to 1.40, in each order                                      |
| 5    | the same at concurrency 32: 1.00 to 1.45, in each order                                                                                    |
| 6    | two GPUs over the compiled engine on one GPU at concurrency 32: 0.85 to 1.30, in each order                                                |
| 7    | the 1.7x row is missed                                                                                                                     |

The bands are wide because nothing at 7B with the eager engine has been
measured: the estimate takes a one-GPU step of about 58 ms (the compiled
engine's at batch 8 on an L4, `results/l4_tc_serve/stepprof_f3.json`), a
two-GPU step of 29 ms of weight reads plus 10 to 25 ms of launches,
all-reduces and control, and does not know how much of the eager engine's
CPU time hides under the GPU's.

## The row

Void if item 1 or 2 fails. One rerun is allowed for a host failure (a server
that never started, a GPU missing), inside the $5 cap. Otherwise the row is
**met** if at concurrency 32, in each order, the two-GPU tokens/s is at
least 1.70 times the best single-GPU tokens/s of the session (the higher of
that order's one-GPU arm and the compiled engine), and **missed** if not.
The README states it either way, at 7B on two L4s.

## Limits

- 7B, not 8B; two L4s on a Modal host, joined however `nvidia-smi topo -m`
  says (PCIe expected, no NVLink).
- The GPU sampler reads GPU 0 only, so the two-GPU arm's clocks are rank 0's.
- The tensor-parallel path has no CUDA graphs and no fused attention launch;
  this measures that path, not a graphed tensor-parallel engine.
- One session per order, 3 runs per cell: no second host.
