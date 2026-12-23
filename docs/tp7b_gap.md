# Where nanoserve's two-GPU step loses to vLLM at 7B

## The gap

On Kaggle's two T4s with Qwen2.5-7B-Instruct at concurrency 32
([tp7b_vllm.md](tp7b_vllm.md#the-outcome-2026-12-23)), nanoserve's mean
TPOT p50 was 60.24 ms against vLLM's 53.67 ms, a gap of about 6.5 ms a step.
Both ran tensor parallel over the two GPUs, with the same KV pool and no
prefix cache.

This row first locates the gap with one profiling session, then tries to
close it in one scored session. The scored session's prediction is written
and pushed before it runs, and Verifier 2 clears it before dispatch. If the
profile shows a gap that can't be fixed cheaply (for example NCCL on PCIe
T4s), the profile is the outcome and the second session's hours are
returned.

## The profiling session (exploratory, unscored)

`scripts/kaggle_tp7b_profile.py` runs it on two T4s. Nothing from it is a
README result.

**What the code already shows.** Under tensor parallel the engine does not
overlap steps: `PagedBatchState.can_overlap` is false whenever the state has
a tensor-parallel control channel. So each step waits for its tokens on the
host before the next is issued. Before every step, rank 0 also broadcasts
the previous tokens to rank 1 as a pickled object over gloo
(`TPControl.send`). The profile measures what both cost.

What it measures:

- **`bench.tp_stepprof`:** the served engine's batch state on two ranks
  (`CompiledGraphPagedEngine`, batch 32, 576 blocks, 128 tokens, the
  compiled CUDA-graphed step with the captured prefill and the tensor-core
  attention kernel), driven without the HTTP server or the engine loop.
  - **Pass 0:** warm-up.
  - **Pass 1:** each decode step's wall time on both ranks, and rank 0's
    control send.
  - **Pass 2:** torch.profiler on both ranks over decode steps 40 to 59.
    Per step it records:
    - **compute:** GEMM, attention and the compiled small ops;
    - **all-reduce:** the NCCL kernels inside the graph;
    - **sampling:** the argmax;
    - **busy:** the union of all the step's kernels, against the step's
      wall time;
    - **host overhead:** wall minus busy, the GPU idle inside the step.
      It holds the control channel, the token upload and readback, launches,
      and waiting for the other rank.
  - **Window check:** every step's timestamps are kept, and the result
    records whether the profiled window lies inside the pass's decode
    phase.
- **`bench.nccl_ar`:** all-reduce latency at the step's shapes ([1, 8 or
  32] × 3584 fp16).
  - It times them one at a time, and 56 to a CUDA graph as the step runs
    them.
  - It runs once per NCCL setting: the default, `NCCL_PROTO=LL`,
    `NCCL_PROTO=Simple` and `NCCL_P2P_DISABLE=1`.
  - It shows how much of the step the all-reduces take, and whether an
    environment setting cuts it.
  - `nvidia-smi topo -m` and `nvidia-smi topo -p2p r` record how the two
    GPUs are linked.
- **The served loop** (`NANOSERVE_LOOP_PROF` on `bench.compare`,
  nanoserve's arm alone, as PR 108 served it): per loop pass at batch 32,
  the time in admission, eviction, the step and token delivery.
  - Delivery is the per-row streaming callbacks, which the missing overlap
    leaves on the step's critical path.
  - Its totals cover the whole server run, warm-up included; the batch-32
    rows are the decode passes.

Every part writes its raw JSON, and the bundle is rewritten after each part.
The session's cap is 0.8 session hours (2×T4), twice a pessimistic 0.4. The
row's total cap is 2.0.
