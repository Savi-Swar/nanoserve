# The tensor-core attention kernel on the T4 shared-prefix row

Reopening the roadmap's 1.15x-vLLM target (README, "Against vLLM, the
target is not met") with one change that has not been measured on a T4.

## Why

- **The best cell is 1.11x.** On the T4 shared-prefix row (Qwen2.5-1.5B-
  Instruct, concurrency 32, both servers caching prefixes), nanoserve with
  the fused per-head attention launch served 1217.9 and 1221.4 tok/s
  against vLLM's 1098.4 and 1100.7 in the two orders
  (`results/repro_t4_fused/headline_fused_*.md`). Its decode step (TPOT
  p50) was 24.4 ms against vLLM's 27.3 to 27.5. Its first token came later:
  210 and 212 ms against 146 and 153.
- **What 1.15x needs.** Against vLLM's ~1100 tok/s, 1.15x is ~1265. With
  128 tokens a request, a request takes about TTFT + 127 steps, so the
  step has to fall by about 0.55 ms if the first token does not move.
- **The candidate.** `NANOSERVE_FUSED_ATTN=3` serves the GQA-grouped
  attention kernel on tensor cores: fp16 dots with fp32 accumulation,
  32-token tiles, 4 warps (`server/kernels/fused_rope_attention.py`). One
  program runs a KV head's whole query group, so a K/V tile is read once,
  not once per query head. The 1.5B model has 12 query heads over 2 KV
  heads, a group of 6.
- **What it did elsewhere.** On an L4 at the 7B shape it took 0.434 of the
  per-head kernel's time or less in every cell (docs/l4_attn_sweep.md), and
  it is the kernel behind the 7B one-L4 row's 1.01x. On the L4, sharing a
  320-token prefix took only 23.9% off the per-head kernel at context 396
  (docs/l4_7b_gap.md): the per-head kernel gains little from shared blocks.
- **What is new here.** The T4 serves the per-head kernel by default
  (`engine_default`). The fp32 grouped kernel (`=2`) lost on the T4 at
  batch 8. The tensor-core kernel has run on T4s only inside a tensor-
  parallel development check (`scripts/kaggle_tp_graph.py`, `graph_f3`):
  it compiles on sm75, but it has never been timed or served against vLLM
  here.

## The session

One Kaggle T4, `scripts/kaggle_tc_t4.py`, pinned to the commit Verifier 2
clears. It runs `scripts/repro_t4.py` with the parts, in order:

- `setup`: the checkout, uv sync, vLLM 0.34.0 in its own venv.
- `cuda`: `tests/test_fused_rope_attention.py` on the GPU (a skip fails
  the part).
- `attn_correct`: every sweep variant, the tensor-core ones included,
  against the torch reference and the unfused path, plus graph replay.
- `attn_sweep`: the attention block alone at the 1.5B shape, contexts 80
  and 396, batch 8 and 32, rows unshared and sharing a 320-token prefix,
  split 1, 2 and 4. The served kernels are `fused_s1` (per-head) and
  `tc_L32_w4_s1` (tensor-core): the graph engine pins split 1.
- `stepprof`: the compiled engine's decode step at batch 8 and 32,
  contexts 80 and 396, with `NANOSERVE_FUSED_ATTN` 1, then 3.
- `headline_tcab`: the shared-prefix comparison, concurrency 8 and 32, 3
  runs, with three servers in one session: vLLM, `nanoserve_prefix` (the
  engine's defaults, which on one T4 serve the per-head kernel) and
  `nanoserve_prefix_tc` (the same with `NANOSERVE_FUSED_ATTN=3` on that
  server only). vLLM first, then the reverse order.

The scorer is `bench/tc_t4_summary.py`, pushed with this prediction and
frozen with it.

## The prediction (frozen with bench/tc_t4_summary.py)

"Ranges apart" means every run of one arm is above every run of the other.
"Each order" means in both the vLLM-first and the nanoserve-first
comparison.

1. **Correct:** the `cuda` part passes and `attn_correct` passes every
   case and every graph replay.
2. **The kernel alone:** at context 396, batch 32, rows sharing the
   320-token prefix, the tensor-core kernel takes 0.25 to 0.70 of the
   per-head kernel's time, ranges apart. The T4's per-head kernel runs on
   its fp32 units (8.1 TFLOPS against the L4's 30) and its tensor cores
   are about half the L4's, so the L4's ratio is a guide, not a bound.
3. **The step:** the compiled engine's decode step at batch 32, context
   396, falls by 0.8 to 5.0 ms with the tensor-core kernel, ranges apart.
4. **Served, against the per-head kernel:** at concurrency 32 the
   tensor-core server's tok/s is 1.02 to 1.15 times the per-head server's,
   ranges apart, in each order.
5. **Served, against vLLM:** at concurrency 32 the tensor-core server's
   tok/s is 1.13 to 1.30 times vLLM's, in each order.
6. **The target:** at concurrency 32 the tensor-core server serves at
   least 1.15 times vLLM's tok/s, ranges apart, in each order. Predicted to
   hold.
7. **The baseline reproduces:** the per-head server serves 1.05 to 1.17
   times vLLM's tok/s at concurrency 32, in each order.
8. **Concurrency 8:** the tensor-core server serves 0.97 to 1.08 times
   vLLM's tok/s, in each order.
9. **Text agreement:** the kernel is not bit-exact against the per-head
   one. At concurrency 32, at least 8 of the 32 prompts have one text
   across every run of both nanoserve servers, in each order. (The
   per-head server and vLLM agreed on 14 and 17 in the 1.11x session.)
10. **The session ran as planned:** the pinned commit, a clean tree, both
    installs, and both comparisons complete. Every server ran 3 runs at
    each concurrency, with every request generating 128 tokens and no
    errors, in the order above.

**Verdict:**

- **"void":** item 1 or item 10 fails.
- **"met":** otherwise, if item 6 holds.
- **"missed":** otherwise.

Every item is reported with the verdict. If the verdict is "met", the
README gets a new dated row beside the 1.11x one, which stays as measured,
and the "target is not met" paragraph gets a dated update. If "missed",
the README records that with the measured attention share of the step.

## Budget

- **Expected:** about 1.5 h on one T4:
  - setup about 15 min (vLLM's wheels);
  - `cuda`, `attn_correct`, `attn_sweep` and two step profiles about
    15 min;
  - two comparisons of three servers about 30 min each.
- **Caps:** the kernel stops itself at 2.5 h. repro_t4's own part caps are
  1,800 s for setup, 900 for `cuda`, 1,200 per profile and 2,400 per
  comparison.
- **Ledger:** logged before the push, from nanoserve's share of the Kaggle
  week.

## Limits

- **One session, one host.** The T4's 70 W power cap moves both servers'
  clocks. Both orders run in one session, and the per-head arm is measured
  beside the tensor-core one.
- **The workload is the existing shared-prefix one.** It is not chosen for
  this kernel; the 1.11x row was measured on it.
- **Not bit-exact.** The tensor-core kernel rounds the probabilities and V
  to fp16 before its dots. Item 9 reports how often the text matches; the
  token-exactness tests cover the per-head kernel only.

## Addendum (2026-12-25, before the pin): vLLM at its best on this workload

The bands and items above are unchanged. Control asked that the vLLM arm be
vLLM at its best on the shared-prefix workload: automatic prefix caching on,
and any cascade or shared-prefix option vLLM supports on a T4. Checked
against vLLM 0.34.0's source at its release tag:

- **Prefix caching is on.** `bench.compare` starts vLLM with its default,
  automatic prefix caching on; `--no-enable-prefix-caching` is passed only
  for the separate cache-off arms, which this session does not run.
- **No cascade attention exists to turn on.** In 0.34.0 the model config's
  `disable_cascade_attn` is marked deprecated with no effect, because
  cascade attention has been removed (`vllm/config/model.py`).
- **The T4's attention backend.** vLLM's FlashAttention backend requires
  compute capability 8.0 or higher (`flash_attn.py`,
  `supports_compute_capability`), and the T4 is 7.5. So vLLM serves a T4
  with a backend that supports every capability, such as TRITON_ATTN. The
  outcome reports the backend vLLM's own log names.

So the vLLM arm here runs prefix caching, the only shared-prefix mechanism
vLLM 0.34.0 offers on a T4.

