# The LoRA delta kernel's fixed cost, on a T4: the prediction

Written on 2026-12-18, before the session, and pushed before it starts.
Text above the first dated addendum is never edited after the push; a test
holds it to its pushed bytes.

## What this session measures

The roadmap row is 50 LoRA adapters hot-swapped at under 5% throughput
cost. The last session ([lora_swap_t4.md](lora_swap_t4.md)) measured, on
the graphed engine at batch 32 against the plain model's 1,118.9 tokens/s:

| arm                                                | cost  |
| -------------------------------------------------- | ----- |
| idle_k (the kernel path, every row on slot 0)      | 3.52% |
| mixed_k (every row on a different adapter)         | 5.49% |
| hotswap_kat (swapping, load thread and async copy) | 5.86% |

So most of the cost is the delta kernel itself, not the swaps. This branch
adds two changes to it, both off by default:

- **The all-base skip** (`LoRABank.skip_idle`). Under CUDA graphs the
  captured step always runs its recorded kernels, so today a batch with no
  adapter row still runs every delta and adds zero. With the skip, the
  graphed state records each bucket a second time without any adapter math
  and replays that recording while every row is on slot 0. It can only
  change idle; a mixed batch never replays it.
- **q, k and v's deltas in one launch** (`LoRABank.set_qkv_fused`,
  `lora_qkv_delta_`). The three projections read the same input. The fused
  kernel runs one program per row and projection (q can also be split into
  column slabs), so a layer makes two delta launches instead of four, and
  each launch has three times the programs. The attention layer calls q, k
  and v through `decode_gemm`'s merged attention forward with the three
  base GEMMs as before. Outputs equal the per-projection kernel's bit for
  bit at the same block_k and warps.

## The profile (before this prediction)

One Kaggle T4 session at this branch's `ae8479f`
(`scripts/kaggle_lora_qkv_profile.py`, files in
`results/lora_qkv_profile_t4/session/`) timed a whole decode step's delta
launches for Qwen2.5-1.5B (28 layers, a 50-adapter rank-16 bank packed as
the bank packs it), captured in one CUDA graph and replayed, ten repeats in
the order per-projection, fused, fused, per-projection:

| batch 32 | per projection (served config) | fused (best config) | saved   |
| -------- | ------------------------------ | ------------------- | ------- |
| mixed    | 1.48 ms                        | 1.32 ms             | 0.16 ms |
| idle     | 1.09 ms                        | 0.72 ms             | 0.38 ms |

The fused config the profile picked is block_k 512, block_n 256, one
program for all of q, 4 warps. The served per-projection config is block_k 256. Part of the fused gain may be the larger block_k, not the fusion; the
session compares the two as they would be served.

What this says before the session:

- The base step is about 28.6 ms (batch 32 / 1,118.9 tokens/s). idle's 1.09
  ms of deltas is about 3.8% of a step, near idle_k's measured 3.52%. So
  idle_k's cost is the kernel, and the skip should take idle to about the
  plain model.
- On mixed rows the fusion saves 0.16 ms a step, about 0.56% of one. Most
  of mixed's delta time is reading 32 different adapters' weights from
  memory, which the fusion does not change. So mixed_k's 5.49% should fall
  to about 4.9%, and hotswap_kat's 5.86% to about 5.3%.
- On that estimate the row stays missed: hot-swapping stays above 5%.

The first attempt at this profile (`v1`, at `490a2bc`) stopped at its CUDA
tests. One test compared the fused kernel at block_k 512 with the
per-projection kernel at block_k 256 bit for bit. The two sum their chunks
in different orders, so the last bit can differ. The test now compares at
the same config.

## The session

One Kaggle T4 session (`scripts/kaggle_lora_qkv.py`) at the commit that
adds this file, in this order:

1. setup: clone at the pinned commit, `uv sync`; the tree must be clean.
2. tests: on CUDA, `tests/test_lora_qkv.py`, `tests/test_lora_graphs.py`,
   `tests/test_lora_study.py`, `tests/test_lora_delta.py`,
   `tests/test_lora.py` and `tests/test_lora_async_copy.py`. If any fails,
   the session stops.
3. graphs: `bench.lora_study --device cuda --graphs --kernel-ab --swap-ab
--fixed-ab --batch 32 --runs 14` with `Qwen/Qwen2.5-1.5B-Instruct` and 50
   rank-16 adapters on q/k/v/o. The fourteen conditions (base, idle,
   mixed, hotswap, idle_k, mixed_k, hotswap_k, hotswap_kt, hotswap_ka,
   hotswap_kat, idle_ks, mixed_kq, hotswap_kq, hotswap_katq) run in
   rotation, so over 14 runs each takes every position once. The delta
   kernel config is the earlier sessions'
   (`block_k 256, block_n 256, n_split 0, num_warps 4`). The fused config
   is the profile's (`block_k 512, block_n 256, q_split 0, num_warps 4`).
   Each timed run records the SM clock and power every 0.5 s, over the
   whole window and over its timed part alone.

Planned about 0.5 GPU-hours, cap 1.0, logged in the GPU ledger.

## The prediction

A cost is the study's `cost_vs_base`: one minus a condition's mean
tokens/s over the plain model's. A paired gain of arm X over arm Y is the
mean over the 14 runs of 100 x (X's tokens/s / Y's tokens/s in the same
run - 1), in points. A per-MHz paired gain is the same with each run's
tokens/s divided by that run's mean SM clock over its timed part. An arm's
timed clock is the mean over its runs of that clock.

| item | prediction                                                                                                                                                                                                                                                                                                                                                                                                                               |
| ---- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1    | the session runs as written: setup at the pinned commit with a clean tree, the CUDA tests pass, the study returns rc 0 and writes `"valid": true` (so every idle_ks step replays the all-base recording and no other arm replays one), the three fused arms launch the fused kernel and never its fallback, every hot-swap arm's timed run makes 15 swaps and records 15 loads, and every timed run has a clock sample in its timed part |
| 2    | the skip, under idle only: idle_ks's cost is -1.0% to 1.0%, and its paired gain over idle_k is 2.0 to 5.5 points and positive in all 14 runs                                                                                                                                                                                                                                                                                             |
| 3    | the fusion, under mixed: mixed_kq's paired gain over mixed_k is 0.2 to 1.5 points and positive in at least 10 of the 14 runs                                                                                                                                                                                                                                                                                                             |
| 4    | mixed_kq's cost: 3.8% to 6.0% (point estimate 4.9%)                                                                                                                                                                                                                                                                                                                                                                                      |
| 5    | the fusion, under hot swap: hotswap_katq's paired gain over hotswap_kat is 0.0 to 1.5 points, and its cost is 4.0% to 6.6% (point estimate 5.3%)                                                                                                                                                                                                                                                                                         |
| 6    | the clock control: idle_ks's timed clock is within 25 MHz of base's; mixed_kq's timed clock is within 30 MHz of mixed_k's, and mixed_kq's per-MHz paired gain over mixed_k is at least 0.1 points                                                                                                                                                                                                                                        |
| 7    | the row: missed                                                                                                                                                                                                                                                                                                                                                                                                                          |

## How the clock is controlled

The T4 runs at its power cap through this study, and the last sessions
found the kernel arms at a lower SM clock than the plain model
([lora_clock.md](lora_clock.md)). A pinned clock would settle how much of a
gain is the clock. The profile session asked for one: `nvidia-smi -lgc`
is refused on Kaggle ("does not have permission to change clocks"). So the
control is item 6, in two forms:

- **The skip, clock-matched against base.** idle_ks's all-base recording
  holds the same kernels as the plain model's graphs. If it runs at the
  plain model's clock and cost, the skip's gain over idle_k is the kernel
  work removed, at the clock that work cost. If its clock sits apart from
  base's, the cost comparison is not like for like, and item 6 fails.
- **The fusion, at matched clocks, and per MHz.** The fusion reads the same
  bytes with fewer launches, so its power and clock should stay near
  mixed_k's. If they do, a per-MHz gain at least near the raw one says the
  gain is not the fused arm running faster.
  [lora_clock.md](lora_clock.md) found that dividing by the clock
  over-corrects, so the per-MHz gain is bounded only from below.

Clocks are read over each run's timed part alone. The study used to read
them over the whole window, graph capture included. Beside each cost the
outcome also reports, unscored, each arm's power.

## The rule for the row

- **met**: item 1 holds and the mixed_kq and hotswap_katq costs are both
  under 5.0%;
- **missed**: item 1 holds and either is 5.0% or more;
- **not called**: item 1 fails.

mixed_kq and hotswap_katq decide the row because a server with both levers
on would run them: every row on its adapter, and swapping with the load
thread and the async copy. The skip does not enter the row, which is about
batches with adapters. Both flags stay off by default in this change.
Turning them on in the served engine is a separate change, made only if
items 2 and 3 hold.

A session that fails in setup or in a step for a reason in the host, not in
the code (no GPU, a quota stop, a network failure), may be rerun once at the
same commit; a dated addendum says so before the rerun's results are read.

## If the row stays missed: the next lever

After the fusion, a step's delta time on mixed rows is mostly reading each
row's adapter weights from memory (fused mixed 1.32 ms against fused idle
0.72 ms). Two levers are left: o_proj's launch, which is still one per
layer, and fewer bytes per row, from rank or from rows that share an adapter
(segment batching). Neither is measured here.

## 2026-12-18: the outcome

The session ran once, as written: Kaggle version 1 at 1d95c7c, with a clean
tree. It was pushed at 14:42Z, after the prediction (14:41:25Z). It ran on a
Tesla T4 and passed 156 CUDA tests. The study returned rc 0 with
`"valid": true`, and the session used 0.35 GPU-hours. The files are in
[results/lora_qkv_t4/session](../results/lora_qkv_t4/session), and the
scorer's output is
[results/lora_qkv_t4/summary.json](../results/lora_qkv_t4/summary.json).
**Six of seven items hit. The row is missed, as predicted. The clock
control (item 6) missed.**

| item | result | hit |
| ---- | ------ | --- |
| 1    | as written; every idle_ks step replayed the all-base recording, no other arm replayed one, the three fused arms launched only the fused kernel, and every swapping arm's timed run made 15 swaps and recorded 15 loads | yes |
| 2    | idle_ks's cost 0.42%; its paired gain over idle_k 3.27 points, positive in all 14 runs | yes |
| 3    | mixed_kq's paired gain over mixed_k 0.23 points, positive in 11 of 14 runs | yes |
| 4    | mixed_kq's cost 5.47% | yes |
| 5    | hotswap_katq's paired gain over hotswap_kat 0.48 points; its cost 5.74% | yes |
| 6    | idle_ks's timed clock 58.6 MHz below base's (predicted within 25); mixed_kq's 10.9 MHz below mixed_k's; mixed_kq's per-MHz gain 1.32 points | no |
| 7    | missed: mixed_kq 5.47% and hotswap_katq 5.74%, both 5.0% or more | yes |

**The skip.** It does what it was built for. With every row on the base
model, the graphed engine cost 0.42% against the plain model, down from
idle_k's 3.56% in the same session. Over runs 1 to 13, idle_ks's per-run
gap to base is -0.41% to 2.49%. Its largest gap is run 0 (4.41%), the
warm start described below. The skip changes nothing for a batch with an
adapter row.

**The fusion.** It saves less than the profile's estimate. mixed_kq gained
0.23 points over mixed_k (estimate 0.56), and hotswap_katq gained 0.48 over
hotswap_kat. The per-run gains are noisy. Runs 0 to 2 are mixed_kq's three
negative runs (-2.25, -0.78 and -0.98 points). Over runs 3 to 13 the gain is
0.26 to 1.16 points.

**Why item 6 missed, and what it says.** idle_ks ran below base's clock in
every run (by 8 to 219 MHz, 58.6 on average), at 67.5 W against base's
65.4 W. It still came within 0.42% of base's throughput. So the clock
worked against the skip's gain, not for it: the gain is not the clock.
Item 6 predicted the clocks would match, and they did not. Why idle_ks
drew more power than base, when its recording holds the same kernels, was
not measured. The fusion's side of the control held. mixed_kq ran 10.9 MHz
below mixed_k, and its gain per MHz (1.32 points) is larger than its raw
gain.

**Clocks across sessions.** These clocks are each run's timed part. That
is 6 to 9 samples at 0.5 s, all at the power cap. The earlier sessions'
figures (1,295 MHz for the plain model) were over the whole window, which
includes capture and warm-up. Over the window, this session's plain model
ran at 1,242 MHz. Over its timed part it ran at 1,020. The two measures are
not comparable with each other.

**Run 0.** In run 0 the plain model ran first, at 1,179 tokens/s, 9% above
its 14-run mean of 1,081.5. Over runs 1 to 13 it ran within 1.1% of that
mean. A warm start like this raises every cost a little, since each cost
is against base's mean. Leaving run 0 out (unscored), mixed_kq costs
5.10% and hotswap_katq 5.31%. Both are still above 5.0%.

**The row.** It stays missed. With both levers, rows on different adapters
cost 5.47% and hot-swapping costs 5.74%. The base in this session was
1,081.5 tokens/s, against 1,118.9 in the last one. In the same session,
mixed_k cost 5.67% and hotswap_kat 6.18%, each above the last session's
figures. Both flags stay off by default. Item 2 and item 3 held, so
serving them is in order as a separate change. The skip is the one worth
serving, since it brings base-only batches to the plain model's speed. The
fusion's 0.2 to 0.5 points is small next to the remaining cost. The next
lever stays as written above: fewer bytes per row (segment batching, or a
lower rank) and o_proj's launch.
