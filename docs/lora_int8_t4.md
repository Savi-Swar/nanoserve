# 50 LoRA adapters with int8 weights, on a T4: the prediction

Written on 2026-12-22, before the session, and pushed before it starts. The
text above the first dated addendum is never edited after the push; a test
holds it to its pushed bytes.

## Why this session

The roadmap row is 50 LoRA adapters hot-swapped at under 5% throughput cost.
It was closed as missed on a T4 at rank 16
([lora_qkv_t4.md](lora_qkv_t4.md)): 5.5% with every row on a different
adapter and 5.7% while hot-swapping. The reason was measured. With every row
on its own adapter, a decode step reads 279 MB of adapter weights, and the
delta launches already read them near the card's plain read rate. The
README's limits named the ways to reopen it: fewer bytes per row (a lower
rank or quantized adapter weights), rows that share adapters, or a GPU with
more bandwidth.

This branch takes quantized adapter weights, which keeps the workload: the
same 50 rank-16 adapters on q/k/v/o, held in the bank as int8.

- **The format** (`server/kernels/lora_delta.py`, `quantize_int8`). A is
  [R, K] and B is [N, R]. Each gets one fp32 scale per rank component: A's
  over its K inputs, B's over its N outputs. Both scales are indexed by the
  rank component r, so the delta kernel folds them into the rank-16 vector t
  (t_r *= a_scale[r] * b_scale[r]) and reads one byte per weight instead of
  two. A mixed step at batch 32 reads 139.9 MB instead of 278.9 MB; a slot
  is 4.37 MB instead of 8.72 MB.
- **The bank** (`LoRABank(quant="int8")`, served with
  `serve.py --lora-quant int8`, off by default). Adapters are quantized as
  they are staged, so a hot swap copies half the bytes. The eager gather
  (prefill) dequantizes. The fused q/k/v delta refuses an int8 bank: it is
  off by default, and its gain did not hold in both run orders.
- **Exactness.** It is lossy against the fp16 adapter. On the tiny CPU
  model, an int8 row's greedy tokens equal the base model's with the
  dequantized adapter merged into its weights (`tests/test_lora_int8.py`).
  So the only difference is the rounding of the weights; item 6 measures
  what that rounding costs in output.

## The profile (before this prediction)

Two Kaggle T4 sessions ran `scripts/kaggle_lora_int8_profile.py`; their
files are in `results/lora_int8_profile_t4/`. The first, at `2a09da5`, timed
the int8 kernel at the served config and found num_warps 8 faster than the
served 4. Its quality part failed: the quality run read the bank's slots
before the first loads' async copies had landed (KeyError 'a0'). That was
fixed by draining each bank after loading it, in the quality run and in the
study, and is held by two tests that fake in-flight copies on CPU.

The second, at `72c4b62` (`session_v2`), passed 217 CUDA tests. It then
tuned both banks over the same 36 configs (block_k 128 to 512, block_n 128
or 256, n_split 0 or 512, 4 to 16 warps); none failed, and both banks were
fastest at block_k 256, block_n 256, n_split 0, 16 warps. Then it timed one
decode step's delta launches for Qwen2.5-1.5B (28 layers, q/k/v/o, one
launch each, a 50-adapter rank-16 bank packed as the bank packs it). The
step was captured in one CUDA graph and replayed, ten repeats per arm. Mean
ms per step at batch 32:

| rows  | fp16 served | fp16 tuned | int8 served | int8 tuned |
| ----- | ----------- | ---------- | ----------- | ---------- |
| mixed | 1.482 ms    | 1.407 ms   | 1.275 ms    | 1.049 ms   |
| idle  | 1.091 ms    | 0.859 ms   | 1.125 ms    | 0.883 ms   |

With every row on its own adapter, int8 tuned takes 0.745x of fp16 tuned
(0.741 to 0.755 over the ten repeats): 0.358 ms less per step. Tuning fp16
alone saves 0.075 ms. With all rows on slot 0 (idle) int8 is slower (1.028x):
the scales cost more than the halved bytes save when the bytes are few. That
case does not decide the row, and the served all-base skip launches nothing
there.

The quality part ran the quality measure on the study's 50 adapters
(`bench.lora_study --quality`: same seeds, rank 16, std 0.02,
teacher-forced over 256 tokens, fp16 bank against int8 bank). int8's top-1
token agreed with fp16's at 0.999 pooled, at least 0.984 for every adapter.
Its KL from fp16 was 2.5e-05, against 0.070 for the adapter's own KL from the
plain model. So the rounding moves about 0.04% as much as the adapter does.

## From the profile to the costs

The last scored session ([lora_qkv_t4.md](lora_qkv_t4.md),
`results/lora_qkv_t4/session/`) measured the unfused fp16 arms at the served
config against the plain model's 1,081.5 tokens/s:

| arm                                | cost  |
| ---------------------------------- | ----- |
| mixed_k (every row on its adapter) | 5.67% |
| hotswap_kat (hot-swapping, served) | 6.18% |

The base step is about 29.59 ms (batch 32 / 1,081.5 tokens/s); mixed_k's is
31.37 ms and hotswap_kat's 31.54 ms. Take the profile's savings into the
step whole: 0.075 ms for tuning, then 0.358 ms for int8. That gives mixed_k
at the tuned config 5.45% and mixed_k8 4.35% (point estimate 4.4%), a paired
gain of 1.16 points. It gives hotswap_kat at the tuned config 5.95% and
hotswap_kat8 4.87% (point estimate 4.9%), a gain of 1.15 points before any
saving from copying half the bytes on a swap. Both are under 5.0%; the
hot-swap arm by about 0.1 point. That is inside one session's spread, so the
row is close to a coin flip, decided by the hot-swap arm.

The bands allow for the savings not carrying over whole. The profile times
the delta launches alone, and in the served step they share the card with
the rest of the layer.

## The session

One Kaggle T4 session (`scripts/kaggle_lora_int8.py`) at the commit that
adds this file, in this order:

1. setup: clone at the pinned commit, `uv sync`; the tree must be clean.
2. tests: on CUDA, `tests/test_lora_int8.py`,
   `tests/test_lora_int8_study.py`, `tests/test_lora_int8_quality.py`,
   `tests/test_lora_graphs.py`, `tests/test_lora_study.py`,
   `tests/test_lora_delta.py`, `tests/test_lora.py` and
   `tests/test_lora_async_copy.py`. If any fails, the session stops.
3. graphs: `bench.lora_study --device cuda --graphs --kernel-ab --swap-ab
--fixed-ab --int8-ab --only mixed_k,hotswap_kat,idle_ks,mixed_k8,hotswap_kat8
--batch 32 --runs 18` with `Qwen/Qwen2.5-1.5B-Instruct` and 50 rank-16
   adapters on q/k/v/o. The six conditions (base, mixed_k, hotswap_kat,
   idle_ks, mixed_k8, hotswap_kat8) run in rotation, so over 18 runs each
   takes every position three times. Each int8 arm runs before its fp16 arm
   in 9 runs and after it in 9. The fp16 arms are the served path (kernel,
   load thread, async copy, unfused); idle_ks is the all-base skip, reported
   unscored. Both banks run the tuned config (block_k 256, block_n 256,
   n_split 0, num_warps 16), so a gain is int8's alone, and mixed_k and
   hotswap_kat show (unscored) what the tuning does on its own. Each timed
   run records the SM clock and power over its timed part.
4. quality: `bench.lora_study --quality --device cuda`, as in the profile.

About 0.4 GPU-hours; the parts' caps (12 + 50 + 10 minutes) and setup
bound it at about 1.3. It is logged in the GPU ledger before the push.

## The prediction

A cost is the study's `cost_vs_base`: one minus a condition's mean tokens/s
over the plain model's. The paired gain of int8 arm X over fp16 arm Y is,
per run, 100 x (X's tokens/s / Y's tokens/s in the same run - 1), in points.
Its mean is taken over the 18 runs, and in each order over the 9 runs where
X ran first and the 9 where Y did.

| item | prediction                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| ---- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1    | the session runs as written: setup at the pinned commit with a clean tree, the CUDA tests pass, the study returns rc 0 and writes `"valid": true` with the args and kernel config above, the int8 arms launch only the int8 kernel and no other arm launches it, every hot-swap arm's timed run makes 15 swaps and records 15 loads, every condition's tokens are the same in every run, every timed run has a clock sample in its timed part, and the quality run returns rc 0 for all 50 adapters with the profile's arguments |
| 2    | mixed_k8's paired gain over mixed_k is 0.6 to 1.8 points, in the mean and in each order                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| 3    | hotswap_kat8's paired gain over hotswap_kat is 0.5 to 2.2 points, in the mean and in each order                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| 4    | mixed_k8's cost: 3.4% to 5.2% (point estimate 4.4%)                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| 5    | hotswap_kat8's cost: 4.0% to 5.8% (point estimate 4.9%)                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| 6    | quality: int8's top-1 agreement with fp16 is at least 0.995 pooled and at least 0.97 for every adapter, and int8's KL from fp16 is at most 0.2% of the adapter's own KL from the plain model                                                                                                                                                                                                                                                                                                                                     |
| 7    | at least 20 of mixed_k8's 32 rows decode the same 128 tokens as mixed_k's                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| 8    | the row: met                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |

## The rule for the row

- **met**: item 1 holds, item 6 holds, and the mixed_k8 and hotswap_kat8
  costs are both under 5.0%;
- **missed**: item 1 holds, and either cost is 5.0% or more, or item 6
  fails;
- **not called**: item 1 fails.

mixed_k8 and hotswap_kat8 decide the row because a server with int8
adapters would run them: every row on its own adapter, and swapping with the
load thread and the async copy (the served defaults). A met row is stated
with its terms: int8 adapter weights at the tuned kernel config, at the
quality item 6 measures. The fp16 bank and the served config stay the
defaults either way; serving int8 is `--lora-quant int8`.

A session that fails in setup or in a step for a reason in the host, not in
the code (no GPU, a quota stop, a network failure), may be rerun once at the
same commit. A dated addendum says so before the rerun's results are read.

## 2026-12-22: the outcome

The session ran at `e475cb6` on one Kaggle T4, as written: setup clean, 173
CUDA tests passed, and the study and quality runs returned rc 0
(`results/lora_int8_t4/session/`). It is scored twice, and the row is not
met under either.

**Primary score: the bands registered first.** The session's scorer was
first pushed at `39a5f50` (19:08:25Z on 2026-12-22), before any GPU run for
this row, with bands for the 4-warp kernel config. That is the
pre-registration. Its scorer, run unchanged on this session, hits 2 of 8
items and does not call the row: its item 1 requires the registered 4-warp
config, and the session ran 16 warps
(`results/lora_int8_t4/summary_registered_39a5f50.json`). With only that
config check set aside, its bands give 3 of 8 (items 1, 6 and 7). Items 4
and 5 miss under them: mixed_k8 cost 5.11% against a band of 2.0% to 4.5%,
hotswap_kat8 5.51% against 2.3% to 4.9%.

**Secondary score: bands moved after profile v2.** This doc's bands, pushed
with it at `e475cb6`, give 5 of 8 and call the row **missed**, against a
prediction of met (`results/lora_int8_t4/summary.json`, scored by
`bench/lora_int8_t4_summary.py` as it stands).

| item | registered band (`39a5f50`) | moved band (`e475cb6`) | measured | registered | moved |
| ---- | --------------------------- | ---------------------- | -------- | ---------- | ----- |
| 1 | runs as written, 4-warp config | runs as written, 16-warp config | ran as written at 16 warps | no | yes |
| 2 | mixed gain 1.0 to 3.5 points, in each order | 0.6 to 1.8 points, in each order | 0.05 points; 0.29 with int8 first, -0.18 with fp16 first | no | no |
| 3 | hot-swap gain 0.8 to 3.8 points, in each order | 0.5 to 2.2 points, in each order | 0.25 points; 0.43 with int8 first, 0.06 with fp16 first | no | no |
| 4 | mixed_k8's cost 2.0% to 4.5% | 3.4% to 5.2% | 5.11% | no | yes |
| 5 | hotswap_kat8's cost 2.3% to 4.9% | 4.0% to 5.8% | 5.51% | no | yes |
| 6 | top-1 at least 0.99 pooled, 0.97 per adapter; KL at most 1% of the adapter's | 0.995, 0.97; 0.2% | 0.999 pooled, 0.984 at least; 0.04% | yes | yes |
| 7 | at least 24 of 32 rows identical to mixed_k's | at least 20 | 24 | yes | yes |
| 8 | the row: met | the row: met | not called; missed | no | no |

**What happened between the two band sets.** The first set was pushed in
the scorer at `39a5f50` at 19:08:25Z; the prediction doc did not exist yet.
Profile v1, pinned to `2a09da5`, started at 19:16:51Z; its quality step
failed (rc 1, a KeyError: the bank was read before its async copies
landed), so it showed no quality figures. Profile v2, pinned to `72c4b62`,
started at 19:45:04Z and ran both the kernel profile and the quality step;
neither profile measured item 7's token agreement. After profile v2, the kernel
config (4 warps to 16) and every band except the 0.97 per-adapter top-1
floor and the 5% target were changed, and the changed set was pushed with this doc at `e475cb6` at 20:00:54Z, before the scored
session. The moved bands were set after seeing a GPU result, so they are
not a pre-registration.

**A second departure, from the comparison that closed the row.** The
scored arms ran the tuned kernel config (16 warps) on both banks, against
the unfused fp16 path. They were not compared with the closing session's
fused q/k/v arms, which have no int8 version, or with the served 4-warp
config. Neither departure changes the call: the row needed both costs under
5.0%, and neither was.

**int8 did not speed up the served step.** In the profile, int8's delta
launches took 0.745x of fp16's at the same config, 0.358 ms less per step.
In the session the paired gains were 0.05 points with every row on its own
adapter and 0.25 while hot-swapping, against the 1.16 and 1.15 the profile
implied. They were not steady from run to run: the per-run gains spread
from -2.52 to 1.39 points and from -2.92 to 2.56. The mixed gain changed
sign between run orders. Items 4 and 5 hit under the moved bands only
because those bands were wide, and miss under the registered ones; the costs, 5.11% and 5.51%, are where fp16 sits too (below).

Why the profile's saving did not reach the step was not measured. The
profile times the delta launches alone, replayed in a graph on an otherwise
idle card, and it did not record the clock. In the session the plain model
and the four fp16 and int8 arms ran their timed parts at 906 to 914 MHz,
drawing 65 to 66 W of the card's 70 W. One candidate,
untested here: at that clock the int8 kernel's extra work per weight
(convert and scale) costs about what its halved reads save. A profile that
records the clock, inside a full decode step, would test it.

**Unscored.** With both banks at the tuned config, fp16 cost 5.14% with
every row on its own adapter and 5.73% while hot-swapping. That is not a
measure of the tuning: this session's plain model ran at 1,033.7 tokens/s
with a 906 MHz timed clock, the last session's at 1,081.5, and this session
had no arm at the served config. The all-base skip cost 0.19%. An int8
hot-swap run spent 296 ms on the load thread for its 15 loads, against
113 ms for fp16, because adapters are quantized as they are staged; that
time is off the decode step. With every row on its own adapter, 24 of 32
rows decoded the same 128 tokens under int8 as under fp16, the earliest
difference at token 14.

**What stays.** The roadmap row stays closed as missed. That is not at
odds with the primary call, "not called": the registered scorer could not
call the row because the session ran a different kernel config, and the
session met neither band set's row rule. The int8 bank stays as a
memory option, off by default (`serve.py --lora-quant int8`): it halves a
slot, 4.37 MB against 8.72 MB, so the same memory holds twice the
adapters, at 0.999 top-1 agreement with fp16. It makes no speed claim. The served kernel config stays at 4 warps; this
session gives no reason to change it. Reopening the row needs rows that
share adapters, a lower rank, or a GPU with more memory bandwidth.
