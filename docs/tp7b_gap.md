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

## The profile (2026-12-23, exploratory, unscored)

The session ran at commit `f6e5862` on Kaggle's two T4s: torch 2.15.0+cu132,
NCCL 2.30.7. It took 12.4 minutes, about 0.21 session hours (2×T4). Every
part passed, and its files are in
[results/tp7b_gap/profile/](../results/tp7b_gap/profile/). None of this is a
README result.

**The link.** `nvidia-smi topo -m` shows the two GPUs joined through the
CPU's PCIe host bridge (PHB), with peer-to-peer reads reported OK.

**The step** (`bench.tp_stepprof`). On rank 0, the median clean decode step
at batch 32 was 56.82 ms (mean 59.28, over 126 steps). The control send
took a median 0.78 ms of it. Rank 1's median step was 55.83 ms. Over
the profiled window (decode steps 40 to 59, inside the decode phase on both
ranks), the GPU time per step by kind was:

| kind | rank 0 (ms) | rank 1 (ms) |
|---|---|---|
| GEMM (cuBLAS) | 42.93 | 41.34 |
| all-reduce (56 NCCL kernels) | 7.52 | 9.01 |
| attention | 4.21 | 2.92 |
| compiled small ops (Triton) | 0.61 | 0.48 |
| sampling (argmax) | 0.08 | 0.07 |

**A flaw in the profiler.** Its busy, idle and "other" figures are wrong
for this session. The step's `record_function` also shows on the GPU
timeline, as an annotation spanning the step's kernels. The profiler counted
it as a kernel: 56.86 ms per step on rank 0, which fills almost all of the
56.92 ms it filed as "other", and it made busy time equal the step. The
kinds above are kernels and are unaffected. Without the annotation, rank 0's
kernels sum to about 55.5 ms per step against a mean window step of
58.47 ms. `split_events` now leaves the annotation out, and a test pins
that.

**The GEMMs are about 177 GB/s of weight reads.** A rank reads 6.53 GB
of layer weights per step (its half of every projection, unmerged) plus the
whole LM head: 152,064 × 3,584 fp16 values, 1.09 GB, because the head is
replicated on both ranks. That is 7.62 GB in 42.93 ms. At the same rate the
head alone is about 6 ms of every step, on each rank. vLLM splits the head
by vocabulary across the two GPUs. Its 7.16 GiB of weights per GPU (PR
108's server logs) fits that: half of the 15.2 GB checkpoint is 7.1 GiB,
while half the layers with a whole head and embedding would be 8.1 GiB.

**The all-reduce** (`bench.nccl_ar`).
- **In the bench:** a [32, 3584] fp16 all-reduce (229 KB) took 98.7 µs
  inside a CUDA graph of 56, and 91.9 µs one at a time. 56 of them come to
  5.5 ms.
- **In the step:** 7.52 ms on rank 0. The rest is the ranks waiting on each
  other.
- **NCCL settings:** none helped. `NCCL_PROTO=LL` gave 138.4 µs,
  `NCCL_PROTO=Simple` 99.5 and `NCCL_P2P_DISABLE=1` 97.9.
- **vLLM:** PR 108's server logs show vLLM choosing its own custom
  all-reduce first (backends CUSTOM, then PYNCCL). This session did not
  measure it.

**The served loop** (`NANOSERVE_LOOP_PROF`, nanoserve alone at concurrency
32, 524 and 531 tok/s). Over 762 loop passes at batch 32, a pass took
61.36 ms:
- the step: 57.74 ms;
- admission: 2.41 ms, which holds the prefill of the requests that replace
  finished ones;
- token delivery: 1.20 ms.

### What the profile says about the 6.57 ms gap

PR 108's session had nanoserve's mean TPOT p50 6.57 ms above vLLM's (60.24
against 53.67 ms).
- **The replicated LM head** is the largest piece found that vLLM does
  differently. It is cheap to fix: split the head by vocabulary, as vLLM
  does. That saves about half of its 6 ms, less the cost of gathering the
  logits.
- **Not fixed in this row:**
  - **the all-reduce:** vLLM's custom kernel is a larger change, and its
    gain on these GPUs is not measured;
  - **unmerged projections:** merging gained 1.4% at 1.5B and batch 32
    (README);
  - **the loop's host work:** the step does not overlap under tensor
    parallel, and delivery and the control send sit on its critical path.

## The fix: the LM head split by vocabulary

`server/tensor_parallel.py` now replaces the head with `VocabParallelHead`
under tensor parallel. Each rank holds half the head's rows and computes
half the logits. An all-gather (NCCL, recorded in the CUDA graphs like the
all-reduces) joins them in rank order, so every rank holds the full,
identical logits and sampling is unchanged. A tied head gets its own copy
of its rows, and the embedding keeps the full table.

`NANOSERVE_TP_VOCAB_HEAD=0` keeps the head replicated, as before.

**Tests:**
- Two-rank CPU runs match the unsharded model with the head split and with
  it replicated.
- The two halves join to the full head's logits, an odd vocabulary
  included.
- Reversing the gather's rank order fails three of the four two-rank cases
  (a hand mutant; the replicated case cannot see it).

**The cost of the gather.** At batch 32 it moves 4.9 MB from each rank
over the PCIe link. It is not measured yet; the estimate is 0.5 to 1 ms.

## The prediction (frozen before the scored session)

Written on 2026-12-23, before `scripts/kaggle_tp7b_gap.py` runs.
`bench/tp7b_gap_summary.py` scores it.

### The session

**Rounds:** the same four as PR 108's scored session
([tp7b_vllm.md](tp7b_vllm.md#the-prediction-frozen-before-the-scored-session)),
unchanged:
- the arms, nanoserve's engine defaults on two GPUs against vLLM 0.34.0 on
  two GPUs with the same 576-block pool and no prefix cache;
- the order: nanoserve first in rounds 1 and 3, vLLM first in rounds 2
  and 4;
- per round, 64 warm-up requests at concurrency 32, then 3 timed runs of
  64 requests of 128 tokens;
- the validity rules and the correctness gate;
- the target, 0.90.

The scorer imports PR 108's round scoring. The only change on nanoserve's
side is the split head, now the default.

**The step A/B:** after the rounds, two `bench.tp_stepprof` runs on the
same host, first with the head replicated (`NANOSERVE_TP_VOCAB_HEAD=0`),
then split. The split head runs second, on GPUs as warm or warmer. A run
counts when:
- both ranks finish with no sampling mismatch;
- the window lies inside decode on both ranks;
- both ranks hold the head form that run asks for.

### What is measured

- **R_k, the gate and the verdict:** as in PR 108.
  - **Hit:** the gate passes and every R_k is at least 0.90.
  - **Miss:** the gate fails in a round, or every R_k is below 0.90.
  - **Straddles the target:** anything else, which is not a hit.
- **The TPOT gap:** per round, nanoserve's mean TPOT p50 over its 3 runs
  minus vLLM's; the item reads the mean over the four rounds. PR 108's was
  6.57 ms.
- **From the step A/B:**
  - **step saved:** rank 0's median clean step, replicated minus split;
  - **GEMM saved:** rank 0's GEMM time per window step, replicated minus
    split;
  - **gather:** the all-gather's time per window step with the head split.

### The prediction

The split head closes about a third of the gap, which leaves the row
straddling the target.

| # | item | band |
|---|---|---|
| 1 | the verdict | straddles the target |
| 2 | median R_k over the four rounds | 0.89 to 0.94 |
| 3 | mean R_k of the nanoserve-first rounds, and of the vLLM-first rounds | each 0.88 to 0.95 |
| 4 | the correctness gate | passes in every round |
| 5 | the mean TPOT gap over the four rounds | 2.5 to 5.5 ms |
| 6 | nanoserve's mean TPOT p50 | above vLLM's in every round |
| 7 | step saved | 1.0 to 3.0 ms |
| 8 | GEMM saved, and the gather | 2.0 to 3.5 ms, and 0.2 to 1.2 ms |

**Where the bands come from:**
- **Item 8:** half of the head's estimated 6 ms (3.1 ms at 177 GB/s) for
  the GEMM, and the gather estimate above, both widened.
- **Item 7:** the GEMM saving less the gather.
- **Item 5:** PR 108's 6.57 ms less about 1.9 ms, widened by its rounds'
  spread (4.50 to 7.72 ms).
- **Items 2 and 3:** PR 108's median 0.883, raised by the step saving (about
  3% at a 60 ms TPOT), widened by its rounds' spread (0.872 to 0.923).
- **Item 1:** with the median near 0.91 and rounds that spread by 0.05, the
  lowest round likely falls below 0.90.

### Budget and reruns

- **Session cap:** `SESSION_S` is 1.6 session hours (2×T4), twice a
  pessimistic 0.8. PR 108's scored session took 0.55; the two step runs add
  about 4 minutes each (the profile's step part took 4.2).
- **Part caps:** 8 minutes for the tests, 18 per round, 10 per step run.
- **Row total:** with the profile's 0.21, the row stays within its 2.0
  session hours (2×T4).
- **Reruns:** PR 108's rerun clause, unchanged. Host failures only: Kaggle
  never starts the kernel, setup fails for the host, the host has fewer than
  two GPUs, or Kaggle ends the session early with no error from this code.
  Then there is one rerun at the same commit, logged in the ledger.

## Addendum (2026-12-23, before the scored session)

Verifier 2's pre-dispatch review of commit `80f91ad` found two items that
had to change before dispatch, and several smaller points. The text above
is unchanged. Where it and this addendum differ, this addendum holds.

**1. The session now checks which head the rounds served.** At `80f91ad`
nothing did: setup only printed the switch, and the scorer read the head
only in the step runs.
- **The log line:** after sharding, every rank prints
  `nanoserve tp rank R/N: lm_head <class> <shape>` (`HEAD_LOG` in
  `server/tensor_parallel.py`). Each round's nanoserve server log records
  it.
- **The scorer:** it calls the session only when, in every round's log,
  ranks 0 and 1 each show `VocabParallelHead` and nothing else, and setup
  reports the switch on.
- **Otherwise:** the verdict is "not called", which is not a miss. It is a
  failure of this code, so the rerun clause does not cover it.
- **A local check:** `serve.py --tp 2` on CPU with Qwen2.5-0.5B-Instruct
  printed both ranks' lines in one log (75,968 rows each, its tied head
  split), and answered "The capital of France is" with " Paris."

**2. The step A/B runs in both orders.**
- **The runs:** three of them, replicated, split, replicated.
- **Items 7 and 8:** they read the saving against the mean of the two
  replicated runs. The saving must also be above zero against each one,
  so it holds in both orders. The bands are unchanged.
- **A split run counts** only when it shows all-gather kernels. Without
  them, the kernel kinds are not what item 8 reads.
- **A step run that does not count** fails items 7 and 8; the other items
  stand.
- **Budget:** `SESSION_S` is now 1.76 session hours (2×T4), twice a
  pessimistic 0.88 (the 0.8 above plus one more step run of about
  4.2 minutes, rounded up). The third run's cap is 10 minutes. With the
  profile's 0.21, the row comes to at most 1.97 of its 2.0 session hours
  (2×T4).

**3. Smaller points.**
- **The switch:** `NANOSERVE_TP_VOCAB_HEAD` is now parsed explicitly. Unset
  or empty means on; 1, true, on and yes mean on; 0, false, off and no mean
  off. Any other value is refused.
- **"The rest is the ranks waiting on each other"** (the all-reduce
  paragraph) is inferred, not measured. The step's all-reduces took 2.0 ms
  more than the bench's 56 in a graph, and this session did not measure
  where that went.
- **"Made busy time equal the step"** was loose. The annotation was
  56.86 ms per step against a mean step of 58.47 ms, so busy time came out
  within 1.6 ms of the step, not equal to it.
- **Item 5's "less about 1.9 ms"** was not derived in the text. It is item
  8's 3.1 ms of GEMM less a gather of up to 1 ms, rounded down. At PR 108's
  6.57 ms, the band of 2.5 to 5.5 ms holds for any saving from 1.07 to
  4.07 ms.
- **The head's time:** the code's docstring said about 5.6 ms. It now says
  about 6 ms, as this doc does (6.15 ms by the arithmetic above).
- **A risk to item 4, not a band change:** the split head changes the
  head's GEMM shapes, so the low bits of the logits can differ from PR
  108's runs. The gate needs 24 of 32 identical texts; PR 108 had 27 to 28.
- **`tests_ok`** is recorded but does not gate the verdict, as in PR 108.

## Second addendum (2026-12-23, before the scored session)

Verifier 2's review of commit `a45a7047` found one false sentence above.

**"The row comes to at most 1.97 of its 2.0 session hours"** is not a
bound. `cap()` clips each part to what is left of `SESSION_S`, but some
time runs after it:
- **Each remaining part** still takes about a second to start and be
  stopped, then the GPU clear, the log copy and the bundle rewrite: about
  a minute over all the parts.
- **Kaggle's own time** adds about 8 seconds around the script. PR 108's
  scored session ran 1,957.7 s of script inside 1,964.7 s of kernel time.

So the worst case is about 6,400 s, 1.78 session hours (2×T4). With the
profile's 0.21 (745.7 s of kernel time), the row comes to about 1.99 of its
2.0 in that worst case. It reaches it only if the session runs to its cap.
`SESSION_S` stays at 1.76 session hours, twice the pessimistic 0.88.

**What off, on, off controls.** Reading the split run against a
replicated run on either side cancels a drift that is linear in time,
such as the GPUs warming steadily. It does not cancel a drift that is not
linear, nor the noise of a single run per arm.

**Correction (2026-12-23, before the scored session).** In the second
addendum, "745.7 s of kernel time" should read "745.7 s of script,
752.0 s of kernel time". 745.7 s is the profile's ALL DONE stamp; its
kernel log ends at 752.0 s. The row is unchanged: 752.0 s plus the worst
case of about 6,400 s is 7,152 s, about 1.99 session hours (2×T4).

## The outcome (2026-12-23)

The scored session ran at commit `8b4335e`, pushed after Verifier 2's
clear. Kaggle's two T4s ran torch 2.15.0+cu132 and vLLM 0.34.0. Every part
passed, and the tests passed (52). The script took 2,608.8 s and the kernel
2,615.9 s, 0.73 session hours (2×T4). With the profile's 752.0 s, the row
used 0.94 of its 2.0. The files are in
[results/tp7b_gap/session/](../results/tp7b_gap/session/), and
`bench/tp7b_gap_summary.py`, unchanged since the clear, scores them into
[results/tp7b_gap/summary.json](../results/tp7b_gap/summary.json).

**The verdict is a hit.** nanoserve served 0.947, 0.953, 0.956 and
0.952 of vLLM's tok/s in rounds 1 to 4, so every round reaches 0.90:
- the median is 0.953;
- with nanoserve first the mean is 0.951; with vLLM first, 0.953.

**The gate passed in every round.**
- The setup reported the switch on.
- Every round's nanoserve log shows the split head on both ranks.
- 27, 26, 28 and 27 of 32 prompts gave identical texts, against the
  gate's 24.
- 31, 31, 32 and 31 shared their first 64 characters.

**The prediction (straddles the target) held 3 of 8 items.** The gap
closed further than it allowed.

| # | item | band | measured | held |
|---|---|---|---|---|
| 1 | the verdict | straddles the target | hit | no |
| 2 | median R_k | 0.89 to 0.94 | 0.953 | no |
| 3 | each order's mean R_k | each 0.88 to 0.95 | 0.951 and 0.953 | no |
| 4 | the correctness gate | passes in every round | passes | yes |
| 5 | the mean TPOT gap | 2.5 to 5.5 ms | 2.54 ms | yes |
| 6 | nanoserve's TPOT above vLLM's | every round | 2.26 to 2.98 ms above | yes |
| 7 | step saved | 1.0 to 3.0 ms, and above zero against each replicated run | 4.13 ms (6.84 and 1.42) | no |
| 8 | GEMM saved, and the gather | 2.0 to 3.5 ms, and 0.2 to 1.2 ms | 3.36 ms (3.73 and 2.99), and 1.56 ms | no |

**The host is not PR 108's, and that matters here.** In both sessions,
every sampled run on GPU 0 (the only one sampled) hit the software power
cap. But this host's clocks under the cap were much lower, and vLLM's fell
much further than nanoserve's:

| | PR 108's session | this session |
|---|---|---|
| nanoserve's mean SM clock per run | 1,162 to 1,235 MHz (mean 1,209) | 888 to 1,048 MHz (mean 991) |
| vLLM's mean SM clock per run | 1,108 to 1,162 MHz (mean 1,138) | 578 to 728 MHz (mean 653) |
| nanoserve's mean TPOT p50 | 60.24 ms | 57.66 ms |
| vLLM's mean TPOT p50 | 53.67 ms | 55.12 ms |

- **The gap fell from 6.57 to 2.54 ms.** nanoserve's TPOT fell 2.58 ms and
  vLLM's rose 1.45 ms.
- **The cause of vLLM's lower clocks is not measured.** At a power draw
  about the same as nanoserve's (63 to 66 W), vLLM ran at lower clocks.
  That fits kernels that use more power per clock, but this session did not
  measure it.
- **What the session cannot separate:** how much of the ratio's rise from
  PR 108's 0.883 is the split head, and how much is this host's power
  regime. On a host like PR 108's, the same code could land lower.

**The step A/B measures the fix itself, on this host.** Rank 0's median
clean steps were:
- replicated head, 60.74 ms (first run) and 55.32 ms (second run);
- split head, 53.90 ms.

The two replicated runs differ by 5.42 ms, a drift that is not linear in
time; the first ran straight after the rounds. So the step saving is 1.42
to 6.84 ms depending on which replicated run it is read against. That puts
item 7 out of its band.

The kernel times agree better between the two runs:
- **GEMM:** the split head saved 3.73 and 2.99 ms of GEMM per step, mean
  3.36.
- **The gather:** it cost 1.56 ms per step, above the estimate's 1 ms.
- **Net:** about 1.8 ms of GPU time per step, close to the 1.42 ms against
  the second replicated run.

**What this means for the row.** By its frozen rules, the 7B row's 90% of
vLLM is met on two T4s in both orders, with the LM head split by
vocabulary. The caveat goes with it: this host's power regime cut vLLM's
clocks harder than nanoserve's. The fix itself, by the step A/B, is worth
about 1.4 to 1.8 ms of a 55 to 57 ms step.

**Left for later:**
- **The gather:** at 1.56 ms, it is now the split head's own cost. A
  greedy-only local argmax would move 32 × 2 values, not 4.9 MB.
- **The all-reduce and the loop's host work:** both stand as the profile
  found them.

## The clocks (2026-12-23, after the outcome)

Control asked what set vLLM's 653 MHz:
- **The power cap biting on vLLM's own kernels:** a property of the
  workload on a 70 W T4.
- **Thermal or host throttling:** a property of this host.

**What the logs show.** `bench.compare` samples GPU 0 during every timed
run and decodes every throttle reason nvidia-smi reports. This covers the
four sessions on these GPUs: PR 108's rehearsal and scored session, and
this row's profile and scored session.
- **Throttle reasons:** in every sampled run, the only reason active was
  `sw_power_cap`. Not one run showed `hw_slowdown`, `sw_thermal`,
  `hw_thermal` or `hw_power_brake`.
- **Power:** the mean per run was 63.3 to 66.4 W here and 64.8 to 68.6 W in
  PR 108's scored session, against a 70 W limit in both.
- **Temperature:** the maximum per run was 75 to 82 °C here and 74 to
  80 °C in PR 108's session.
- **At session start:** on both hosts GPU 0 idled at 10 to 11 W and 58 to
  59 °C, with the same 70 W limit.
- **Clock ratio:** vLLM's GPU 0 clock over nanoserve's, per round, was 0.92
  to 0.95 in PR 108's session and 0.64 to 0.69 here.

**What that answers.**
- **The cap set the clocks.** In both sessions, for both engines, the clocks
  were what the power cap left. No thermal or other host throttle shows.
- **It bit harder on vLLM.** At about the same power, vLLM ran at lower
  clocks than nanoserve on both hosts. That fits kernels that draw more
  power per clock, but no session measured it.
- **The same watts bought fewer MHz on this host.** vLLM ran at a mean
  1,138 MHz in PR 108's session and 653 here; nanoserve at 1,209 and 991.
  That is a property of the GPU: its leakage and voltage at temperature.
  nvidia-smi did not record those here; this GPU's peaks ran up to 2 °C
  hotter (82 against 80 °C).
- **Not answered:** why this GPU cut vLLM's clocks so much more than
  nanoserve's.

So the mechanism is the workload under a 70 W cap, and how hard it bites
depends on the host. A host like this one favours nanoserve in the ratio.

### How the README states the result

Following Control: "met on this host; vLLM ran at much lower clocks than
nanoserve; the split head alone saves about X ms of GPU time per step on
the same host", without crediting the change from PR 108's 0.883 to the
fix. X is 1.8 ms: the GEMM saving averaged over both replicated runs
(3.36 ms), less the gather (1.56 ms). The step medians are both given,
6.84 and 1.42 ms against the two replicated runs, not only the lower one.

## The replication (pre-registered 2026-12-23, secondary)

Written before `scripts/kaggle_tp7b_gap_rep.py` runs;
`bench/tp7b_gap_rep_summary.py` scores it. Control approved one
confirmation session, labelled secondary. The primary result above stands
whatever it shows, and the README reports both.

### The session

- **The code:** the primary session's engine, compare harness, arms and
  scoring (`server/`, `bench/compare.py`, `bench/tp7b_vllm_summary.py`,
  `bench/tp7b_gap_summary.py`). Only the script and this scorer are new.
- **The kernel:** a new Kaggle kernel, so a fresh host. Setup and the tests
  part are as the primary session's.
- **The rounds:** two of them, nanoserve first then vLLM first, each with
  PR 108's settings: 64 warm-up requests at concurrency 32, then 3 timed
  runs of 64 requests of 128 tokens. No step runs.
- **The logging:**
  - `bench.compare`'s per-run samples of GPU 0, as before;
  - an nvidia-smi sampler on both GPUs, once a second for the whole
    session after the tests start: SM and memory clocks, power,
    temperature, throttle reasons and performance state (`gpu.csv`);
  - each round's start and end stamps, so the scorer reads both GPUs per
    round.

### What counts

- **Replicates:** the session is called, the gate passes in both rounds,
  and both R_k are at least 0.90.
- **Called** means: both rounds valid by PR 108's rules, setup reporting
  the switch on, and the split head served on both ranks in both rounds
  (the primary session's check).
- **Does not replicate:** called, but an R_k is below 0.90 or the gate
  fails.
- **Not called:** anything else. There is no rerun, since a second session
  would pass the row's 2.0 hours.

### The prediction

The hit replicates. Where it lands depends on the host's clocks.

| # | item | band |
|---|---|---|
| 1 | the verdict | replicates |
| 2 | each R_k | 0.88 to 0.97 |
| 3 | the correctness gate | passes in both rounds |
| 4 | each R_k, by that round's clock ratio | 0.89 to 0.93 if the clock ratio is at least 0.90; 0.93 to 0.97 if at most 0.75; 0.89 to 0.97 between |
| 5 | nanoserve's mean TPOT p50 | above vLLM's in both rounds |

The clock ratio is vLLM's mean GPU 0 SM clock over nanoserve's, each the
mean of the round's per-run means.

**Where the bands come from:**
- **A host like this one** (clock ratio 0.64 to 0.69): the primary
  session's 0.947 to 0.956.
- **A host like PR 108's** (0.92 to 0.95): its median of 0.883 before the
  split, raised by the fix's 1.8 ms of a 57 ms step (about 3%) to about
  0.91, widened by PR 108's spread across rounds (±0.025).
- **Item 1** follows from those: on a host like PR 108's, one round may
  fall just below 0.90.

### Budget

- **Session cap:** `SESSION_S` is 0.8 session hours (2×T4), twice a
  pessimistic 0.4. The primary session's setup, tests and first two rounds
  took 21.8 minutes.
- **Worst case:** with the tails (the parts after the cap and Kaggle's own
  seconds), about 2,950 s, 0.82 session hours (2×T4).
- **The row:** with the 0.94 used, at most about 1.76 of its 2.0.

## Corrections before the replication (2026-12-23)

Verifier 2 reviewed the sections above at `4211468`. These corrections
replace the sentences they name. The text above stays as pushed.

**1. "That is a property of the GPU: its leakage and voltage at
temperature"** (in "The clocks") is withdrawn. No session measured a
mechanism, and the power data argue against any host property that
scales both engines alike.
- **On this host,** the two engines drew the same mean power, 64.6 W
  each, with vLLM at 653 MHz and nanoserve at 991.
- **In PR 108's session,** nanoserve drew 67.0 W at 1,209 MHz and vLLM
  66.1 W at 1,138.
- **What fails:** suppose each engine's power follows its own curve of
  clock, the same on both hosts, plus a constant that depends on the host
  (P = S + a·f^p, with a > 0 and any p from 0.5 to 3).
  - Equal power here then needs vLLM's a to be (991/653)^p times
    nanoserve's.
  - With that, vLLM would have drawn more than nanoserve in PR 108's
    session, not 0.8 W less.
  - So no change on the host that scales both engines alike can produce
    the shift in the clock ratio from 0.92–0.95 to 0.64–0.69.
- **What is left:** either power per clock changed for one engine on this
  chip, or the samples mislead. They are GPU 0 only, about every 0.5 s,
  with no memory clock.
- **The replication logs** both GPUs every second, with memory clocks. It
  may tell these apart; nothing recorded so far does.

**2. "The fix itself, by the step A/B, is worth about 1.4 to 1.8 ms of a 55
to 57 ms step"** (in "The outcome") is withdrawn. It is a step-time
framing, and the step times do not support it.
- **The step medians:** the step saved 6.84 ms against the first
  replicated run and 1.42 ms against the second. The two replicated runs
  themselves differ by 5.42 ms.
- **What the A/B does support** is a GPU-time figure: the split head saves
  about 1.8 ms of GPU (kernel) time per step. That is 3.36 ms of GEMM less
  the 1.56 ms gather. Against each replicated run alone it is 2.17 and
  1.42 ms, so about 1.4 to 2.2.
- **"The gap closed further than it allowed"** compares this host's TPOT
  gap (2.54 ms) with a band set from PR 108's host. Part of the closing is
  the host's clocks, so it is not a measure of the fix.
- **Item 8 missed** on the gather: 1.56 ms, above the 0.2 to 1.2 ms band.
  The GEMM saving was in its band.

**3. The replication's session, as run** (two corrections to "The
session"):
- **When the sampler starts:** after the tests part ends, not after the
  tests start. So it covers both rounds.
- **Missing clock samples:** if a round has no clock samples for either
  arm, its clock ratio is missing and item 4 is false. That is how the
  frozen scorer already reads it.

**4. The replication's worst case.** The stated "about 2,950 s, 0.82
session hours" was wrong. The setup steps had fixed timeouts that the cap
did not clip: the model download alone could wait 1,200 s. Setup alone
could take about 4,200 s, so the session could have reached about 4,240 s
(1.18 h) and the row about 2.12 of its 2.0.

The script now bounds it three ways:
- **Setup:** each step's timeout is cut to what is left of `SETUP_S`,
  0.75 h. A step that runs out fails setup, and the session stops with no
  rounds: not called.
- **The parts:** the tests and the rounds are cut to what is left of
  `SESSION_S`, as before.
- **The backstop:** at `HARD_S`, `SESSION_S` plus 60 s, a timer bundles
  what the session has and ends the process, whatever is still running.

**The new worst case:** `HARD_S` (2,940 s), plus the bundle's few
seconds, plus Kaggle's own start and stop (6 to 7 s in this row's two
sessions). That is about 2,960 s, 0.82 session hours (2×T4), and the row at
most about 1.76 of its 2.0.

## The replication's outcome (2026-12-23, secondary)

**It does not replicate.** The session ran at the cleared commit
`a00fe9c` on a fresh Kaggle host. The frozen scorer
(`bench/tp7b_gap_rep_summary.py`, `results/tp7b_gap/replication_summary.json`)
calls it, and the verdict is "does not replicate":
- **The ratios:** R_k is 0.886 with nanoserve first and 0.871 with vLLM
  first, both below the 0.90 target.
- **The gate:** it passed in both rounds; 29 and 28 of 32 prompts gave
  identical texts.
- **The split head:** both ranks logged it in both rounds, and setup
  reported the switch on.
- **The tests:** 52 passed.
- **The kernel:** it ran 1,206.3 s (the script's ALL DONE at 1,199.8 s),
  0.34 session hours (2×T4), with no hard stop. The row has now used 1.27
  of its 2.0.

The primary result above stands by its frozen rules: the target was met on
that host. On this one it was not.

**The prediction held 2 of 5 items.**

| # | item | band | measured | held |
|---|---|---|---|---|
| 1 | the verdict | replicates | does not replicate | no |
| 2 | each R_k | 0.88 to 0.97 | 0.886, 0.871 | no |
| 3 | the correctness gate | passes in both rounds | 29 and 28 of 32 | yes |
| 4 | each R_k, by its clock ratio | 0.89 to 0.97 (ratio 0.86), 0.89 to 0.93 (ratio 0.90) | 0.886, 0.871 | no |
| 5 | nanoserve's TPOT above vLLM's | both rounds | 6.24 and 7.38 ms above | yes |

**The host's clocks.**
- **Clock ratio:** vLLM's GPU 0 clock over nanoserve's, from
  `bench.compare`'s per-run samples, was 0.86 in round 1 and 0.90 in
  round 2. That is close to PR 108's host (0.92 to 0.95), far from the
  primary session's (0.64 to 0.69).
- **The clocks:** per run, nanoserve's GPU 0 mean SM clock was 1,114 to
  1,281 MHz and vLLM's 962 to 1,099.
- **The cap:** `sw_power_cap` was again the only throttle reason in every
  run. Mean power per run was 63.5 to 67.7 W.
- **Temperature:** both GPUs idled at 49 °C at session start (against
  58 to 59 °C on the earlier hosts) and peaked at 66 to 80 °C.
  Within each round vLLM's clock fell run by run as the GPU warmed (1,099
  → 1,042 MHz, then 1,068 → 962).
- **Both GPUs:** the nvidia-smi log covers both, once a second. Over each
  round's window (server start-up and idle included), both ran
  `sw_power_cap` only. A look outside the scorer, at samples in P0 above
  40 W, has both GPUs' memory clocks at their 5,000 MHz maximum. GPU 1 ran
  37 to 42 MHz above GPU 0. So GPU 0, the one `bench.compare` samples,
  stands for both.

**What this means for the row.**
- **The primary hit was the host.** On a host whose clocks favoured
  neither engine much, nanoserve with the split head served 0.871 to
  0.886 of vLLM. That is PR 108's level before the split (median 0.883).
- **Two cautions** on reading it as "the split head did nothing". The
  hosts differ in more than clocks: on this one both engines ran faster per
  token than on PR 108's at similar or lower SM clocks. And there are two
  rounds here against PR 108's four.
- **What the row can claim:** the split head's saving stands only as the
  primary session's same-host step A/B measured it, about 1.8 ms of GPU
  time per step.
- **The 90% target on two T4s** is met on one Kaggle host and missed on
  another, by the same code and the same scoring.

**Changes after Verifier 2's last review.** The script and the scorer
stay as cleared, and tests pin their bytes. These suggestions are left for
the next GPU script:
- a HARD_STOP marker written into the bundle;
- killing the running process groups before the hard stop's exit;
- reading a half-written result file as "not called".

Two of Verifier 2's test suggestions are in:
- the timeout test now prints after its timeout;
- a test checks that the backstop timer starts before setup's first
  command.

Two wordings are softened for the record:
- in correction 1, read "so no change on the host … can produce" as
  holding within that model;
- in correction 2, read "part of the closing is the host's clocks" as
  "some or all of the closing may be".

## The row's status (2026-12-23, after the replication)

Control's ruling on the replication's outcome:
- **The wording:** "The primary hit was the host" in the section above is
  softened to "the primary hit is consistent with the host". The two
  sessions show the ratio follows the host's clocks; they don't prove what
  set it.
- **The status:** outside the README's results table, the 7B row's 90% of
  vLLM counts as not met. That covers the roadmap status, the site, and any
  summary or resume line.
- **Citing it:** no one cites the primary session's 0.947 to 0.956 without
  "not replicated" in the same sentence.
- **No further 7B sessions** go to this row. Its remaining 0.73 of 2.0
  session hours (2×T4) go back to the week's pool.
- **The local argmax** (PR 110, code only) needs its own approval and
  prediction before any GPU session.

**Additions after Verifier 2's review (2026-12-23):**
- **Citations above:** the sections above this status note cite the
  primary session's 0.947 to 0.956 without "not replicated". They were
  written before the ruling and stay as pushed. This note governs how they
  read.
- **A temperature range corrected:** in "The replication's outcome",
  "peaked at 66 to 80 °C" is GPU 0's range over the runs, from
  `bench.compare`'s samples. In `gpu.csv` GPU 1 peaked at 77 and 81 °C in
  the two rounds, against GPU 0's 75 and 80.
