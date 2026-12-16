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

## 2026-12-16: an addendum before the results

Written while the session ran (spawned 15:43:06Z) and before any of its
results were read, after the verifier's read of `98b97e7`.

**The one-GPU arms are not the engine's defaults.** Step 5's compiled arm
runs the plain `nanoserve` server of `bench/compare.py`, which sets
`NANOSERVE_PREFILL_FIRST=0` and `NANOSERVE_SKIP_IDLE_STEP=0`; the engine's
defaults have both on (`nanoserve_default`). Steps 3 and 4 run the same
plain server on one GPU and on two, so their ratio compares like with like,
but "the engine's best single-GPU configuration" above overstates step 5:
it is the compiled engine with the tensor-core kernel and those two
defaults off. The outcome describes it that way.

**So the row cannot be called met from this session.** Its denominator is
the highest single-GPU tokens/s the session measured. A configuration it
did not run (the defaults on) could only raise that highest figure, never
lower it. Two GPUs under 1.70 times the session's figure are under 1.70
times any higher one, so **missed** stands. At or over 1.70 the row is
**not called**: it would need a session with the engine's defaults as a
further one-GPU arm. Item 6 is read against step 5 as it ran.

Also changed in the scorer before the results, none of it touching a band:

- the TP check must report 16 rows (the batch), or it is not clean;
- each arm's GPU 0 clock is read with `bench.repro_summary.gpu_during`
  (the loaded mean leaves out each run's lowest sample); the raw runs have
  no loaded mean of their own, so the first scorer would have reported none.

The TP check does not record each row's length; its rows are 128 tokens
by construction (`ignore_eos`, `max_tokens=128`), which this scorer cannot
check from the file.

## 2026-12-16: the first session is void; one rerun

Written at 19:05Z, after the first session's bundle came back and before
any of its figures were read. The decision below rests only on its rc
values.

The first session (call `fc-01M9ZRB1KC52VRA7KS4EP8KAP3`, pin `a409f2c`, setup
clean, rc 0/0/0) returned rc 0 for every measured step: the eager step
profile, the TP check, both same-engine orders and the compiled arm. Its
topology step returned **255** and left no log. On that Modal host
`nvidia-smi topo -m` failed, and the step chained its commands with `&&`
ahead of the pipe into the log, so the failure skipped the `tee` as well:
a bug in the step, set off by the host. Item 1 needs every rc 0 and the
log's two L4s, so **the first session is void** under the rule above.

The rule allows one rerun for a host failure, inside the $5 cap. The first
session cost $1.54 of credit (Modal's metered total went from $16.13 to
$17.67, $0 billed). A rerun of the same length takes the TP work to about
$3.1. The rerun:

- pins `82126eff3207`, which changes only the topology step: each command
  runs in turn in one shell, `topo -m`'s own rc is echoed into the log,
  and the step's rc is `free`'s; the GPU list in the log is what the
  scorer checks;
- runs everything else as the first session did, against the same bands,
  rule and scorer;
- is the session the outcome scores. The first session's files are
  committed beside it and its figures reported, not scored.

If the rerun is void too, the row is not called and no third session runs
without a new pre-registration.

## 2026-12-16: the scorer's request count, found after the results

Written after the rerun's results were read, so this is a fix made in
sight of them, stated as such. Scored as first written, both sessions came
out void on item 1 while every step returned rc 0. The scorer checked each
run for 32 requests of 128 tokens at both concurrencies. `bench.compare`
sends its default of 32 requests at concurrency 8 and 64 at 32
(`default_requests`), and every run of every cell in both sessions has
exactly that many requests and 128 tokens each. Item 1's words ("every
cell with 3 runs, no errors and all 128 tokens per request") are met. The
scorer's constant was wrong, and the tests' fixtures repeated the error.

The scorer now takes the count per concurrency from `bench.compare`'s rule
(32 at 8, 64 at 32; a test holds the two together and checks the
session's files), and still requires every request's 128 tokens. Nothing
else changed: no band, no rule, no other check. Under the fixed scorer the
first session is still void (its topology step), and the rerun is scored
below. The fix cannot favour the prediction's row: it decides only
whether the rerun counts, and the row it then reads is the one the rule
above computes.

## 2026-12-16: the outcome

The rerun: call `fc-01MA06DMJTK4SSMQ6NGMA77B9D`, spawned at 19:49:11Z after
the push of its pin `82126ef`, setup at that commit with a clean tree and
rc 0/0/0, and every step rc 0. Files are in
[session](../results/tp_l4/session/), scored into
[summary.json](../results/tp_l4/summary.json). The log lists two L4s. On
that host `nvidia-smi topo -m` failed again (`topo_rc=255`, "Failed to
run topology matrix"), so the first session's 255 was most likely the
same command, and **how the two GPUs are joined is unknown**: PCIe is
likely, but nothing in the run shows it.

| item | prediction | one GPU first | two GPUs first | hit |
| --- | --- | --- | --- | --- |
| 1 | the run as written | yes | yes | yes |
| 2 | the TP check is clean | 16 of 16 rows token-exact | (one check) | yes |
| 3 | TP check speedup: 1.00 to 1.45 | 1.120 | (one check) | yes |
| 4 | two GPUs over one, c8: 0.95 to 1.40 | 1.049 | 1.050 | yes |
| 5 | two GPUs over one, c32: 1.00 to 1.45 | 1.090 | 1.112 | yes |
| 6 | two GPUs over the compiled arm, c32: 0.85 to 1.30 | 0.965 | 0.985 | yes |
| 7 | the 1.7x row missed | missed | missed | yes |

Seven of seven.

**The row is missed.** At concurrency 32 two L4s serve 475.0 and 485.2
tokens/s, against 492.4 for the compiled engine on one L4: 0.965 and 0.985
times the session's best single-GPU figure, not 1.70. Against the same
eager engine on one GPU (435.6 and 436.2) two GPUs are 1.090 and 1.112
times; at concurrency 8, 1.049 and 1.050 (129.0 against 123.0 and 122.9;
the compiled arm 134.4). Every two-GPU range is apart from the one-GPU
range of its order. By the addendum above, the compiled arm ran without
the engine's prefill-first and skip-idle defaults; a higher one-GPU figure
could only widen the miss.

Reported, not predicted:

- The direct-engine check: 266.7 against 238.1 tokens/s at batch 16, and
  all 16 rows token for token the same on two GPUs as on one. The check
  reports the batch it ran (16 rows); it does not record each output's
  length, so a short two-GPU output would show only as fewer exact rows,
  and there were none.
- Why so little, most likely: the eager engine on one L4 takes 63.8 ms a
  decode step at batch 8 and 71.2 ms at 32 (context 80), and the host is
  busy for 53.1 and 52.6 ms of it. Two GPUs halve the weights each reads,
  but each rank still issues every kernel from Python, so the step cannot
  fall far below that host time. Not measured per rank. The compiled
  engine on one GPU replays CUDA graphs and is faster than both eager
  arms; the tensor-parallel path has no graphs.
- Time to first token at concurrency 32 is lower on two GPUs: 296 and 292
  ms against 372 and 374.
- GPU 0's loaded clock: 1,479 to 1,663 MHz on the one-GPU arm, 2,025 to
  2,039 on the two-GPU arm's rank 0, which does half the work per step.
  The sampler reads GPU 0 only.
- The first session (void, files in [session1](../results/tp_l4/session1/),
  scored into [summary_session1.json](../results/tp_l4/summary_session1.json)):
  every measured step returned rc 0, and every figure lands on the same
  side of every band and of 1.70 as the rerun's: two GPUs over one 1.073
  and 1.057 at 8, 1.101 and 1.108 at 32; over the compiled arm at 32,
  0.979 and 0.985; the check 1.134 with 16 of 16 rows exact. Its rerun was
  allowed as a host failure; it was a bug in the step that the host set
  off.
- Cost: $1.54 and $1.78 of free credit for the two sessions, $3.32 of the
  $5 cap, $0 billed.

## 2026-12-16: a correction to the scorer addendum

The scorer addendum says the fix "cannot favour the prediction's row". That
holds for the row, but the fix changes the score: the scorer as pushed at
`62dc710` scores the rerun void, with items 1 and 7 missed, five of seven.
Under the fix it scores seven of seven. Two of the seven hits, item 1 (the
run as written) and item 7 (the row missed, which can only hit if the run
counts), rest on that fix, made after the results were read.
