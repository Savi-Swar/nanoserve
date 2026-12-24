# Tensor parallel with CUDA graphs at 7B on two L4s: the prediction

## Why

The roadmap's row is "2-GPU 8B serving at 1.7x single-GPU throughput". On
12-16 two L4s served `Qwen/Qwen2.5-7B-Instruct` at 0.965 and 0.985 times the
compiled engine on one L4 at concurrency 32: **missed**
([docs/tp_l4.md](tp_l4.md#2026-12-16-the-outcome)). The likely cause named
there: the tensor-parallel path ran the eager engine, with a decode step of
64 to 71 ms of which the host was busy about 53 ms, so halving the weights
each GPU reads could not shorten the step much. The compiled engine on one
GPU replays CUDA graphs; the two-GPU path had none.

This change lets the graphed engines (`paged_fused_graph`,
`paged_fused_graph_compiled`) run under `--tp`. Every rank records the same
decode buckets (and the captured prefill) from the same "init" operation,
so the NCCL all-reduces sit inside each recording and a decode step on
every rank is one replay. The all-reduce is a graph break for dynamo, so
the compiled layers trace around it.

## What the T4s showed first

Development ran on Kaggle's two T4s (free), not on the L4s:
`scripts/kaggle_tp_graph.py`, `bench.tp_check` on `Qwen/Qwen2.5-3B-Instruct`
in fp16, batch 16, 128 tokens, 3 timed runs per path, one T4 against two.

- **Version 1** (`0ca8def`): graphs record and replay under tensor parallel
  (388 replayed steps on each path, no control-channel mismatch, 13 of 16
  rows token for token the same as one GPU, as in the eager check), but
  the ranks that had replayed graphs never left `destroy_process_group`,
  so the parent waited until each part's cap. Under `serve.py` the same
  hang would leave both ranks on their GPUs after `bench/compare.py` kills
  the server, and the next cell would start on busy GPUs.
- **The fix** (`0a76ad1`): `close_process` drops every batch state's graphs
  and synchronizes before destroying the groups, under a watchdog (a rank
  still inside after 20 s prints its stacks and exits with code 1), and
  `bench.tp_check` kills a rank still alive after its join.
- **Version 2** (`3e45517`): every part rc 0, both ranks exit 0 in every
  mode, and a served check (`serve.py --tp 2 --engine paged_fused_graph`,
  4 completions, SIGTERM) exits in 3.2 s with no process left on the GPUs
  and no watchdog. Two T4s over one:

  | mode                                      | one T4, tok/s | two T4s, tok/s | two over one |
  | ----------------------------------------- | ------------- | -------------- | ------------ |
  | eager (version 1)                         | 309.4         | 231.4          | 0.75         |
  | graphs                                    | 417.4         | 578.3          | 1.39         |
  | graphs, `NANOSERVE_FUSED_ATTN=3`          | 431.1         | 610.5          | 1.42         |
  | compiled graphs                           | 431.7         | 620.9          | 1.44         |
  | compiled graphs, `NANOSERVE_FUSED_ATTN=3` | 447.6         | 661.5          | 1.48         |

  Every two-GPU range is apart from its one-GPU range; 13 or 14 of 16 rows
  match token for token, and the first divergence is at token 70 to 88.

- **Version 3** (`0328ffe`), the rehearsal: the L4 session's part exactly
  as the wrapper runs it (`scripts/repro_t4.py` with
  `NANOSERVE_PARTS=setup,tp_graph_l4`, a fresh clone, setup rc 0/0/0), on
  the 3B model, then this doc's scorer on its files. Every step rc 0, both
  arms of both orders with 3 runs, no errors, every request 128 tokens, no
  teardown watchdog in any server log; the scorer calls it void only
  because the GPUs are T4s, as it should. Served, two T4s over one at
  concurrency 32: **1.259** (one GPU first: 729.1 against 918.0 tokens/s)
  and **1.287** (two first: 712.0 against 916.2), ranges apart. The
  decode step says the same: TPOT p50 41.8 and 42.9 ms on one T4, 33.3 and
  33.4 on two. 19 of 32 prompts gave identical text on both arms in each
  order. So serving keeps less of the gain than the direct-engine check at
  batch 16 (1.48): at concurrency 32 on a 4-core host, about 10 ms of the
  two-GPU step does not split (below).

## The run

`scripts/l4_tp_graph.py` at its pin `0328ffed42ea` on Modal, one container with two L4s,
8 CPU cores and 40 GB of memory (`gpu="L4:2"`), on free credits with the
workspace's $0 spend limit. The `tp_graph_l4` part of `scripts/repro_t4.py`:

1. `nvidia-smi -L` and `nvidia-smi topo -m`: the two GPUs.
2. Short prompts at concurrency 32, 3 runs, 64 requests of 128 tokens per
   run: `nanoserve_default` on one GPU against `nanoserve_default_tp` on
   two, in one `bench.compare` session per order (one GPU first, then two
   first). Both arms are the engine's defaults (prefill-first and the
   idle-step skip on, the captured prefill on) with
   `paged_fused_graph_compiled` and `NANOSERVE_FUSED_ATTN=3`: the compiled
   engine with the tensor-core kernel, the engine's best single-GPU
   configuration, and the same on two GPUs.

So each order's ratio is the row's own ratio: two GPUs over the best
one-GPU configuration, measured in the same session. Unlike 12-16, no
separate compiled arm is needed, and the one-GPU arm has the engine's
defaults on (the 12-16 addendum's gap).

Not in this session, to keep it inside the cap: concurrency 8, the direct
engine check at 7B, and a step profile. The T4 checks above stand in for
the token-for-token check; this session's `bench.compare` reports how many
prompts gave identical text on both arms, which is reported, not
predicted.

**Cost.** Two L4s, 8 cores and 40 GB came to about $2.5 an hour of credit
on 12-16 ($1.78 for 43.3 minutes). This session should take about 28
minutes: **about $1.2**. The wrapper stops the whole run 38 minutes after
it starts, whatever is still running, so it cannot cost more than about
$1.6. The TP work is capped at $5 of free credit; $3.32 is spent, so $1.68
is left. **No rerun fits the cap**: if this session is void, the row is
not measured again on Modal under this cap, and the outcome says so.

## Prediction

Take the rehearsal's served step as the model: the two-GPU step is the
share of one GPU's bytes each rank reads, times the one-GPU step, plus a
part that does not split. On the T4s at 3B each rank reads 0.55 of the
bytes (its half of the layers, 2.8 GB, plus the whole tied LM head,
0.6 GB, of 6.2 GB), so 33.3 ms = 0.55 x 41.8 + 10.3: about 10 ms per step
that two GPUs do not share. That part is 72 all-reduces of the batch's
hidden state inside the graph, the control broadcast to rank 1 before
each step, and the host's scheduling and sampling, on 4 cores that also
run both ranks, the HTTP server and the load generator.

At 7B on an L4 each rank reads 0.54 of the bytes (6.5 GB of layers plus
the 1.1 GB LM head, of 14.2 GB). The one-GPU step at concurrency 32 was
62.6 ms on 12-16 (the compiled engine without the engine's defaults); call
it 58 to 63 ms with them. The part that does not split should be smaller
than the T4's 10 ms, not larger: 56 all-reduces instead of 72 (229 KB
each, not 131), and 8 cores: say 6 to 11 ms. That puts the two-GPU step at
37 to 45 ms: **1.37 to 1.58, centred near 1.5**. On 12-16 rank 0 of the
two-GPU arm ran at about 2,030 MHz against 1,480 to 1,660 for one GPU
doing all the work under the L4's power cap, which may add a little to
two GPUs; a decode step that is mostly weight reads gains less from clock
than from bandwidth.

| item | prediction                                                                                                                                               |
| ---- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1    | the run as written: the pinned commit, a clean tree, every rc 0, two L4s, both arms of both orders with 3 runs, no errors and all 128 tokens per request |
| 2    | no server log of either order shows a rank's teardown watchdog                                                                                           |
| 3    | two GPUs over one, tokens/s at concurrency 32: 1.30 to 1.70, in each order                                                                               |
| 4    | the 1.7x row is missed                                                                                                                                   |

Item 3's band is wider than the arithmetic's because the served path has
not run graphed tensor parallel on an L4, and the one-GPU arm with the
engine's defaults has not run at 7B (12-16's compiled arm without them
served 492.4 tokens/s). Its top is the row's 1.70: two GPUs at or above it
in both orders would meet the row and miss item 4.

## The row

Void if item 1 fails. Otherwise **met** if two GPUs serve at least 1.70
times one GPU's tokens/s at concurrency 32 in each order, **missed** if
not. Both arms are the engine's best configuration on their GPU count, in
the same session, so the 12-16 "not called" case does not arise.

The bands are in `bench/tp_graph_summary.py`, which scores the session's
files; `tests/test_tp_graph_l4.py` holds this doc and the scorer together.

## 2026-12-20: the outcome

The session: call `fc-01MA8BHEKTVTFMMH96TA67FC9W` on gpu-run's `L4X2_39`
(two L4s, 8 cores, 40 GB, a 39-minute container cap), spawned at 23:52:35Z
on 12-19, after this prediction was pushed (23:25:38Z) and after the
verifier cleared `35a7b58` for the spawn. The uploaded wrapper is
`scripts/l4_tp_graph.py` at `35a7b58` unmodified (REF `0328ffed42ea`). Its
setup ran at that commit with a clean tree and rc 0/0/0, and every step
returned rc 0. Before the spawn the verifier asked for two changes to how
the session stops, and both are in `35a7b58`: the wrapper's deadline now
kills every process it started, and Modal's own cap is 39 minutes. Neither
came into play: the run finished well inside both. The log lists two L4s;
`nvidia-smi topo -m` failed again (`topo_rc=255`), so how they are joined
is still unknown. The bundle (sha256 `633ccd06ea58b2b2…`) is in
[session](../results/tp_graph_l4/session/), scored into
[summary.json](../results/tp_graph_l4/summary.json).

| item | prediction | one GPU first | two GPUs first | hit |
| --- | --- | --- | --- | --- |
| 1 | the run as written | yes | yes | yes |
| 2 | no teardown watchdog | all four server logs present, none | (both orders) | yes |
| 3 | two over one, c32: 1.30 to 1.70 | 1.431 | 1.436 | yes |
| 4 | the 1.7x row missed | missed | missed | yes |

Four of four.

**The row is missed.** At concurrency 32 two L4s serve 708.5 and 710.9
tokens/s in the two orders, against 494.9 and 494.9 for one L4 with the
same engine and the same defaults: 1.431 and 1.436 times, not 1.70. Every
two-GPU range is apart from the one-GPU range of its order. The
prediction's centre was near 1.5; the result is in the lower half of its
band.

Reported, not predicted:

- The decode step (TPOT p50, the median of the three runs) falls from 62.7
  and 62.7 ms on one L4 to 43.9 and 43.6 on two. With each rank reading 0.54
  of one GPU's bytes, the part of the two-GPU step that does not split is
  10.0 and 9.8 ms: about the T4 rehearsal's 10.3, at the top of the 6 to 11
  ms the prediction allowed. Fewer all-reduces and 8 cores did not shrink
  it. For 1.70 at a 62.7 ms one-GPU step, the two-GPU step would need to
  be 36.9 ms, so that part would have to fall to about 3 ms; the
  all-reduces, the control broadcast to rank 1 before each step and the
  host's scheduling are where it would have to come from. Not measured
  one by one.
- Time to first token at concurrency 32 (p50): 309.7 and 306.8 ms on one
  L4, 205.5 and 208.0 on two.
- GPU 0's loaded clock: 1,280 and 1,268 MHz on one L4, 1,626 and 1,630 on
  the two-GPU arm's rank 0, which reads about half the bytes per step; both
  arms hit the L4's power cap (`sw_power_cap`). The sampler reads GPU 0
  only.
- 26 of 32 prompts gave identical text on both arms in each order (fp16
  sums in another order, as in the T4 checks), and every request on both
  arms generated its 128 tokens.
- Beside 12-16's session (another session, so not a paired ratio): the
  one-GPU arm with the engine's defaults served 494.9 here against 492.4
  for the compiled arm without them then, and two L4s with graphs serve
  about 1.47 to 1.49 times what two L4s served without graphs (475.0 and
  485.2).
- Time and cost: setup 1.8 minutes and the part 13.5, by the part's own
  clocks, so the session was about half the 28 minutes estimated. The
  dashboard read $10.39 of credit left before the spawn and $9.75 after,
  $0 in charges: about $0.64. TP work in total: about $3.96 of the $5 cap.

## Since (2026-12-24): the LM head is split, and the local argmax is the default at two ranks

The runs above used the engine at their pinned commit (0328ffed), before
the LM head was split by vocabulary (8658d313): every rank computed the full
logits from a replicated head, with no gather. The head is now split by
vocabulary by default, and since docs/tp_argmax_alt_t4.md ("The default")
the defaults at two ranks also take the local argmax on greedy steps. So
"the engine's defaults" no longer names the arm measured here.
`NANOSERVE_TP_VOCAB_HEAD=0` reproduces it; a replicated head also leaves the
local argmax off.

- **Pinned reproductions are unaffected:** scripts/l4_tp_graph.py pins its
  commit.
- **scripts/repro_t4.py runs HEAD**, so its tensor-parallel parts now set
  `NANOSERVE_TP_VOCAB_HEAD=0`. Every result they back predates the split:
  results/tp_check.json, the L4 eager rows (results/tp_l4) and this L4
  graphed row.
