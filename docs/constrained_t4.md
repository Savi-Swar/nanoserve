# Constrained decoding on the served T4 engine: the prediction

Written on 2026-12-22, before any GPU run for it, and pushed before the
session starts. The text above the first dated addendum is never edited
after the push; a test holds it to its pushed bytes. Every band below is set
from committed CPU and Mac results only: there is no GPU profile.

## Why this session

The roadmap row is constrained decoding at 0 schema violations on a
1,000-case suite. It is met on the Mac
([results/constrained_suite.json](../results/constrained_suite.json)): 0
violations in 1,000 random nested schemas, 1 output cut by `max_tokens`,
constrained decoding at 24.8 tokens/s against 25.3 unconstrained. That run
used MPS, the plain `paged` engine, and one request at a time.

Nothing measured shows the same on the engine a T4 serves,
`paged_fused_graph` (the Triton attention kernel and CUDA graphs), with
constrained rows sharing a batch. That path differs in ways that could
break a document or cost throughput:

- A batch with any constrained row turns off the engine's pipelined step
  (`can_overlap` in `server/paged_exec.py`): the next step waits for this
  step's tokens on the host.
- Each constrained row masks its own logits on the device, from a mask the
  host builds per automaton state and caches per schema
  (`TokenConstraint.apply`), then advances its automaton with the chosen
  token, which reads that token back to the host.
- The service keeps the maskers of the last 64 schemas. Every case in the
  suite has its own schema, so a request's masks start cold.

## The host cost on this Mac (before this prediction)

`bench.constrained_suite --host-cost 200` runs the constraint's host work
alone: the 1.5B model's tokenizer, a fresh masker per case, random logits on
the CPU, masked, argmaxed and advanced as the engine does per row. On this
Mac at `494eaed` it took 593 us per constrained token over 200 cases (3,914
tokens), nearly all of it in the mask (`apply` 592 us, `advance` 1 us)
([results/constrained_host_cost_mac.json](../results/constrained_host_cost_mac.json)).
A Python process of another session was using 84% of one core when it
started; an uncommitted run a few minutes earlier gave 550 us.

## From that to the T4

On a T4 the engine's defaults serve 490.6 tokens/s at concurrency 8 on
short prompts ([docs/fused_default.md](fused_default.md),
`results/fused_default/summary.json`), so a plain step of 8 rows takes about
16.3 ms. A constrained step adds each row's host work in turn: 8 x 593 us
is 4.7 ms at this Mac's speed. A Kaggle host's CPU core is likely slower,
taken here as 1.0 to 2.5 times, so 4.7 to 11.9 ms, plus up to about 2 ms for
the lost pipelining. That puts a constrained step at about 21 to 30 ms. Plain
over constrained wall time is then about 0.54 to 0.77, point estimate 0.67.
The A/B rounds include each request's prefill, the same in both arms, which
pulls the ratio toward 1.

## The session

One Kaggle T4 session (`scripts/kaggle_constrained_t4.py`) at the commit
that adds this file, in this order:

1. setup: clone at the pinned commit, `uv sync`; the tree must be clean.
2. tests: `tests/test_constrained.py`, `tests/test_constrained_suite_ab.py`
   and `tests/test_engines_tiny.py`. If any fails, the session stops.
3. host: `bench.constrained_suite --host-cost 200` with the 1.5B tokenizer,
   on the Kaggle machine's CPU, no model.
4. suite: `bench.constrained_suite --device cuda --engine paged_fused_graph
--cases 1000 --concurrency 8 --max-batch 8 --baseline 0 --ab-rounds 8
--ab-cases 64` with `Qwen/Qwen2.5-1.5B-Instruct`, `max_tokens` 160 and
   seed 0. These are the same 1,000 cases as the Mac run, 8 requests at a
   time, every output parsed and validated with jsonschema. Then 8 rounds
   of 64 cases each, run constrained and plain. The plain run uses
   `ignore_eos` with `max_tokens` set to the case's constrained token
   count, so both arms decode the same tokens. The first arm alternates by
   round, constrained first in rounds 0, 2, 4 and 6.

About 0.3 GPU-hours. The parts' caps (12 + 10 + 40 minutes) and setup bound
it at about 1.2. It is logged in the GPU ledger before the push.

## The prediction

| item | prediction                                                                                                                                                                                                                                                            |
| ---- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1    | the session runs as written: setup at the pinned commit with a clean tree, the tests pass, the suite returns rc 0 or 1 and writes its file with the arguments above, all 1,000 cases recorded and all 8 rounds in the stated order, and the host run covers 200 cases |
| 2    | 0 schema violations and 0 errors over the 1,000 cases                                                                                                                                                                                                                 |
| 3    | 0 to 10 outputs cut by `max_tokens`                                                                                                                                                                                                                                   |
| 4    | both arms decode the same tokens in every round, and plain over constrained wall time is 0.45 to 0.90 in the mean and in each order (point estimate 0.67)                                                                                                             |
| 5    | the Kaggle CPU's host cost is 300 to 1,600 us per constrained token, with no broken constraint                                                                                                                                                                        |
| 6    | the row: met                                                                                                                                                                                                                                                          |

## The rule for the row

- **met on the served T4 engine**: items 1 and 2 hold;
- **missed**: item 1 holds and item 2 fails (any violation or error);
- **not called**: item 1 fails.

Items 3 to 5 are what the row costs; they do not decide it. A met row is
stated with its terms: `Qwen/Qwen2.5-1.5B-Instruct` in fp16 on a T4,
`paged_fused_graph`, concurrency 8, the suite's 1,000 random schemas.

A session that fails in setup or in a step for a reason in the host, not in
the code (no GPU, a quota stop, a network failure), may be rerun once at the
same commit. A dated addendum says so before the rerun's results are read.

## 2026-12-23: the outcome

The session ran once, at `826cb04`, on a Kaggle T4 (torch 2.15.0+cu132,
triton 3.9.0, a 4-core Intel Xeon at 2.00GHz), all parts in 6.1 minutes
([results/constrained_t4](../results/constrained_t4), scored by
`bench/constrained_t4_summary.py` into
[summary.json](../results/constrained_t4/summary.json)). Four of six items
hit, items 4 and 5 missed. The row is **met on the served T4 engine**, as
predicted.

| item | result | |
| ---- | ------ | --- |
| 1 | the session ran as written: clean tree at the pinned commit, 60 tests passed, the suite returned rc 0 with all 1,000 cases and 8 rounds in order, the host run covered 200 cases | hit |
| 2 | 0 schema violations and 0 errors over the 1,000 cases | hit |
| 3 | 1 output cut by `max_tokens` | hit |
| 4 | the arms decoded different token counts; plain over constrained wall time 0.689 in the mean, 0.630 constrained first and 0.748 plain first | miss |
| 5 | 1,892 us per constrained token, no broken constraint | miss |
| 6 | the row: met | hit |

**Item 4 missed, and the cause was a harness defect.** The A/B rounds
gave the constrained arm `max_tokens` equal to the case's own token count
from the suite pass, where the suite had used 160. That number is also the
constraint's budget, and near the end of a budget the constraint narrows
the mask to tokens that close the document. With no room to spare it closed
documents early: the constrained arm decoded 3.7% to 6.0% fewer tokens than
the plain arm in every round, while the plain arm decoded exactly the suite
pass's counts. The ratios themselves fell inside the band in the mean and
in each order (rounds 0.554 to 0.782). Per token, constrained over plain
decode rate was 0.657 in the mean (0.597 constrained first, 0.716 plain
first), because the constrained arm did less work in the same rounds. The
CPU test of equal tokens passed on the tiny byte-level model: the old code
gave its constrained outputs the same exact budget, but there the narrowing
never shortened a document. The constrained arm now gets the suite's
`max_tokens`, and a stand-in service that models the budget fails the old
code (`tests/test_constrained_suite_ab.py`). That fix came after this run
and applies to later runs only: these figures are from the old code, and
item 4 stays scored as a miss.

**Item 5 missed: the Kaggle CPU was slower than allowed for.** The same 200
cases took 1,892 us per constrained token there (`apply` 1,885 us,
`advance` 7 us), 3.2 times this Mac's 593. That is above the band's cap of
1,600 us; the estimate behind the band took a Kaggle core as 1.0 to 2.5
times slower than this Mac. Item 5 is a miss.

**What the row now says.** `Qwen/Qwen2.5-1.5B-Instruct` in fp16 on a T4,
the `paged_fused_graph` engine, 8 requests at a time: 0 violations and 0
errors over the suite's 1,000 random nested schemas, every output validated
with jsonschema, 1 output cut by `max_tokens`. The suite pass decoded 114.4
constrained tokens/s across the 8 rows. Constraints cost throughput there:
plain decoding was faster in every round, in wall time and per token. The
ratio is stated with the defect above and makes no claim finer than that.
The session used about 0.1 GPU-hours of Kaggle quota.
