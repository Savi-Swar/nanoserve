# Cancellation soak: one million requests, clients hanging up (one T4)

Does the server lose anything when clients disconnect mid-answer? This run
sends 1,000,000 requests over HTTP to one server process, has about 12% of
the clients reset their connection after 1 to 4 tokens, and checks after every
20,000 requests that the server is back where it started.

Everything through "What it cannot show" was written before the rehearsal. The
prediction follows the rehearsal, in its own section at the end.

## The setup

- **Server:** `serve.py --engine paged_fused_graph`, its defaults, batch 32,
  a pool of 1,024 blocks of 16 tokens. Qwen2.5-1.5B-Instruct in fp16 at
  revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306, on one T4.
- **Client:** bench/cancel_soak.py on the same host, 32 connections at once.
  Each request is drawn from (seed 0, its index):
  - about 87.5% run to the end: one of 64 short prompts, greedy, 12 new
    tokens. Every one is compared with the text the server gave that prompt
    alone before the soak;
  - 12% ask for 64 tokens and reset the connection after 1 to 4;
  - 0.5% send a prompt longer than the pool, which must get a 400.
- **Kernel:** scripts/kaggle_cancel_soak.py, which runs the soak's tests
  first and stops if they fail.

After each round the client waits until nothing is queued or running and
reads the server's counters. KV blocks are compared with the free count
before the soak, which is 1,023: the graphs keep one block for themselves.
Threads, open files and resident memory are the lowest of ten reads over a
second, since a connection's thread can still be exiting when its client has
its answer. A leak stays in all ten.

## Near ties

In fp16 a completed answer can differ from its reference with no bug. The
batch is padded, the same numbers are added in another order, and where the
best two logits are nearly equal, greedy decoding can take the other token.
docs/gprefill_default.md fixed the rule for that case: a gap of at most 8
units in the last place of the top logit.

Every mismatched text is checked against that rule after the server stops,
by bench/cancel_soak_explain.py, on the unpadded single-request path. It is
stricter than the first differing token alone: **every** token of the text
must be within 8 units of the top logit at its step. A text that read another
request's KV blocks would have to pass that at all 12 tokens. The references
are checked the same way, since they are server answers too.

Two counts are always reported together: the **strict** count (any
difference) and the count **beyond near ties**. "Zero mismatches" is not a
claim this run can make without that qualifier.

The exemption has its own limit, so it cannot hide a bug that happens to
look like ties. The most near ties allowed, as a share of completed requests,
is twice the 99% upper confidence limit of the rehearsal's rate
(`near_tie_bound` in bench/cancel_soak_summary.py). The rule was written
before the rehearsal ran. It is a flag, not a tight test: over about 875,000
completed requests it allows 153 near ties if the rehearsal finds none in
52,500, and 2.5 times the expected number if it finds 100. That is why it
stands beside the verdict. A bug whose tokens are not near ties shows in
item 4, where the limit is zero.

## The rehearsal

The same kernel with 60,000 requests in rounds of 4,000. It is not scored. It
sets the near-tie bound by the rule above, shows whether the scored run fits
its time, and shows whether the memory readings are steady enough for rule 6.
If it finds a leak or a mismatch beyond near ties, the bug is fixed first and
the rehearsal runs again.

## The rules

| # | Item | It holds when |
|---|---|---|
| 1 | Size | 1,000,000 requests in one server process, at least 100,000 of them cancelled by the server mid-stream |
| 2 | KV blocks | the free count equals the one before the soak after every round, neither lower nor higher |
| 3 | Slots | after every round each accepted request has finished, no cancel is left to act on, and the server's tables of requests are empty |
| 4 | Tokens | 0 mismatches beyond near ties, and every reference within the rule too |
| 5 | Near ties | at most the rehearsal's bound |
| 6 | Memory | from round 5 to the last: no more bytes allocated on the GPU, no more threads or open files, and resident memory at most 64 MiB higher |
| 7 | Answers | every other request ends as it should: none refused, all too-long prompts get a 400, and the check request after each round gets its reference text |

The verdict is **clean** if items 1 to 4 hold, and **not clean** otherwise.
Items 5 to 7 are reported beside it.

Resident memory is the one leak bound that is not zero, because it moves
without a leak. Its 64 MiB over 900,000 requests is about 75 bytes each, so
it cannot see one small object leaked per request. Item 3 counts the entries
of every table the server keeps per request for that reason, and the growth
per request is reported beside item 6.

The rehearsal can still change three things: the near-tie bound, the number
of connections if the rate is too low, and rule 6 if a reading moves without
any leak. The prediction's section lists any such change.

## What it cannot show

The prompts are short and the answers 12 tokens long, from one model on one
GPU, with the client on the same host. It is not evidence about long prompts,
the prefix cache, sampling, adapters, or several GPUs.
