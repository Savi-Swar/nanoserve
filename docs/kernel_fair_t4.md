# The decode kernel against SDPA without the key and value copies

The README's contiguous-KV kernel is 4.4x to 7.7x faster than `repeat_kv` +
SDPA: a baseline that copies every key and value 7 times and then calls SDPA,
with both parts timed (docs/kernel.md, "What the baseline includes"). PyTorch
can skip the copies, and nobody has timed that here. This session does, on the
same GPU type, and the README row changes to what it finds.

No model is loaded and nothing is served. This bench does not time the paged
kernel, which is the one the server runs.

## The arms

`bench/kernel_fair.py` times the contiguous-KV kernel at
`bench/kernel_bench.py`'s shape, inputs and clock: 14 query heads over 2 KV heads, head dimension 64, 2048 tokens, fp16, batch
1, 4, 8, 16 and 32.

- **kernel:** `decode_attention` with the split policy it ships with.
- **repeat_sdpa:** the old baseline, two copies and the SDPA call.
- **copies:** the two copies alone.
- **sdpa_repeated:** SDPA on keys and values copied before the clock starts.
  It leaves out a cost its user pays, so it is for reading, not for a claim.
- **sdpa_grouped:** nothing copied. The 7 query heads that share a KV head go
  in as 7 query rows against that head's keys.
- **sdpa_gqa:** nothing copied. SDPA's own `enable_gqa=True`.

Each arm is timed 12 times at each batch, 50 calls a time after 10 to warm up.
The arm order rotates by one each round. A second process does it all again
with the order reversed. Each output is checked against repeat_sdpa's, and the
SDPA backend PyTorch picked is recorded. The result file is rewritten after
each batch.

**The fair baseline** at a batch is the faster of sdpa_grouped and sdpa_gqa
there, over both passes. Picking the faster one after the fact favours
PyTorch, on purpose.

**Faster** means the two arms' ranges over the 12 rounds do not overlap, and
both passes agree on which arm wins. Anything else is level.

## The prediction

Scored by `bench/kernel_fair_summary.py`, frozen with this text. A speedup is
the baseline's median over the kernel's, in each pass.

1. **Complete.** The pinned commit, a clean tree, a T4, the kernel's GPU tests
   passed with none skipped, both passes whole.
2. **Correct.** Every arm is within 0.02 of repeat_sdpa's output.
3. **The old figure reproduces.** Over repeat_sdpa the kernel is 3.0x to 6.5x
   at batch 1 and 5.5x to 10.0x at batch 32.
4. **The copies are not all of it.** Over sdpa_repeated at batch 32 the kernel
   is 1.8x to 5.0x: SDPA still reads 7 times the bytes.
5. **The lead mostly goes.** Over the fair baseline the kernel is under 1.3x
   at every batch.
6. **PyTorch wins at batch 32.** The fair baseline is faster than the kernel
   there.

Where items 5 and 6 come from: in `results/verify_attn_bench_t4.json` SDPA
took 99 microseconds to read about 16 MB of keys and values (batch 4, 9 query
rows, 640 tokens) and about 79 for the smallest shapes. At batch 32 the fair
baseline reads 33.6 MB here, so about 0.2 ms, against 0.42 ms for the
contiguous kernel in `results/kernel_bench.json`. At batch 1 the kernel took 0.097 ms, close to
SDPA's floor. Those SDPA timings had another shape and a mask, so the estimate
is rough.

## What the README will say

Fixed before the run, from the scorer's `claim`:

- **faster_everywhere:** the row gives the kernel's range over the fair
  baseline, and the repeat_kv figure moves to docs/kernel.md.
- **mixed:** the row names the batches where the kernel is faster, with the
  speedup there, and the batches where it is level or slower.
- **not_faster:** the row stops claiming a speedup over PyTorch SDPA. It says
  the kernel beats SDPA with copied keys and values, and that SDPA without the
  copies is as fast or faster.

In each case the outcome, item by item, is added below this text. A void
session (item 1 or 2 fails) changes nothing in the README and is reported as
void.

## The session

`scripts/kaggle_kernel_fair.py` on one Kaggle T4, at the pinned commit: about
10 minutes expected, 25 at most. It runs in the week that starts 2027-01-02,
after the sessions already planned for that week.

## Addendum, 2027-01-01, before any run

The text above is as first pushed (commit 3c2cb972). Nothing has run. No band,
arm or rule for "faster" changes. A review of the scorer led to these:

- **sdpa_gqa, more exactly.** Nothing is copied by the caller. Whether PyTorch
  copies inside is its backend's choice: in PyTorch 2.15.0 the
  memory-efficient backend on CUDA takes the KV heads as stored, and the math
  backend copies them. The recorded backend tells which one ran. sdpa_grouped
  gives SDPA equal head counts, so it has nothing to copy on either.
- **Item 1 is stricter.** Each pass records its commit, tree state and session
  id. Both must match the pin, the setup record and each other's card and
  versions. The kernel's GPU tests and the bench's tests run as two commands,
  and the first must report exactly 18 passed, none skipped.
- **The mixed wording's range** covers only the batches where the kernel is
  faster, each speedup rounded down.
