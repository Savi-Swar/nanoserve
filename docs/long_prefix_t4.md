# A longer shared prefix against vLLM, on a T4

The README's best result against vLLM is 1.10x to 1.11x: 32 requests at once
behind one shared prefix of about 300 tokens. This asks what happens to that
lead when the shared prefix is about 800 and about 1,500 tokens long.

**Status: planned.** The prediction below was written before any run at the
two longer lengths.

## Why the lead should grow

With the prefix cached, a longer prefix adds nothing to the matrix products
in a decode step. It adds work only to attention, which reads the whole
context for every new token. So the question is what each server pays for
attention per token of context.

- **Both servers, same session, short prompts against 332-token prompts.**
  Median time a token grew 6.9 ms (results/plain_t4) and 7.5 ms
  (results/gprefill_t4) for vLLM, against 3.3 and 3.6 ms for nanoserve with
  its prefix cache. Nanoserve then ran its older attention kernel.
- **Our step alone** grew 4.6 and 5.4 ms over the same span
  ([prefix_ceiling_t4.md](prefix_ceiling_t4.md)). That looks like a conflict,
  but those rows shared nothing. Timed alone, the attention kernel grows 4.29
  ms unshared and 3.35 ms when its rows share the prefix.
- **vLLM 0.34.0 on this card** runs its Triton attention. A T4 has no
  tensor-core path for these products, so a kernel built around small matrix
  tiles pays the full price of every tile.

Starting from the session that measured 1.10x and adding each server's growth
per token of context, that gives about 1.25x at 800 tokens (1.16 to 1.30) and
about 1.40x at 1,500 (1.22 to 1.49). These are hand estimates against vLLM as
launched in those sessions; the tuned launch below was not in them.

## The session

One Kaggle T4, `scripts/kaggle_long_prefix.py`: Qwen2.5-1.5B-Instruct in
fp16, 32 requests at once, 64 requests a run, 128 tokens each, greedy.

- **Prompts.** `bench.compare`'s 32 questions behind one preamble of 317, 795
  or 1,495 tokens. The longer two add house rules to the same list
  (`bench/long_prefix.py`), and no rule repeats.
- **vLLM, launched two ways.** As in every earlier session here, and tuned as
  its own guide says for throughput: throughput mode, 16,384 batched tokens,
  and its memory limit left at the default. Its prefix cache is on in both.
  Each cell is scored against the faster of the two.
- **Nanoserve** with its prefix cache, on the engine's defaults. Nothing is
  tuned for this session.
- **Order.** Every length runs with vLLM first and again with nanoserve
  first, 3 runs a cell, a fresh server for each cell.

An unscored rehearsal comes first: one order, 2 runs a cell. It can change
only what stops a server from starting, and the range of prompt lengths the
scorer accepts if the servers count tokens differently than planned. A dated
note here would say so.
The lengths, the bands and the target do not move after it, and the scored
session runs whatever the rehearsal shows.

## The prediction

Scored by `bench/long_prefix_summary.py`, frozen with this text. The ratio is
nanoserve's mean tokens a second over the faster vLLM's.

1. **Complete.** The pinned commit, a T4, vLLM 0.34.0, and every cell present
   with 3 clean runs. In every cell, nanoserve and vLLM (the usual launch)
   must also give the same text for at least 16 of the 32 prompts. If any of
   this fails, the session is void. The earlier 300-token session matched on
   31 and 32; greedy fp16 output can differ where two tokens nearly tie.
2. **The primary claim, at about 1,500 tokens.** At least 1.20x in both
   orders, and in each order nanoserve's slowest run is faster than the
   fastest run of either vLLM. Chance: 70%.
3. **At about 800 tokens** the ratio is 1.12 to 1.35 in both orders.
4. **At about 300 tokens** it is 1.05 to 1.16 in both orders, the lead
   already measured.
5. **Longer is wider.** The ratio rises from 300 to 800 to 1,500 tokens in
   both orders.
6. **The reason.** From 300 to 1,500 tokens, vLLM's median time a token grows
   at least 1.5 times as much as nanoserve's, in both orders.

The target is met if item 2 holds and missed if it does not. All three
lengths are published either way.

## What it will not show

- **Other cards.** This is an effect of a card without tensor cores. On an
  L4 the two servers were level at 7B ([l4_7b_gap.md](l4_7b_gap.md)).
- **vLLM's other attention backend.** On a T4, vLLM offers its Triton
  attention, which it picks, and FlexAttention. The second is not tried here.
- **Other traffic.** Every request shares one prefix. With many different
  prefixes the lead could be smaller.
- **Other sizes.** One model and one batch size.
