# Where draft-model speculation's time goes on a T4

Measured on 2026-12-17 in one Kaggle T4 session at `2d87a89`
(`scripts/kaggle_spec_profile.py`; files in
[results/spec_draft_profile_t4](../results/spec_draft_profile_t4), scored by
`bench/spec_draft_profile_summary.py`). A measurement, with no prediction:
it was run to choose what to change.

## The question

The roadmap asks that speculative decoding give 1.8x or better on greedy
generation. `spec_draft` (Qwen2.5-0.5B-Instruct drafting for the 1.5B at
batch 1, both on the eager Hugging Face forward) gave 1.40x on code on the
Mac. Is the gap acceptance, the draft model's cost, or the verify forward?

## What a round costs

Per forward, on one 112-token context (medians of 30):

| forward | ms | in plain steps |
| --- | --- | --- |
| target, one token (a plain step) | 33.5 | 1.00 |
| draft model, one token | 29.1 | 0.87 |
| target verify, 2 tokens | 38.4 | 1.15 |
| target verify, 7 tokens | 39.7 | 1.19 |
| target verify, 13 tokens | 40.1 | 1.20 |

The draft model is a third of the target's size and costs 87% of its step:
on this card the eager forward is bound by the host, not by the GPU. The
verify forward is cheap in the way speculation needs: 13 tokens for 1.2
plain steps.

## The served policy

Five runs a group, plain and speculative alternating, 128 tokens:

| group | speedup (range) | tokens a round | accepted | round, ms: draft + verify + other |
| --- | --- | --- | --- | --- |
| code | 0.87x (0.86 to 0.88) | 4.82 | 76% | 147.2 + 40.1 + 0.3 |
| structured rewrites | 0.80x (0.79 to 0.81) | 3.70 | 68% | 115.1 + 39.6 + 0.3 |
| open prose | 0.68x (0.67 to 0.69) | 2.40 | 51% | 78.9 + 39.1 + 0.3 |

A loss on all three. Acceptance is what the Mac measured (76% on code in
both); the difference is the price of a draft token. On code a round commits
4.82 tokens, which plain decoding does in 164 ms, and takes 188 ms, 147 of
them in the draft model.

## Acceptance by position

With the draft length fixed at 12, the share of rounds whose first j drafts
were all accepted:

| group | j = 1 | 2 | 3 | 4 | 6 | 8 | 12 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| code | 0.94 | 0.75 | 0.66 | 0.60 | 0.48 | 0.39 | 0.35 |
| structured rewrites | 0.82 | 0.72 | 0.62 | 0.52 | 0.34 | 0.27 | 0.20 |
| open prose | 0.66 | 0.42 | 0.29 | 0.24 | 0.14 | 0.06 | 0.04 |

## Which term limits it

A round of draft length k costs one catch-up forward of the draft model,
k - 1 draft steps and a verify forward of 1 + k tokens, and commits
1 + S(1) + ... + S(k) tokens. That model predicts the seven fixed lengths
measured (1, 2, 3, 4, 6, 8, 12) within -8% to +5% on code, -7% to +1% on
rewrites and -12% to -2% on prose. Taking one term away at a time, the best
fixed length would give, on code:

| what is removed | best speedup |
| --- | --- |
| nothing | 0.95x |
| every rejection (perfect acceptance) | 1.13x |
| the verify forward's extra cost (one plain step) | 1.01x |
| the draft model's cost | 6.10x |

The draft model's cost is the limit in every group (4.9x on rewrites and
2.8x on prose with a free draft; 1.12x to 1.13x with perfect acceptance).
No drafting policy reaches 1.0x at these prices: the best fixed length
measured was 0.93x on code (length 2).

## What it does not show

- One session, one card, one context for the per-forward costs.
- Three prompts a group. On prose, two of the three rows matched plain
  greedy decoding token for token in the served runs: in fp16 a verify
  forward of several tokens rounds differently from one token at a time.
  All three matched on code and rewrites.
- The ceilings hold the other terms at their measured values; a cheaper
  draft step would also move the best draft length.
