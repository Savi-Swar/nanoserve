# The first-token row, run again on a card at its usual clock

Pre-registration. Everything down to the first dated section below was
pushed before the session it predicts was spawned and is not edited
afterwards; corrections and results are appended under their dates.

## Why

The roadmap asks for a time to first token p50 within 1.10 times vLLM's at
concurrency 1 on a 1B to 3B model. The captured prefill's scored session
([gprefill_default_2.md](gprefill_default_2.md#2026-12-14-the-outcome))
measured 0.83 times in both orders, but on a card that ran at 79 to 84 °C
and about half the reference session's clock at concurrency 1. vLLM slowed
more than nanoserve did there, so that session did not call the row met
or missed. This session runs the same thing again, and decides the row
only if the card passes a check stated here first.

## The run

`scripts/t4_gprefill_default.py` as it is on main (session mode, its pin
`8852c74`, parts `gp_gate2,short_gp`), unmodified, on a Modal T4C4 on free
credits, the same host type as the 2026-12-14 reference session
([fused_default](../results/fused_default/summary.json)). The wrapper is the
one the hot session ran: Qwen2.5-1.5B-Instruct fp16,
`paged_fused_graph_compiled`, vLLM 0.34.0, short prompts, 128 tokens,
concurrency 1, 8 and 32, 3 runs per cell; vLLM, the default (captured
prefill) and the eager prefill, in two orders. No code changes.

Scored by `python -m bench.ttft_repeat_summary <session> --ref 8852c74a0920`.

## The card check

The card passes when both hold:

- vLLM's tokens per second is within 4% of its mean in the reference
  session in every cell and order (the band item 10 used before);
- every arm at concurrency 1, in each order, ran at a mean loaded SM clock
  of at least 1,000 MHz. The reference session's arms ran at 1,115 to
  1,173 MHz there; the hot session's at 530 to 598.

## Prediction

An item is hit only when it holds in each order.

1. The run is what this doc says (the first prediction's item 1: the
   pinned commit, clean, every part rc 0 and complete, vLLM 0.34.0 on a
   T4, three runs and no failed request per cell, neither variable in the
   servers' environment, the default capturing and the eager build not,
   both on the fused launch).
2. The gate passes: all six cells, rc 0.
3. The card passes its check.
4. Time to first token p50 at concurrency 1, default over vLLM: 0.92 to
   1.08. From the profile's captured-prefill screen (26.5 and 26.3 ms,
   0.99 and 1.02 times vLLM, [ttft_profile](ttft_profile.md)), the
   first prediction's band.
5. Time to first token p50 at concurrency 1, default minus eager: −16 to
   −10 ms, the first prediction's band.
6. Tokens per second at concurrency 8, default over vLLM: 0.95 to 1.00
   (0.97 on 12-14 with the eager prefill; 0.98 in the hot session).
7. The parity row at concurrency 1 (1.00 of vLLM's tokens per second) is
   not met.

## The row

Written before the run:

- If item 1, 2 or 3 fails, the session decides nothing about the row. If
  the card check alone failed, one rerun of the same session is allowed;
  both are reported. If the rerun fails it too, the row stays undecided
  and the README says so.
- Otherwise the row is **met** when the default's first token at
  concurrency 1 is at most 1.10 times vLLM's in each order, and
  **missed** otherwise. The README states the outcome either way, with
  the session's figures, as measured with the padded and captured prefill
  (not token-identical to the eager path).

## Limits

- One card, one model; short prompts only. The row is the roadmap's 1B to
  3B row; this is the 1.5B model.
- The card check reads the clock and vLLM's speed; it cannot show the card
  matches the reference in every respect.
