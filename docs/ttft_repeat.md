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

## 2026-12-16: the outcome

The prediction was pushed at 14:41:52Z (the branch's creation time in the
activity API). The session was spawned after it, on a Modal T4C4 on free
credits: call `fc-01M9ZMTZ709RVTD88BTVB13WDQ`, main `162a9e0`'s wrapper
unmodified, checked out at its pin `8852c74` with a clean tree. Setup took
1.4 minutes and the parts 38.5, every part rc 0. Files are in
[session](../results/ttft_repeat/session/), scored into
[summary.json](../results/ttft_repeat/summary.json).

**The card passed its check.** vLLM served 1.009 to 1.014 of its reference
tokens per second in every cell and order. Every arm at concurrency 1 ran
at a mean loaded clock of 1,224 to 1,249 MHz, and every arm stayed at 37
to 42 °C. The gate passed again (six of six, the same 9 flips at 0 to 2
ulps).

| item | prediction | vLLM first | eager first | hit |
| --- | --- | --- | --- | --- |
| 1 | the run as written | yes | yes | yes |
| 2 | the gate passes | yes | yes | yes |
| 3 | the card passes its check | yes | yes | yes |
| 4 | TTFT p50 c1, default / vLLM: 0.92 to 1.08 | 0.976 | 0.974 | yes |
| 5 | TTFT p50 c1, default − eager: −16 to −10 ms | −13.2 | −13.8 | yes |
| 6 | tok/s c8, default / vLLM: 0.95 to 1.00 | 0.974 | 0.977 | yes |
| 7 | the c1 parity row not met | 0.981 | 0.979 | yes |

Seven of seven.

**The row is met.** The default's first token at concurrency 1 is 26.3 and
26.5 ms, against vLLM's 27.0 and 27.2: 0.976 and 0.974 times, under the
roadmap's 1.10 in each order, on a card that passed the check stated
before the run. With the eager prefill it is 39.5 and 40.2 ms.

Reported, not predicted:

- At concurrency 8 the default's first token is 1.36 and 1.22 times
  vLLM's (63.6 and 62.2 ms against 46.8 and 50.9), and at 32 it is 1.13
  and 1.31 times. The roadmap's row is at concurrency 1 only.
- Tokens per second, default over eager: 1.007 at 1 in each order, 1.005 and
  1.007 at 8, 1.019 and 1.023 at 32. Time per output token is the same to
  0.02 ms.
- Text, default against eager: 7 of 8 prompts the same at concurrency 1,
  25 and 27 of 32 at 8, 23 of 32 at 32, in each order.
