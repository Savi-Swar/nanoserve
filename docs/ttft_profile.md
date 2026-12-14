# Where time to first token goes at concurrency 1

On short prompts at concurrency 1 a T4 session put nanoserve's time to first
token p50 at 40.2 and 39.0 ms against vLLM's 27.1 and 26.1 (1.48 and 1.50
times vLLM's; the roadmap's target is within 1.10 times,
[fused_default.md](fused_default.md#2026-12-14-the-outcome)). The same
session saved only 0.19 ms a token with the fused attention launch at
concurrency 1, against 1.34 to 1.46 ms at 8 and 32. This is a profile of
both, taken before any change is predicted. It scores nothing.

## What runs

One session, `scripts/t4_ttft_profile.py` at the commit it pins, on a Modal
T4C4 (free credits, $0 spend limit), Qwen2.5-1.5B-Instruct in fp16, vLLM
0.34.0 decoding plain greedy, the short prompts.

1. `bench.ttft_spans`: each arm a fresh server started as `bench.compare`
   starts it at concurrency 1, sent the prompts the scored cell sends (the
   first 8 short prompts, once each to warm up, then 4 times over, one
   request at a time, 128 tokens each: 32 measured requests). Two orders, the second the first
   reversed. Per request the client's clock reads; for nanoserve also the
   server's (`NANOSERVE_TTFT_SPANS`), joined by trace id, so its time to
   first token splits into eight legs (request, submit, queue, prefill,
   KV write, deliver, handler, response; `bench/ttft_spans.py` defines
   each; the server reads the clock before it writes the first piece, so
   the write and flush fall in the response leg). A request whose reads are
   out of order is counted and left out of the legs. For vLLM the means of its own intervals from `/metrics`: the
   frontend's time to first token, queue and prefill.
   - Arms: `nanoserve_default` and `vllm`, the scored servers; and three
     screens, one switch each: the prefill captured in CUDA graphs
     (`NANOSERVE_GRAPH_PREFILL=1`), nanoserve's prefix cache on, and vLLM's
     prefix cache off. Every measured prompt has been served before, as in
     the scored cell, and vLLM caches prefixes by default, so the last two
     say how much of the gap is the cache.
2. `bench.stepprof` at batch 1 and 8, context 80 (a short prompt plus half
   its output), the fused launch off, on, on, off: the decode step with no
   server, for the 0.19 ms.
3. `scripts/vllm_stepprof.py` at batch 1 and 8, contexts 20 and 80, prefix
   cache on and off: vLLM's own first-token time (prefill and one token, no
   server) and its decode step.
4. `bench.admitprof`'s batch-1 admission split (forward, sampling, KV write,
   the rest; GPU kernel time by kind) and batch-1 decode step, with the
   prefill eager and captured.

The per-phase breakdown is committed as JSON beside the raw files, and what
it shows is appended here with the date. A prediction for one change is
written from it and pushed before any scored run.

## 2026-12-14: what the session found

One session, `scripts/t4_ttft_profile.py` at main `799d1b4` (pin `0091631`),
spawned 19:25Z on a Modal T4C4: 1.3 min of setup and 27.1 min of parts,
every part rc 0. `nproc` printed 4; `os.cpu_count()` read 20. In every
nanoserve arm all 32 measured requests joined their server reads, none out
of order; in every vLLM arm its own count was the 32. Files:
`results/ttft_profile/session`; the per-phase breakdown:
`results/ttft_profile/breakdown.json` (`python -m bench.ttft_profile_summary`).
Figures below are order A, then order B.

1. Time to first token at concurrency 1, short prompts, p50:
   `nanoserve_default` 39.89 and 39.70 ms, vLLM 26.82 and
   25.81: 1.49 and 1.54 times vLLM's, as in the scored session.
2. Where nanoserve's goes (order A): the prefill leg (admitted to first
   token sampled: the forward and the sampling) is 36.12 of 39.89 ms.
   The KV write after it, which the first token waits for, is 2.19. The
   other six legs (request, submit, queue, deliver, handler, response)
   come to 1.68 ms together. Tokenizing, queueing and the HTTP stream are
   not where the gap is.
3. The prefill forward waits on the host. `bench.admitprof`'s batch-1
   admission of a 23-token prompt takes 40.31 ms, of which the GPU is
   busy 20.75 (1,558 kernels, GEMMs 17.17). With the forward
   captured in CUDA graphs: 24.10 ms, the GPU busy 21.45.
4. vLLM, from its own metrics: frontend time to first token
   25.61 and 24.77 ms (means), the engine's prefill (scheduled to first
   token) 22.79 and 22.04, queue 0.02 and 0.01; outside the frontend
   1.86 and 1.65 ms. With no server (`generate`, one token, batch 1,
   20 tokens of context) its first token takes 22.84 ms.
5. The prefix caches change nothing here: nanoserve's on, 39.96 and
   39.23 ms; vLLM's off, 25.99 and 25.84.
6. The screen: `nanoserve_default` with the prefill captured
   (`NANOSERVE_GRAPH_PREFILL=1`) took 26.50 and 26.34 ms, 0.99 and 1.02
   times vLLM's in the same order. Its prefill leg was 22.79 and
   22.80 ms, its KV write 2.18 and 2.15.
7. The 0.19 ms a token: at batch 1, context 80, a decode step's GPU time
   is 14.54 ms with the fused launch off, 92% of it GEMMs (reading the
   weights). The launch takes 0.18 ms off it. At batch 8 it takes 1.27 ms off
   16.80. The launch shortens attention and the work around it, a small
   part of a batch-1 step that the weights fill.

What this points at is the captured prefill, for one change. It is not a
result: the screen is one run per order of a profile. The prediction for
that change is written in its own doc and pushed before any scored run.

## 2026-12-14: two corrections to the findings

Written after the findings merged (`053c248`), from the verifier's read of
the session files. No verdict changes.

- Item 5 says the prefix caches change nothing here. That holds for these
  served short prompts (14 to 23 tokens) and only to about a millisecond:
  nanoserve's cache on moved its p50 by +0.07 and −0.47 ms, vLLM's cache
  off by −0.83 and +0.03 ms, inside the 1.01 ms between the two orders of
  one arm. vLLM's cache does act at a longer context in the same session's
  no-server rows: at 80 tokens its first token took 19.93 ms with the cache
  on against 25.96 off at batch 1, and 31.05 against 82.94 at batch 8.
- Four figures were rounded twice (the breakdown keeps three places, the
  findings then took two). From the raw files: vLLM's frontend time to
  first token in order B is 24.78 ms, not 24.77; its time outside the
  frontend in order A 1.87, not 1.86; the GPU busy time of the captured
  admission 21.44, not 21.45; the six small legs 1.67 ms, not 1.68. The
  six are a sum of medians, so with the prefill leg and the KV write they
  come to 39.98, not the 39.89 total.

## 2026-12-14: a correction to the corrections

The note above calls the served short prompts 14 to 23 tokens long. In all
ten arm files they are 16, 18, 19, 20 and 23 tokens (the verifier's read of
the corrections).
