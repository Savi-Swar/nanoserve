# nanoserve against vLLM on a T4: the shared-prefix result, reproduced and taken apart

nanoserve's one lead over vLLM decoding the same text is shared-prefix serving
at concurrency 32 (README, "vLLM decoding plain greedy: the rerun"). This
report measures that comparison again in a new session from one script, then
takes nanoserve's configuration apart one piece at a time to size each piece. Every number below comes from the committed files in
[results/repro_t4/](../results/repro_t4/) through `bench/repro_summary.py`;
`tests/test_repro_report.py` checks the tables and each number in the prose
against them.

**Result.** The lead reproduces: nanoserve with its prefix cache serves 1.053
and 1.051 times vLLM's tokens per second at concurrency 32 (vLLM first,
nanoserve first), ranges apart in both orders. At concurrency 8 it serves
0.942 and 0.939, also apart. Of nanoserve's pieces, the prefix cache is the
largest: without it nanoserve serves 0.714 of the full configuration's tokens
per second at 32. torch.compile is worth 4.8% at 32 (0.952 without it). Both
are larger than the lead itself, so the ablations size nanoserve's pieces but
cannot assign the lead to any one of them; vLLM's own pieces were not ablated.
Captured prefill, which was on for the headline, changes nothing measurable
(0.999, ranges overlapping). The fused attention launch, which was off for
the headline, adds 3.8% at 32 and 7.1% at 8, apart in both blocks. That one
has not been run against vLLM yet; see "What is next". The T4 ran at its
power cap in every measured run, for both servers.

## Setup

- **Hardware:** one Tesla T4 (15,360 MiB, driver 620.70.06) in a Modal
  container with 4 reserved CPU cores. Inside the container `nproc` reports
  the host's 20 cores. The container is a gVisor sandbox, which reports a load
  average of 0 and no available memory. So every table's footer says "Machine
  state unknown", and nothing here shows the host was otherwise idle.
- **Software:** nanoserve at commit `eb370b4` (clean tree) on torch
  `2.15.0+cu132`; vLLM `0.34.0` on torch `2.14.0+cu130`, in its own venv.
- **Model and workload:** `Qwen/Qwen2.5-1.5B-Instruct` in fp16. The
  shared-prefix workload is 32 prompts behind one system preamble of about
  300 tokens, greedy, 128 new tokens each, served closed-loop at concurrency 8
  and 32. A run sends each prompt once at 8 and twice at 32, so at 32 a
  prompt's second copy can find its whole prompt cached, not only the
  preamble, on either server. Each cell has 3 measured runs after 8 warm-up requests. vLLM caches
  prefixes, its default, and decodes plain greedy with no repetition penalty.
  Every run generated exactly 128 tokens per request on every server, with no
  errors.
- **Session:** the whole script, from setup to summary, took 60.8 minutes.

## Method

**Headline.** One `bench.compare` session per server order serves vLLM and
nanoserve back to back on the same card: `paged_fused_graph_compiled`, prefix
cache on, captured prefill on (`NANOSERVE_GRAPH_PREFILL=1`). A difference
counts only when the min-max ranges of the two servers' runs do not overlap.

**Ablations.** nanoserve alone, in five configurations. Each changes exactly
one thing from the headline configuration ("full"), and a test enforces that.
The five run once in the order full, no captured prefill, no prefix cache, no
torch.compile, fused attention (block a), then once in reverse (block b). That
way slow drift over the session lands on every configuration alike. For each
configuration the 6 runs of both blocks are pooled and compared with full's 6.
A change counts when the pooled ranges are apart and both blocks moved the
same way.

**GPU state.** `bench.compare` now samples `nvidia-smi` every 0.5 s during
each measured run: SM clock, temperature, power, and the active
clock-throttle reasons, decoded from NVML's bitmask. Earlier sessions read the
card only before a run, at idle, so they could not tell whether it slowed.
The sampler is one more process on the 4 CPU cores while each server is
measured. The README's earlier numbers were measured without it, so compare
ratios across sessions, not absolute tokens per second.

**Correctness.** Before any timing, the session ran
`tests/test_lora_delta.py` on the T4, including the stricter CUDA assertions
for the LoRA delta kernel that had never run on a GPU. All 26 tests passed and
none were skipped. The script fails that step on any skip, so a torch build
that cannot see the card cannot pass it.

## Results

Tokens per second are the mean of the runs, with the min-max range in
parentheses. Ratios are nanoserve over vLLM (headline) or configuration over
full (ablations).

<!-- repro-tables:start -->
| Concurrency | Order | nanoserve with prefix cache, tok/s | vLLM, tok/s | Ratio | Ranges |
|---|---|---|---|---|---|
| 8 | vllm first | 419.8 (419.2-420.7) | 445.5 (437.0-450.5) | 0.942 | apart |
| 8 | nanoserve first | 418.4 (416.0-421.0) | 445.5 (437.5-450.0) | 0.939 | apart |
| 32 | vllm first | 1,132.7 (1,125.8-1,142.7) | 1,075.3 (1,046.5-1,090.1) | 1.053 | apart |
| 32 | nanoserve first | 1,131.5 (1,100.2-1,147.2) | 1,076.5 (1,050.4-1,092.5) | 1.051 | apart |

| Configuration | Change from full | c8 tok/s | c8 vs full | c32 tok/s | c32 vs full |
|---|---|---|---|---|---|
| full | compiled engine, prefix cache, captured prefill (the headline nanoserve) | 419.8 (417.6-421.2) | reference | 1,140.7 (1,119.8-1,148.6) | reference |
| no_gprefill | captured prefill off | 418.0 (411.5-421.1) | 0.996, within noise | 1,139.2 (1,128.5-1,148.7) | 0.999, within noise |
| no_prefix | prefix cache off | 369.2 (368.6-370.0) | 0.879, apart in both blocks | 814.6 (812.8-816.6) | 0.714, apart in both blocks |
| no_compile | torch.compile off (paged_fused_graph) | 393.7 (388.4-395.8) | 0.938, apart in both blocks | 1,086.5 (1,067.8-1,096.9) | 0.952, apart in both blocks |
| fused_attn | plus the fused rotary/KV-write/attention launch | 449.5 (445.1-450.8) | 1.071, apart in both blocks | 1,184.1 (1,158.5-1,197.9) | 1.038, apart in both blocks |

| Compared | c8: same text | c8: a text in common | c32: same text | c32: a text in common |
|---|---|---|---|---|
| vLLM and nanoserve, headline vllm first | 19 of 32 | 30 of 32 | 18 of 32 | 32 of 32 |
| vLLM and nanoserve, headline nanoserve first | 21 of 32 | 30 of 32 | 19 of 32 | 30 of 32 |
| full with itself | 23 of 32 | - | 18 of 32 | - |
| no_gprefill with itself | 23 of 32 | - | 19 of 32 | - |
| no_gprefill and full | 22 of 32 | 32 of 32 | 18 of 32 | 32 of 32 |
| no_prefix with itself | 29 of 32 | - | 27 of 32 | - |
| no_prefix and full | 22 of 32 | 31 of 32 | 18 of 32 | 32 of 32 |
| no_compile with itself | 24 of 32 | - | 22 of 32 | - |
| no_compile and full | 22 of 32 | 32 of 32 | 18 of 32 | 32 of 32 |
| fused_attn with itself | 23 of 32 | - | 19 of 32 | - |
| fused_attn and full | 19 of 32 | 32 of 32 | 17 of 32 | 32 of 32 |

| Runs | Concurrency | SM clock mean, MHz | SM clock max, MHz | Power mean, W | Max temp, C | Runs with sw_power_cap |
|---|---|---|---|---|---|---|
| headline vllm first: vLLM | 8 | 1,303 | 1,395 | 67.1 | 45.5 | 3 of 3 |
| headline vllm first: nanoserve | 8 | 1,341 | 1,530 | 67.9 | 46.0 | 3 of 3 |
| headline nanoserve first: vLLM | 8 | 1,304 | 1,380 | 67.5 | 45.8 | 3 of 3 |
| headline nanoserve first: nanoserve | 8 | 1,342 | 1,410 | 67.3 | 46.0 | 3 of 3 |
| ablate full | 8 | 1,343 | 1,545 | 67.4 | 46.4 | 6 of 6 |
| ablate no_gprefill | 8 | 1,342 | 1,575 | 67.7 | 46.7 | 6 of 6 |
| ablate no_prefix | 8 | 1,289 | 1,485 | 67.6 | 47.1 | 6 of 6 |
| ablate no_compile | 8 | 1,375 | 1,545 | 66.7 | 47.5 | 6 of 6 |
| ablate fused_attn | 8 | 1,292 | 1,515 | 66.9 | 46.6 | 6 of 6 |
| headline vllm first: vLLM | 32 | 1,311 | 1,425 | 66.3 | 45.1 | 3 of 3 |
| headline vllm first: nanoserve | 32 | 1,273 | 1,395 | 67.5 | 45.1 | 3 of 3 |
| headline nanoserve first: vLLM | 32 | 1,315 | 1,410 | 67.5 | 45.4 | 3 of 3 |
| headline nanoserve first: nanoserve | 32 | 1,288 | 1,590 | 66.9 | 45.5 | 3 of 3 |
| ablate full | 32 | 1,275 | 1,395 | 65.8 | 45.8 | 6 of 6 |
| ablate no_gprefill | 32 | 1,280 | 1,395 | 66.1 | 45.7 | 6 of 6 |
| ablate no_prefix | 32 | 1,177 | 1,515 | 66.8 | 46.8 | 6 of 6 |
| ablate no_compile | 32 | 1,299 | 1,530 | 65.8 | 47.4 | 6 of 6 |
| ablate fused_attn | 32 | 1,232 | 1,395 | 65.6 | 46.2 | 6 of 6 |
<!-- repro-tables:end -->

## What the ablations say

- **The prefix cache is the largest piece.** Without it nanoserve serves
  0.714 of full at 32 and 0.879 at 8: 814.6 tokens per second at 32, against
  vLLM's 1,075.3 and 1,076.5 in the headline files. vLLM caches the shared
  preamble too, so the headline itself is where the two caches meet, and
  there nanoserve's cached path is the faster at 32.
- **torch.compile is worth 4.8% at 32 and 6.2% at 8.** Without it nanoserve
  serves 0.952 of full at 32 and 0.938 at 8, apart in both blocks. Compiling
  fuses the small ops between the GEMMs. Removing either it or the prefix
  cache would cost more than the 5% lead, so the lead rests on both.
- **Captured prefill does nothing measurable here.** 0.999 at 32 and 0.996 at
  8, ranges overlapping. The headline turned it on, and it can come off with
  no measurable cost on this workload. With the preamble cached, a request's
  prefill is a short suffix, or nothing when its whole prompt is cached, so
  there is little prefill left to capture.
- **The fused attention launch is faster, and it was off.** One launch per
  layer for rotary, the KV write and attention (`NANOSERVE_FUSED_ATTN=1`)
  serves 1.038 of full at 32 and 1.071 at 8, apart in both blocks. Its text
  is the same as full's in every run on 19 of 32 prompts at 8 and 17 of 32 at
  32. Full agrees with itself on only 23 and 18, so 17 is one below that ceiling, and
  at 8 the 19 sits further below 23 than the other configurations' 22 does.
  On every one of the 32 prompts, at both concurrencies, at least one of its
  texts is also one of full's. That is no sign of a wrong result, but no proof of a
  right one either; the kernel's own correctness tests cover that. It was not
  measured against vLLM. Applying its gain to the headline ratios would
  put nanoserve ahead at 32 and about level at 8, but that is arithmetic
  across files, not a measurement.

**Text.** Greedy fp16 decoding depends on batch composition, so no server or
configuration returns the same text for every prompt in every run at these
batch sizes. In the third table, "same text" counts the prompts whose output
was one and the same text across every run of both sides, and "a text in
common" the prompts where at least one text of one side is also one of the
other's. A configuration's agreement with itself is the most any comparison
with it can reach: a pair's same-text count cannot exceed either side's.

## GPU during the runs

- **Power-limited throughout.** In all 84 measured runs, of both servers, the
  only throttle reason seen is the software power cap (`sw_power_cap`). Mean
  power per group of runs is 65.6 to 67.9 W against the T4's 70 W limit. The
  mean SM clock is 1,177 to 1,375 MHz against a 1,590 MHz maximum.
- **Not thermal.** No run went above 47.5 °C, and no thermal reason appeared.
- **The servers run at different clocks under the same cap.** At 32, in the
  same headline files, vLLM averages 1,311 and 1,315 MHz and nanoserve 1,273
  and 1,288. Under the same power limit, nanoserve runs its SMs slightly slower
  and still serves more tokens. The gap holds with each run's lowest sample
  left out: 1,365 and 1,371 MHz for vLLM, 1,331 and 1,345 for nanoserve. Every ratio here is therefore a power-capped T4
  ratio. A card with power headroom could order the servers differently.
- **The 585 MHz minima look like idle samples (inferred).** In 83 of the 84
  runs the lowest SM clock sample is 585 MHz, the T4's idle clock. In 83 of 84
  exactly one sample has no power cap, and the sampler takes its first sample
  as the run starts. That fits the minimum being that first sample, before
  the load arrives. The per-sample readings are not stored, so this is an
  inference. The two exceptions are one vLLM run whose lowest sample was 690
  MHz, and one nanoserve run with two uncapped samples. The means above
  include those samples.

## Against the earlier session

The README's rerun session measured 1,111.9 and 1,115.1 tokens per second for
nanoserve against 1,061.9 and 1,063.2 for vLLM at 32. Here it is 1,132.7 and
1,131.5 against 1,075.3 and 1,076.5. These are absolute numbers from two
containers, with the sampler running here and not there. Both servers are 1%
to 2% faster in this one, and the ratios agree to two decimals (1.05 there, 1.053 and 1.051
here).

## Limits

- **One session.** One container and one card, with 3 runs per cell (6 pooled
  per ablation). The sandbox hides load and memory, so contention from other
  tenants cannot be ruled out. It would have to land on both blocks and both
  orders alike to fake these results.
- **One change at a time.** Each ablation changes one thing from full, which
  is not a factorial design, so interactions are not measured. For example,
  fused attention without the prefix cache was not run.
- **The fused-attention estimate against vLLM is not measured.** It is
  arithmetic across files.
- **The in-run sampler costs something.** It runs during every measured run,
  for both servers alike.
- **Power-capped T4 only.** None of this says how the servers compare on a
  card with power headroom.

## What is next

The fused attention launch should run against vLLM directly, in both orders.
The script's `headline_fused` part does that.

## Reproduce

```bash
python3 scripts/repro_t4.py   # on a CUDA box; about an hour on a T4
uv run python -m bench.repro_summary results/repro_t4 --fill docs/report.md
```
