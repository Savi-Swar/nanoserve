# The SM clock and the LoRA kernel's cost on a T4: what the committed runs say

Written on 2026-12-17 from files already in the repo. No session was run
for it and it changes no result: the roadmap row stays missed.

## The question

The row is 50 LoRA adapters at under 5% throughput cost. Two graphed T4
sessions missed it through the delta kernel: 5.5% with every row on a
different adapter (mixed_k) and 8.7% while hot-swapping (hotswap_k) in
[lora_graphs_t4.md](lora_graphs_t4.md), then 6.5% and 9.0% in
[lora_kdef_t4.md](lora_kdef_t4.md). In both, every arm ran at the card's
power cap and the kernel arms showed a lower SM clock than the plain model.
The second outcome ended on two readings it did not measure:

- (a) tokens/s does not fall in proportion to the clock, so dividing by the
  clock over-corrects;
- (b) the kernel arms draw more power per cycle, so their lower clock is the
  kernel's own cost on this card and no adjustment is owed.

## Method

`bench/lora_clock_summary.py` reads the three committed study files (the two
graphed studies, 30 and 35 timed runs, and the first session's eager study,
18) and writes [summary.json](../results/lora_clock/summary.json). A test
holds every number below to that file.

A run's clock is the mean of the SM clock samples `GpuWatch` took around it;
a condition's clock is the mean over its five runs, as in the two outcomes.
A round is one pass of the rotation: one run of every condition.

- **Elasticity**: the least-squares slope of log tokens/s on log clock, six
  ways (the table below), each with all runs and with run 0 dropped, and
  each with the lowest and highest value over leaving one run out (one round
  where a fit spans several conditions).
- **The clock by arm**: each kernel arm's run against the plain model's and
  against its two-matmul arm's in the same round: clock, power, mW per MHz.
- **Adjusted cost**: `1 - (tps / tps_base) * (mhz_base / mhz) ** beta`, at
  beta 0 (the measured cost), at four fitted elasticities and at 1 (the
  proportional adjustment of the second outcome).

## First, what a run's clock samples cover

The watch starts before the state's graph capture and stops after the timed
part, and its samples are at least 0.5 s apart. The timed part lasts
batch x max_tokens / tokens/s, so a run with n samples has at least
n - floor(timed / 0.5) - 1 of them outside it.

| arm | samples per run | timed part | samples outside it, at least |
| --- | --- | --- | --- |
| plain model | 12 to 13 | 3.4 to 4.0 s | 4 to 5 |
| two-matmul arms | 11 to 13 | 4.6 to 5.5 s | 1 to 2 |
| kernel arms | 9 to 10 | 3.7 to 4.4 s | 0 to 1 |

Of the three, the plain model's window clock is the weakest stand-in for
its timed part's clock: a third or more of each of its runs' samples fall
outside it. With that many samples
free to sit anywhere between the window's lowest and highest clock, the
timed part's own mean clock is only bounded, and the bounds do not put the
plain model's above the kernel arm's in any of the 25 paired rounds (0 of
25). Against the two-matmul arm they do in 18 of 25, at the fewest outside
samples each run can have, and that is the best case: with one more outside
sample in each kernel run it is 7 of 25, with one more in both runs 2 of
25, and with two more in both 0 of 25. One more is plausible: a kernel
run's capture, and the hot-swap arm's adapter restore, both fall inside
its window. Every fit below
uses these window clocks.

## 1. Elasticity of tokens/s to the clock

| fit | fits | all runs | run 0 dropped |
| --- | --- | --- | --- |
| one condition in one session | 13 | 0.30 to 1.03 (0.20 to 1.16) | 0.20 to 0.54 (-6.89 to 2.04) |
| one condition, both sessions, an intercept per session | 7 | 0.31 to 0.62 (0.25 to 0.90) | 0.25 to 0.46 (0.17 to 0.72) |
| every condition, an intercept per session and condition | 1 | 0.49 (0.39 to 0.51) | 0.31 (0.24 to 0.35) |
| the same, and an intercept per round | 1 | 0.27 (0.23 to 0.32) | 0.28 (0.20 to 0.34) |
| between the sessions, one condition | 6 | 0.47 to 0.66 (0.45 to 0.71) | 0.44 to 0.67 (0.42 to 0.73) |
| an arm against a reference arm, between the sessions | 4 | 0.01 to 0.17 (-0.12 to 0.23) | -0.03 to 0.14 (-0.31 to 0.17) |

In brackets, the leave-one-out range. The first row reproduces the second
outcome's 0.31 to 1.03 for its session.

No single elasticity is supported. The estimates run from 0.01 to 0.66 and
depend on which clock variation identifies them, and the leave-one-out
ranges of the within-round fit and of the between-session fits do not meet.

- Run to run inside a session, with the warm-up taken out by an intercept
  per round, the slope is 0.27. Dropping run 0 instead gives 0.31. Fits of
  one condition on four runs are not usable: their leave-one-out range is
  -6.89 to 2.04. A clock that is a mean of 9 to 13 samples, some of them
  from the capture, is a noisy regressor, and noise in a regressor pulls a
  slope toward zero, so these are more likely too low than too high
  (inference).
- Between the sessions the card ran slower in every arm and tokens/s fell
  with a slope of 0.47 to 0.66. That is one difference between two sessions
  per condition: anything else that differed between them (the commit, the
  host) is counted as the clock (inference: the direction of that error is
  unknown).
- The last row asks what an arm's own clock gap moved. Between the sessions
  mixed_k's gap to the plain model grew from 5.4% to 11.2% and hotswap_k's
  from 5.4% to 10.4%, while their costs moved from 5.5% to 6.5% and from
  8.7% to 9.0%: slopes of 0.17 and 0.06. Against their two-matmul arms the
  gaps grew from 5.1% to 9.7% and from 8.4% to 11.6% while the kernel stayed
  1.295 then 1.293 times as fast, and 1.284 then 1.284: slopes of 0.02 and
  0.01. What is common to a session cancels in these, and the leave-one-out
  range, -0.12 to 0.23, includes zero.

Every estimate but one is below 1, so reading (a) holds as far as it goes:
the proportional adjustment over-corrects. The exception, 1.03, is one
condition in one session, and falls to 0.28 without run 0.

## 2. Do the kernel arms clock lower at the same power?

| session | arm | tokens/s | clock, MHz | power, W | mW per MHz |
| --- | --- | --- | --- | --- | --- |
| first | base | 1,147.0 | 1,322 | 61.2 | 46.4 |
| first | idle | 878.2 | 1,370 | 63.1 | 46.1 |
| first | mixed | 837.1 | 1,318 | 62.6 | 47.6 |
| first | hotswap | 815.6 | 1,367 | 62.9 | 46.1 |
| first | mixed_k | 1,083.7 | 1,251 | 63.3 | 50.6 |
| first | hotswap_k | 1,047.4 | 1,251 | 67.0 | 53.6 |
| second | base | 1,062.0 | 1,176 | 63.9 | 54.6 |
| second | idle | 810.5 | 1,206 | 63.7 | 52.9 |
| second | mixed | 767.5 | 1,156 | 64.1 | 55.5 |
| second | hotswap | 753.0 | 1,192 | 64.7 | 54.3 |
| second | idle_k | 1,016.3 | 1,082 | 64.7 | 59.9 |
| second | mixed_k | 992.5 | 1,045 | 64.7 | 62.0 |
| second | hotswap_k | 966.6 | 1,054 | 64.3 | 61.2 |

As sampled, yes, in every round. A kernel arm's clock is below the plain
model's in 25 of 25 paired rounds and below its two-matmul arm's in 25 of
25, and in 10 of 10 rounds every kernel arm is below every other arm (if the
arms of a round were exchangeable, a chance of 1 in 759,375 in the first
session and 1 in 52,521,875 in the second). It does not track the warm-up:
the rotation moves the arms through the session, and in the 27 pairs whose
temperatures are within 1 C the kernel arm is lower in 27. It does not track
the arm that ran before: the rotation keeps the order, so the plain model
follows a kernel arm in every round but the first and still reads high, and
the first kernel arm follows a two-matmul arm in every round and still reads
low. It is not one idle-clock sample: without each run's lowest and highest
sample it is lower in 50 of 50. Power differs little across arms (59 to 70 W per run in the
first session, 60 to 66 W in the second; the kernel arm drew more in 32 of
50 pairs), so its mW per MHz is higher in 49 of 50.

That is evidence for reading (b), not proof. At a fixed cap a lower clock at
equal watts is what an arm that draws more per cycle would show, but watts
per MHz at the cap is the clock gap restated, not a second measurement, and
the samples mix the capture with the timed part. Against the two-matmul
arms the gap survives the bounds above in 18 of 25 rounds at best, and in
7, 2 or 0 of 25 with one or two more outside samples. Against the plain
model, the arm the cost is measured from, it survives in none: the files do
not show that the plain model's timed part ran at a higher clock than the
kernel's.

The eager study does not help. No eager run was below the cap
(`sw_power_cap` in 18 of 18, in 12% to 85% of a run's samples), though all
ran near the top clock, 1,536 to 1,577 MHz. There the kernel arms drew less
per MHz than the plain model and than their two-matmul arms in 12 of 12
pairs (condition means: 40.2 to 40.9 mW per MHz against 41.8 to 43.3). An eager step waits on
Python between launches, so this says little about a replayed graph.

## 3. The cost adjusted for clock, across the fitted elasticities

| session | arm | measured | 0.17 | 0.27 | 0.49 | 0.66 | 1 | beta for 5% | beta for 0% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| first | mixed_k | 5.5% | 4.6% | 4.1% | 2.9% | 2.0% | 0.2% | 0.10 | 1.03 |
| first | hotswap_k | 8.7% | 7.8% | 7.3% | 6.2% | 5.3% | 3.5% | 0.72 | 1.65 |
| second | idle_k | 4.3% | 2.9% | 2.1% | 0.3% | -1.1% | -4.0% | -0.09 | 0.53 |
| second | mixed_k | 6.5% | 4.6% | 3.5% | 0.9% | -1.1% | -5.2% | 0.14 | 0.57 |
| second | hotswap_k | 9.0% | 7.2% | 6.2% | 3.9% | 2.1% | -1.5% | 0.39 | 0.86 |

The columns are beta: 0.17 the larger slope of an arm's own gap against the
plain model, 0.27 the within-round fit, 0.49 the fit without round
intercepts, 0.66 the largest between-session slope, 1 the proportional
adjustment.

Under reading (a), with the lower clock an outside cause, both row arms come
under 5% in both sessions only from a beta of 0.72. That is above every fit
across conditions and above the largest between-session slope (0.66, whose
leave-one-out range reaches 0.71, or 0.73 with run 0 dropped): at 0.66
hotswap_k is still at 5.3% in the first session. And any beta above 0.53
gives an arm of the second session a cost below zero, which adapters cannot
have. No beta does both. Taken alone, mixed_k is under 5% from a beta of
0.10 and 0.14.

Under reading (b) none of these columns applies: the clock is part of what
the kernel costs on this card, and the measured column is the answer. The
same holds if the gap to the plain model is not in the timed part at all,
which section 1's last row and the bounds both allow: then there is nothing
to adjust for.

By round, measured, hotswap_k costs 7.2% to 10.8% in the first session and
7.6% to 12.0% in the second, and mixed_k 4.0% to 7.4% and 5.4% to 9.3%. The
first round is the highest for every kernel arm in both sessions: the plain
model runs first in it, on the coldest card.

## What this shows

- The proportional adjustment is not supported: tokens/s moves less than
  the clock in every fit that is not confounded with the warm-up.
- The kernel arms' lower sampled clock comes with the arm, in every round of
  both sessions, at about the same power. An outside cause that follows the
  kernel arms through a rotation is hard to construct (inference).
- Nothing here brings the row under 5%. Measured, it is missed, and
  hotswap_k is over 5% in every round of both sessions. Adjusted at any
  fitted elasticity, hotswap_k stays over 5% in the first session.

## What it cannot show

- Whether the plain model's timed part ran at a higher clock than the kernel
  arms'. The summaries keep a mean, a minimum and a maximum per window, and
  a third or more of the plain model's samples fall outside its timed part.
- Whether the kernel draws more power per cycle. Nothing here reads an arm's
  power at a clock the cap did not choose.
- One elasticity. Three sources of clock variation give three answers, and
  the one that matters for an adjustment, an arm's own gap, gives the
  smallest and includes zero.
- Which of the between-session differences is the clock's.

As I read it (inference): against the two-matmul arms the kernel arms' lower
sampled clock comes with the arm, in 25 of 25 rounds, which is what (b)
predicts; the bounds keep it in the timed part in 18 of those rounds at
best. Against
the plain model it is not established and may be an effect of what the
samples cover. An outside cause, the one case in which an adjustment would
be owed, is the least supported of the three. The measured costs stand.

This qualifies the first outcome's reading that the clock gap "most likely
raised the kernel arms' costs" ([lora_graphs_t4.md](lora_graphs_t4.md),
its outcome's power-cap item): against the plain model, the files do not
establish the gap in the timed part.

## What would settle it

One session that logs every clock and power sample with its time and whether
it fell in the capture or the timed part, with the seven conditions run once
at the cap and once at a clock pinned below it: an arm's watts at the same
clock is reading (b) measured.
