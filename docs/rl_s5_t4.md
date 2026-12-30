# RL session 5: session 4 on a model that boxes its answers (two T4s)

Session 4 (docs/rl_s4_t4.md) asked whether RL teaches Qwen2.5-0.5B to know
the answer earlier or only to write it out better. Its verdict was "mixed":
part 2 read "no shift" and part 3's deciding window sat in the first half.
But its retrain of seed 0 put only 0.230 of its step-100 GSM8K answers in a
`\boxed{}`. Session 2's seed 0, the same seed and configuration, put 0.961
there, at nearly the same accuracy (0.529 against 0.527). So session 4's
parts describe a model that did not learn session 2's answer format, and
that may not be the model "writes the answer out better" was about.

**This session's question: does a retrain under session 2's evaluation
schedule take up the boxed format, and if so, do session 4's three parts
read the same on it?**

**The limit, up front:** one run cannot tell the evaluation schedule apart
from chance. GPU training is not bitwise repeatable, so a retrain that
boxes is consistent with the schedule mattering and with run-to-run
nondeterminism alone; one that does not box shows the schedule was not
enough.

The kernel is `scripts/kaggle_rl_s5.py`, run once, pinned to one commit.
The scorer is `bench/rl_s5_summary.py`, pushed with this prediction and
frozen with it. It runs session 4's scorer unchanged on the session's raw
files and adds this session's items.

## Why the schedule

Besides the saved checkpoint, session 4's retrain differed from session 2's
seed 0 in one setting: it evaluated at steps 0 and 100 only, on GSM8K
alone. Session 2 evaluated GSM8K and MATH-500 at steps 0, 25, 50, 75 and
100. Session 2's seed 0 had its boxed rate rise from 0.232 at step 25 to
0.945 at step 50, and its three seeds ended at 0.961, 0.934 and 0.967.
Session 4's training completions grew shorter from about step 30, where
session 2's grew longer: over steps 90 to 99 they averaged 185 tokens
against 258.

The evaluations sit between steps and do not train, so no mechanism is
known by which they would change training. GPU training is also not
bitwise repeatable (session 4, item 2). This session restores the schedule;
it cannot tell the two causes apart (see "Limits").

## The setup

As session 4, with one change:

- **The retrain:** session 2's seed-0 run with its evaluation schedule:
  greedy GSM8K test (1,319 problems) and MATH-500 at steps 0, 25, 50, 75 and
  100. The step-100 policy is saved in fp32 to /tmp, as in session 4. The
  kernel's `rl.run train` arguments are session 2's, plus `--save-at 100
  --save-dtype fp32 --save-dir /tmp/ckpt` and the deadline.
- **The dry part and the three analysis parts:** unchanged from session 4,
  the same code and arguments. The probe and patch parts read GSM8K at
  steps 0 and 100 only, as before.
- **Hardware, model, data:** as sessions 2 and 4.

## The prediction (frozen with bench/rl_s5_summary.py)

**Items:**

1. **The session ran as planned:** every check of session 4's item 1, and
   all ten evaluations of session 2's schedule present once, each over its
   full set (1,319 GSM8K problems, 500 MATH-500).
2. **The retrain lands where session 2's seeds did:** step-100 GSM8K within
   [0.49, 0.57], session 4's band.
3. **The retrain boxes its answers:** its step-100 GSM8K boxed rate is at
   least 0.5. Session 2's three seeds, under this schedule, all ended above
   0.93; session 4, without it, ended at 0.230.
4. **Part 2 reads as in session 4:** "no shift". The weights moved by at
   most 0.135% in session 4, so the residual stream at the end of the
   prompt should barely change whatever the format.
5. **Part 3 reads as in session 4:** the best window at the first width that
   recovers half starts in the first half (before layer 12). In session 4
   single middle layers (3 to 11) recovered the most and late ones (16 to
   22) the least; a format learned on top of the same small weight change
   should not move that.

**Verdict:**

- **"session 4's answer holds on a boxed model":** items 3, 4 and 5 hold.
- **"the format changes the answer":** item 3 holds and item 4 or 5 does
  not (part 2 reads "earlier" or "later", or part 3 reads "second half" or
  "no width reached half").
- **"format not reproduced":** item 3 fails. Parts 1 to 3 are still run and
  reported, and they describe a second model without the format.
- **"not measured":** item 1 fails, or part 2 or part 3 has no reading.

**Predicted verdict: "session 4's answer holds on a boxed model."** Items 1
to 5 hold.

Reported with the verdict whatever it is:

- session 4's ten items and its verdict, as session 4's scorer gives them
  on this run;
- the boxed rate and both sets' accuracy at every evaluation;
- every figure session 4 reported, beside session 4's own.

## Budget

- **Expected, about 2.6 to 3.7 h:**
  - setup, tests and the dry part: about 5 min in session 4;
  - the retrain: session 2's train parts took 120.5 to 130.9 min with these
    ten evaluations (about 8 min of them);
  - parts 1 and 2: about 6 min in session 4;
  - part 3: 29 min in session 4, which stopped at width 3. A wider first
    window means more layer sets: up to about 75 min.
- **Caps:** setup 20 min, tests 8, dry 10, train 155 (training stops itself
  at 145 min, leaving room for the last evaluation; with the ten
  evaluations that allows steps averaging about 82 s), part 1 10, part 2 40, part 3 90 (it stops starting
  layer sets 5 min before its cap). Each part's cap is cut to what is left
  of the session's 4.0 h (14,400 s), so part 3 gets whatever training
  leaves.
- **The week:** nanoserve's share for the week of 12-26 has at most 10.56 h
  used. At the hard stop (14,460 s, 4.02 h) this session brings it to at
  most 14.58 of 15 h. The ledger row is logged before the push.

## Limits

- **One run cannot separate the schedule from chance.** If the retrain
  boxes, that is consistent with the schedule mattering and with GPU
  nondeterminism alone. If it does not, the schedule was not enough.
- **One seed, one model, one task,** as in session 4.
- **The format item is a threshold.** A boxed rate between session 4's
  0.230 and session 2's 0.934 to 0.967 counts by which side of 0.5 it falls.
- Session 4's limits on what the probe and patching measure carry over
  unchanged.

## The outcome (2026-12-30)

Run on Kaggle's two T4s on 2026-12-30, once, at the pinned commit
dde8ff0892c7a166e832a94f85c7082b71293dec (tag rl-s5-pin), merged with
this prediction in PR 140.

- **results/rl_s5_t4/:** the session's raw output, equal to its bundle,
  plus the kernel log.
- **results/rl_s5_t4/summary.json:** the frozen scorer's output; the
  scorer's bytes are the pin's.

**Verdict: "session 4's answer holds on a boxed model."** All five items hold,
the predicted verdict. The retrain put 0.967 of its step-100 GSM8K answers in a `\boxed{}`
(session 4: 0.230); part 2 reads "no shift" and part 3's best window at w
starts at layer 5, in the first half. Session 4's own scorer gives
"mixed" on this run, as on session 4's: its items 8 and 9 fail again.

Layers are numbered 0 to 23. Part 2's positions count from the embedding
output, position 0; position k is the output of layer k − 1.

| Item | Measured | Band or rule | Holds |
|---|---|---|---|
| 1. The session ran as planned | every check of session 4's item 1 (the pinned commit, clean; two T4s; 243 tests passed; the dry part, the train part (100 steps, the checkpoint saved) and the three analysis parts each rc 0; 200 probe records; part 3 stopped "done"); all ten evaluations present once, each over its full set (1,319 GSM8K problems, 500 MATH-500) | every check | yes |
| 2. The retrain lands where session 2's seeds did | step-100 GSM8K 0.519 (95% interval 0.492 to 0.544) | 0.49 to 0.57 | yes |
| 3. The retrain boxes its answers | step-100 GSM8K boxed rate 0.967; session 4: 0.230 | at least 0.5 | yes |
| 4. Part 2 reads as in session 4 | "no shift": L90 at position 13 (base) and 13 (trained), shift 0, interval -2 to +1 | "no shift" | yes |
| 5. Part 3 reads as in session 4 | "first half": half reached at w = 2; the best window is layers 5 to 6 (recovery 0.506) | the best window starts before layer 12 | yes |

**Every evaluation.** Greedy, over the full sets (1,319 GSM8K problems,
500 MATH-500); the boxed rate is the share of answers in a `\boxed{}`.
Session 2's seed 0, the same seed and configuration, is beside.

| Step | GSM8K | GSM8K boxed | MATH-500 | MATH-500 boxed | Session 2's seed 0: GSM8K | Session 2's seed 0: GSM8K boxed |
|---|---|---|---|---|---|---|
| 0 | 0.381 | 0.086 | 0.168 | 0.440 | 0.381 | 0.086 |
| 25 | 0.461 | 0.985 | 0.230 | 0.734 | 0.482 | 0.232 |
| 50 | 0.517 | 0.945 | 0.226 | 0.482 | 0.531 | 0.945 |
| 75 | 0.550 | 0.982 | 0.260 | 0.530 | 0.531 | 0.946 |
| 100 | 0.519 | 0.967 | 0.256 | 0.542 | 0.527 | 0.961 |

**Session 4's ten items on this run.** Session 4's scorer, unchanged, on this
session's raw files gives "mixed": 8 items hold, and items 8 and 9 do not,
as in session 4 ("mixed", items 8 and 9).

| Item | This run | Session 4 | Band or rule | Holds (this run; session 4) |
|---|---|---|---|---|
| 1. The session ran as planned | 243 tests passed; every part rc 0; 200 probe records; part 3 stopped "done" | 210 tests passed; every part rc 0; 200 probe records; part 3 stopped "done" | every check | yes; yes |
| 2. The retrain lands where session 2's seeds did | step-100 GSM8K 0.519 (95% interval 0.492 to 0.544) | step-100 GSM8K 0.529 (95% interval 0.503 to 0.556) | 0.49 to 0.57 | yes; yes |
| 3. Part 1, the change is spread | top-quarter share 0.293 (layers 3, 12, 13, 20, 22 and 23) | top-quarter share 0.292 (layers 3, 12, 13, 16, 20 and 22) | 0.26 to 0.36 | yes; yes |
| 4. Part 2 finds signal | base: lower end 0.713 at position 15, against the controls' best 0.526; trained: 0.726 at position 16, against 0.553 | base: lower end 0.713 at position 15, against the controls' best 0.526; trained: 0.738 at position 16, against 0.517 | above every shuffle's best | yes; yes |
| 5. Part 2 reads "no shift" | L90 at position 13 (base) and 13 (trained): shift 0, interval -2 to +1; 0 resamples dropped | L90 at position 13 (base) and 14 (trained): shift +1, interval -2 to +1; 0 resamples dropped | "no shift" | yes; yes |
| 6. Part 3's anchors are valid | the trained model whole solves 0.972 of the 289 newly solved problems; the base anchor 0.035 | the trained model whole solves 0.990 of the 291 newly solved problems; the base anchor 0.024 | at least 0.95; at most 0.05 | yes; yes |
| 7. The decoder layers carry the change | all 24 layers recover 0.915 | all 24 layers recover 0.972 | at least 0.85 | yes; yes |
| 8. No single layer, and no handful, decides it | w = 2 | w = 3 | 4 to 12 | no; no |
| 9. The deciding window is late | the best window at w is layers 5 to 6 | the best window at w is layers 10 to 12 | starts at layer 12 or later | no; no |
| 10. The window beats chance | 0.506, against 8 random sets of 2 layers at 0.207 to 0.469 | 0.534, against 8 random sets of 3 layers at 0.377 to 0.477 | above all 8 | yes; yes |

**The retrain against session 2's seed 0 and session 4.** All three evaluate the
same base model at step 0: GSM8K 0.381, identical problem by problem.
At step 100 this retrain scores 0.519, against 0.527 (session 2's seed 0)
and 0.529 (session 4); it agrees with them on correctness for 997 and 978
of the 1,319 problems. Its newly solved set has 289 problems (300 and 291), and
106 went the other way (107 and 95).

**Part 1, which layers moved.** Relative change ||W100 − W0|| / ||W0||, in
units of 10⁻⁴; rank 1 moved most. Session 4's figures are beside.

| Layer | Rank | Both blocks | Attention | MLP | Session 4: rank | Session 4: both blocks | Session 4: attention | Session 4: MLP |
|---|---|---|---|---|---|---|---|---|
| 0 | 24 | 2.62 | 0.82 | 15.15 | 24 | 2.79 | 0.89 | 16.12 |
| 1 | 22 | 5.24 | 1.93 | 15.56 | 22 | 5.59 | 2.04 | 16.62 |
| 2 | 21 | 7.43 | 2.91 | 15.33 | 21 | 7.94 | 3.08 | 16.40 |
| 3 | 6 | 12.35 | 6.49 | 15.57 | 4 | 13.24 | 6.83 | 16.74 |
| 4 | 13 | 11.79 | 5.90 | 15.53 | 13 | 12.50 | 6.20 | 16.48 |
| 5 | 7 | 12.31 | 6.55 | 15.46 | 7 | 13.04 | 6.96 | 16.37 |
| 6 | 8 | 12.29 | 6.27 | 15.81 | 9 | 12.92 | 6.54 | 16.63 |
| 7 | 20 | 10.79 | 5.02 | 15.73 | 20 | 11.29 | 5.24 | 16.46 |
| 8 | 23 | 3.97 | 1.43 | 15.62 | 23 | 4.16 | 1.50 | 16.35 |
| 9 | 19 | 10.89 | 4.97 | 16.04 | 19 | 11.42 | 5.08 | 16.88 |
| 10 | 12 | 12.08 | 6.02 | 16.01 | 11 | 12.69 | 6.30 | 16.83 |
| 11 | 16 | 11.53 | 5.25 | 16.48 | 15 | 12.24 | 5.44 | 17.56 |
| 12 | 5 | 12.40 | 6.23 | 16.16 | 3 | 13.24 | 6.70 | 17.24 |
| 13 | 2 | 12.80 | 6.72 | 16.30 | 1 | 13.51 | 7.07 | 17.21 |
| 14 | 10 | 12.18 | 6.22 | 15.89 | 8 | 13.03 | 6.59 | 17.01 |
| 15 | 15 | 11.65 | 6.06 | 15.31 | 14 | 12.46 | 6.28 | 16.44 |
| 16 | 11 | 12.12 | 6.66 | 15.08 | 6 | 13.05 | 6.94 | 16.32 |
| 17 | 14 | 11.78 | 6.29 | 14.90 | 10 | 12.79 | 6.64 | 16.26 |
| 18 | 17 | 11.15 | 5.76 | 14.92 | 17 | 11.99 | 6.13 | 16.07 |
| 19 | 18 | 11.02 | 5.68 | 14.65 | 18 | 11.75 | 6.01 | 15.64 |
| 20 | 4 | 12.52 | 7.68 | 14.53 | 5 | 13.13 | 7.84 | 15.31 |
| 21 | 9 | 12.21 | 7.06 | 14.54 | 12 | 12.56 | 7.15 | 14.98 |
| 22 | 1 | 13.25 | 8.95 | 14.62 | 2 | 13.42 | 8.96 | 14.83 |
| 23 | 3 | 12.54 | 7.11 | 15.05 | 16 | 12.23 | 7.07 | 14.64 |

In the same units, the embedding moved 7.98 (session 4: 6.92) and the final norm
0.04 (0.04). Layers 0, 1, 2 and 8 moved least (2.62, 5.24, 7.43, 3.97;
session 4: layers 0, 1, 2 and 8); the other 20 lie between 10.79 and 13.25
(11.29 and 13.51). The MLP blocks moved 14.53 to 16.48
(14.64 to 17.56); the attention blocks from 0.82 at layer 0 to
8.95 at layer 22 (0.89 at layer 0 to 8.96 at layer 22).

**Part 2, every position.** AUC of the out-of-fold probe scores, with 95%
intervals from the paired bootstrap; the controls are the three shuffles'
AUCs. The base columns are the same in both sessions: the same base
model, problems and labels gave the same base AUCs, intervals and
controls at every position. Session 4's trained columns are beside.

| Position | Base AUC | Trained AUC | Trained − base | Controls, base | Controls, trained | Session 4: trained AUC | Session 4: trained − base | Session 4: controls, trained |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.477 (0.445 to 0.507) | 0.462 (0.429 to 0.493) | -0.015 (-0.059 to +0.030) | 0.454 / 0.496 / 0.489 | 0.471 / 0.476 / 0.467 | 0.478 (0.448 to 0.509) | +0.001 (-0.050 to +0.052) | 0.463 / 0.455 / 0.475 |
| 1 | 0.647 (0.617 to 0.676) | 0.637 (0.607 to 0.666) | -0.009 (-0.043 to +0.025) | 0.470 / 0.506 / 0.494 | 0.489 / 0.487 / 0.522 | 0.679 (0.651 to 0.708) | +0.033 (+0.000 to +0.067) | 0.441 / 0.494 / 0.487 |
| 2 | 0.649 (0.618 to 0.679) | 0.638 (0.609 to 0.667) | -0.011 (-0.046 to +0.024) | 0.501 / 0.508 / 0.486 | 0.493 / 0.501 / 0.535 | 0.685 (0.657 to 0.712) | +0.036 (+0.003 to +0.070) | 0.495 / 0.493 / 0.502 |
| 3 | 0.659 (0.628 to 0.687) | 0.644 (0.614 to 0.673) | -0.015 (-0.049 to +0.021) | 0.508 / 0.501 / 0.478 | 0.504 / 0.470 / 0.519 | 0.690 (0.661 to 0.718) | +0.031 (-0.001 to +0.065) | 0.486 / 0.517 / 0.512 |
| 4 | 0.663 (0.633 to 0.692) | 0.648 (0.618 to 0.677) | -0.015 (-0.049 to +0.021) | 0.502 / 0.504 / 0.525 | 0.527 / 0.505 / 0.511 | 0.691 (0.662 to 0.720) | +0.028 (-0.003 to +0.061) | 0.493 / 0.507 / 0.513 |
| 5 | 0.665 (0.636 to 0.694) | 0.646 (0.616 to 0.676) | -0.019 (-0.054 to +0.015) | 0.504 / 0.525 / 0.501 | 0.522 / 0.510 / 0.539 | 0.690 (0.660 to 0.717) | +0.024 (-0.009 to +0.055) | 0.485 / 0.479 / 0.505 |
| 6 | 0.666 (0.636 to 0.694) | 0.658 (0.628 to 0.687) | -0.008 (-0.043 to +0.026) | 0.500 / 0.509 / 0.492 | 0.508 / 0.500 / 0.533 | 0.696 (0.667 to 0.723) | +0.030 (-0.004 to +0.063) | 0.484 / 0.459 / 0.485 |
| 7 | 0.670 (0.640 to 0.698) | 0.664 (0.635 to 0.694) | -0.006 (-0.039 to +0.030) | 0.501 / 0.502 / 0.519 | 0.508 / 0.496 / 0.510 | 0.700 (0.671 to 0.726) | +0.030 (-0.002 to +0.063) | 0.492 / 0.450 / 0.477 |
| 8 | 0.669 (0.639 to 0.697) | 0.659 (0.630 to 0.689) | -0.009 (-0.043 to +0.026) | 0.512 / 0.492 / 0.503 | 0.499 / 0.488 / 0.494 | 0.699 (0.669 to 0.726) | +0.031 (-0.004 to +0.064) | 0.484 / 0.478 / 0.486 |
| 9 | 0.670 (0.641 to 0.698) | 0.655 (0.626 to 0.685) | -0.015 (-0.049 to +0.020) | 0.515 / 0.480 / 0.485 | 0.495 / 0.491 / 0.481 | 0.705 (0.677 to 0.732) | +0.035 (+0.002 to +0.066) | 0.485 / 0.494 / 0.482 |
| 10 | 0.671 (0.642 to 0.700) | 0.657 (0.629 to 0.686) | -0.014 (-0.049 to +0.020) | 0.520 / 0.487 / 0.477 | 0.488 / 0.487 / 0.481 | 0.705 (0.676 to 0.732) | +0.033 (+0.000 to +0.066) | 0.479 / 0.495 / 0.474 |
| 11 | 0.681 (0.651 to 0.709) | 0.705 (0.677 to 0.734) | +0.025 (-0.009 to +0.059) | 0.516 / 0.490 / 0.482 | 0.483 / 0.482 / 0.513 | 0.723 (0.694 to 0.749) | +0.042 (+0.010 to +0.073) | 0.503 / 0.486 / 0.480 |
| 12 | 0.690 (0.662 to 0.718) | 0.707 (0.679 to 0.735) | +0.017 (-0.016 to +0.052) | 0.495 / 0.490 / 0.482 | 0.475 / 0.475 / 0.542 | 0.725 (0.696 to 0.752) | +0.035 (+0.001 to +0.068) | 0.480 / 0.495 / 0.489 |
| 13 | 0.719 (0.691 to 0.745) | 0.743 (0.715 to 0.769) | +0.024 (-0.009 to +0.058) | 0.496 / 0.493 / 0.481 | 0.494 / 0.497 / 0.553 | 0.737 (0.709 to 0.763) | +0.018 (-0.014 to +0.051) | 0.494 / 0.502 / 0.481 |
| 14 | 0.716 (0.688 to 0.743) | 0.726 (0.696 to 0.753) | +0.009 (-0.024 to +0.045) | 0.494 / 0.491 / 0.497 | 0.508 / 0.516 / 0.522 | 0.758 (0.731 to 0.782) | +0.042 (+0.009 to +0.073) | 0.488 / 0.482 / 0.489 |
| 15 | 0.741 (0.713 to 0.768) | 0.737 (0.710 to 0.765) | -0.004 (-0.036 to +0.029) | 0.493 / 0.497 / 0.492 | 0.539 / 0.489 / 0.500 | 0.764 (0.738 to 0.789) | +0.023 (-0.009 to +0.054) | 0.500 / 0.477 / 0.480 |
| 16 | 0.730 (0.703 to 0.757) | 0.752 (0.726 to 0.779) | +0.022 (-0.011 to +0.056) | 0.518 / 0.515 / 0.501 | 0.534 / 0.526 / 0.501 | 0.765 (0.738 to 0.789) | +0.034 (+0.001 to +0.066) | 0.484 / 0.471 / 0.485 |
| 17 | 0.725 (0.697 to 0.752) | 0.750 (0.724 to 0.777) | +0.026 (-0.008 to +0.059) | 0.526 / 0.491 / 0.493 | 0.533 / 0.511 / 0.490 | 0.759 (0.732 to 0.784) | +0.034 (+0.001 to +0.066) | 0.503 / 0.500 / 0.472 |
| 18 | 0.719 (0.690 to 0.746) | 0.751 (0.724 to 0.777) | +0.032 (-0.001 to +0.065) | 0.493 / 0.496 / 0.506 | 0.537 / 0.480 / 0.501 | 0.761 (0.733 to 0.785) | +0.042 (+0.008 to +0.074) | 0.506 / 0.498 / 0.462 |
| 19 | 0.714 (0.684 to 0.741) | 0.750 (0.722 to 0.777) | +0.036 (+0.003 to +0.070) | 0.508 / 0.521 / 0.513 | 0.526 / 0.490 / 0.500 | 0.759 (0.732 to 0.784) | +0.045 (+0.012 to +0.078) | 0.496 / 0.499 / 0.469 |
| 20 | 0.714 (0.684 to 0.740) | 0.746 (0.718 to 0.772) | +0.033 (-0.001 to +0.066) | 0.498 / 0.515 / 0.501 | 0.526 / 0.481 / 0.500 | 0.762 (0.735 to 0.786) | +0.048 (+0.015 to +0.082) | 0.491 / 0.483 / 0.459 |
| 21 | 0.698 (0.670 to 0.727) | 0.748 (0.720 to 0.774) | +0.049 (+0.015 to +0.083) | 0.476 / 0.500 / 0.499 | 0.516 / 0.474 / 0.502 | 0.761 (0.735 to 0.787) | +0.063 (+0.029 to +0.096) | 0.506 / 0.474 / 0.476 |
| 22 | 0.680 (0.650 to 0.709) | 0.746 (0.720 to 0.773) | +0.067 (+0.031 to +0.102) | 0.471 / 0.494 / 0.503 | 0.518 / 0.483 / 0.485 | 0.765 (0.738 to 0.790) | +0.085 (+0.050 to +0.120) | 0.499 / 0.476 / 0.483 |
| 23 | 0.677 (0.647 to 0.706) | 0.746 (0.719 to 0.773) | +0.069 (+0.034 to +0.104) | 0.454 / 0.519 / 0.497 | 0.529 / 0.473 / 0.494 | 0.759 (0.733 to 0.785) | +0.082 (+0.048 to +0.117) | 0.499 / 0.464 / 0.476 |
| 24 | 0.666 (0.636 to 0.696) | 0.746 (0.719 to 0.774) | +0.080 (+0.044 to +0.116) | 0.466 / 0.506 / 0.492 | 0.543 / 0.480 / 0.483 | 0.757 (0.730 to 0.783) | +0.092 (+0.056 to +0.126) | 0.509 / 0.503 / 0.489 |

**Part 3, every width and every random set.** Recovery over this run's
289 newly solved problems; the base anchor solves 10, the trained model 281
(session 4: 291 problems; 7 and 288). This run stopped at width 2.

| Width | Windows | Best window | Best recovery | Median recovery | Session 4: best window | Session 4: best recovery | Session 4: median recovery |
|---|---|---|---|---|---|---|---|
| 1 | 24 | layer 7 | 0.395 | 0.245 | layer 6 | 0.413 | 0.238 |
| 2 | 23 | layers 5 to 6 | 0.506 | 0.380 | layers 10 to 11 | 0.480 | 0.349 |
| 3 | not run | | | | layers 10 to 12 | 0.534 | 0.381 |

| Random set | Layers | Recovery | Session 4: layers | Session 4: recovery |
|---|---|---|---|---|
| 1 | 12, 13 | 0.380 | 1, 12, 13 | 0.473 |
| 2 | 1, 8 | 0.469 | 8, 15, 16 | 0.409 |
| 3 | 15, 16 | 0.207 | 9, 12, 15 | 0.470 |
| 4 | 9, 12 | 0.395 | 6, 11, 18 | 0.477 |
| 5 | 11, 15 | 0.402 | 4, 9, 16 | 0.416 |
| 6 | 6, 18 | 0.399 | 3, 4, 19 | 0.377 |
| 7 | 4, 16 | 0.314 | 8, 17, 22 | 0.388 |
| 8 | 4, 9 | 0.458 | 4, 9, 19 | 0.420 |

**Read with care:**

- **One run cannot separate the schedule from chance,** as the prediction
  says up front. The retrain boxed; that is consistent with session 2's
  schedule mattering and with run-to-run nondeterminism alone.
- **The format came early and the answers grew long.** The boxed rate was
  0.985 at step 25, where session 2's seed 0 had 0.232. The mean answer
  length at step 100 was 344 tokens (session 2's seed 0: 258; session 4: 198),
  and training completions over steps 90 to 99 averaged 318 tokens
  (258; 185). This is post hoc and outside the scored items.
- **Step 100 is not this run's best evaluation.** GSM8K was 0.550 at step 75
  and 0.519 at step 100 (session 2's seed 0: 0.531 and 0.527). Item 2
  scores step 100, inside the band.
- **Half the gain is cheap, again.** Single trained layers recover up to
  0.395, and the 8 random sets of 2 layers 0.207 to 0.469. The best window
  beats the best random set by 0.037 (session 4: 0.057); w = 2
  does not mark a sharp locus.
- **Single layers: middle, not late, again.** Alone, each of layers 3 to 11
  recovers 0.262 to 0.395 (session 4: 0.288 to 0.413); each of layers 16 to 22,
  0.030 to 0.092 (0.021 to 0.114). The best windows starting at layer 12 or later
  recover 0.229 and 0.380 at widths 1 and 2.
- **The trained probe's early gap is gone; its late gap is not.** At
  positions 0 to 10 the trained AUC is below the base's (-0.019 to
  -0.006; every interval includes 0), where session 4's
  stood above it at positions 1 to 12 (+0.024 to +0.042). The difference is
  again largest at the last three positions (0.067 to 0.080, each interval
  above 0; session 4: 0.082 to 0.092). The two models have different labels and
  base rates, so this does not compare levels (part 2's own caution).
- **Time:** 2.72 hours by the kernel log, against 2.6 to 3.7 expected and the
  4.02 h hard stop. Steps averaged 72.9 s (session 2's seed 0: 66.9; session 4:
  60.0); the train part took 131.0 min (session 2's train parts: 120.5
  to 130.9). Part 2 took 5.8 min and part 3 21.2 min for 58 layer sets
  (up to about 75 expected).
- **One seed, one model, one task,** as "Limits" says.
