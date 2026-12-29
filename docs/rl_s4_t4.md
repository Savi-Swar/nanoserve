# RL session 4: what RL changed inside the model (two T4s)

The interpretability session of the RL post-training project
(DECISIONS.md, D-P-2). Session 2 (docs/rl_s2_t4.md) showed that 100 GRPO
steps raise Qwen2.5-0.5B's greedy GSM8K accuracy from 0.381 to 0.529 (mean
of three seeds), and that the share of answers in a `\boxed{}` rose from
0.09 to about 0.95 over the same steps. So format and reasoning were not
separated. This session asks one question of seed 0's base and step-100
weights:

**Does RL teach the model to know the answer earlier, or only to write it
out better?**

The kernel is `scripts/kaggle_rl_s4.py`, run once, pinned to one commit.
The analyses are `rl/interp.py`. The scorer is `bench/rl_s4_summary.py`,
pushed with this prediction and frozen with it. It computes every figure
below from the session's raw files.

## The setup

- **Hardware:** Kaggle, two T4s, as in session 2.
- **Model and data:** Qwen2.5-0.5B (base) at revision
  060db6499f32faf8b98477b0a26969ef7d8b9987; GSM8K train for prompts, GSM8K
  test (1,319 problems) held out, sha256s pinned in rl/data.py.
- **The retrain:** session 2's seed-0 run, unchanged: 100 GRPO steps at
  3e-6, 64 prompts × 8 completions, temperature 1, at most 512 new tokens,
  Dr. GRPO, no KL, exact-match reward. Trainer on GPU 0, nanoserve on GPU 1,
  synced in place every step. Greedy GSM8K evaluation at steps 0 and 100
  only; MATH-500 is not evaluated, since no item reads it.
- **The saved weights:** the step-100 policy is saved in fp32, the
  trainer's own master weights, to /tmp on the Kaggle host. It is not in the
  output and is never downloaded (session 2's reason for saving nothing was
  the Mac's disk). The step-0 weights are the pinned revision itself, loaded
  exactly as the trainer loads them, so nothing is saved for step 0.
  `rl.run train` gains `--save-dtype fp32` and `--save-dir` for this; the
  defaults are unchanged.
- **The newly solved set:** the GSM8K test problems the step-100 model
  solves and the step-0 model does not, from this run's own two
  evaluations. In session 2 seed 0 this was 300 problems (and 107 went the
  other way).

## The three parts

**Part 1: which layers moved.** For each of the 24 decoder layers, the
relative change ||W100 − W0|| / ||W0|| of its attention and MLP blocks
together (Frobenius norm over all their tensors, biases included). Reported:
the layers ranked, the attention and MLP blocks apart, the layer norms, and
the embedding and final norm. The figure scored is the share of the 24
layers' summed relative change held by the top quarter (6 layers). An even
spread gives 0.25.

**Part 2: is the answer decodable earlier.** The residual stream at the last
prompt token, for every GSM8K test problem, after the embedding and after
each of the 24 layers (25 positions; the last is before the final norm).
The base model's states are read with the base model's labels ("my step-0
greedy answer is correct"), and the trained model's with its step-100
labels. Per model and position:

- an L2 logistic probe on standardized features, scored out of fold: 5
  outer folds, the same folds for both models; the penalty is picked per
  outer fold from {0.01, 0.1, 1, 10} by a 3-fold inner search for the best
  AUC;
- the control: the same pipeline on the labels shuffled, 3 shuffles;
- the AUC of the out-of-fold scores, with a 95% interval from 2,000
  bootstrap resamples of the problems, paired between the two models.

The trained and base models have different labels and base rates, so their
AUC levels are not compared directly. "Earlier" is read from each model's
own curve: **L90** is the first position whose AUC − 0.5 reaches 90% of that
model's peak AUC − 0.5. The shift is L90(trained) − L90(base), with its
interval from the same bootstrap. Reading:

- **"earlier":** the shift is at least two layers earlier, and its interval
  is entirely below 0;
- **"later":** the same, the other way;
- **"no shift":** anything else.

**Part 3: where the newly solved problems are decided.** The base model with
the trained weights of a set of decoder layers (every tensor of those
layers, norms included; the base embedding and final norm), synced into
nanoserve and decoded greedily over the newly solved set at 512 tokens, as
the evaluation decodes. First come three anchors, so that the batch
composition is the same for every measurement:

- base, nothing patched;
- the trained model whole;
- all 24 decoder layers.

A layer set's **recovery** is (solved − base anchor's) / (trained anchor's −
base anchor's). Then windows of adjacent layers, narrowest first: widths 1,
2, 3 and 4 at every start; 6 and 8 at every second start; 12 at every third;
16 at every fourth; then all 24. The last start is always included. The
search stops at the first width with a window that recovers at least half.
That width is **w**, and its best window is the one with the highest
recovery (a tie goes to the earliest start). Then 8 random sets of w layers
(seeded; a draw may happen to be adjacent) are the control. If no width
reaches half, there is no w and no control.

## The prediction (frozen with bench/rl_s4_summary.py)

**Items:**

1. **The session ran as planned:**
   - the pinned commit, clean;
   - two T4s;
   - the tests passed;
   - the train part ended rc 0 with 100 steps, both GSM8K evaluations
     (1,319 problems each) and the checkpoint saved;
   - the three analysis parts each ended rc 0;
   - the probe file holds all 200 records (2 models × 4 label sets × 25
     positions);
   - part 3 finished, either done or with no width reaching half, and was
     not cut by its deadline.
2. **The retrain lands where session 2's seeds did:** step-100 GSM8K
   accuracy within [0.49, 0.57]. Session 2's three seeds scored 0.519,
   0.527 and 0.540, each with a 95% interval about 0.027 either side. GPU
   training is not bitwise repeatable, so this is a new sample of seed 0,
   not a copy.
3. **Part 1, the change is spread, not concentrated:** the top quarter of
   layers holds a share within [0.26, 0.36]. AdamW (betas 0.9, 0.99, no
   weight decay) moves every parameter by roughly the learning rate per
   step, whatever its gradient's size. So a layer's relative change mostly
   follows the inverse of its weights' scale, and that differs between
   layers by tens of percent, not by multiples.
4. **Part 2 finds signal:** for each model, at its best position, the lower
   end of the probe's AUC interval is above all three of its shuffled
   controls' AUCs there. Problem difficulty (how many steps a solution
   takes) is visible in the question, so "will I get this right" should be
   readable before any answer token is written.
5. **Part 2 reads "no shift":** the weights move by well under 1%, so the
   residual stream at the end of the prompt barely changes. If RL's gain is
   mostly in how the answer is written out (the boxed rate went from 0.09 to
   about 0.95), the point where correctness becomes decodable should not
   move by two layers.
6. **Part 3's anchors are valid:** the trained model whole solves at least
   0.95 of the newly solved set, and the base anchor solves at most 0.05 of
   it. These check that decoding a subset reproduces the full evaluation's
   results. Session 2's three step-0 evaluations matched problem for
   problem.
7. **The decoder layers carry the change:** all 24 decoder layers, with the
   base embedding and final norm, recover at least 0.85.
8. **No single layer, and no handful, decides it:** w is within 4 to 12.
9. **The deciding window is late:** the best window at w starts at layer 12
   or later, the second half of the model.
10. **The window beats chance:** its recovery is above all 8 random sets of
    w layers.

**Verdict, the answer to the question:**

- **"knows the answer earlier":** part 2 reads "earlier".
- **"writes the answer out better":** part 2 reads "no shift", and part 3's
  best window at w starts at layer 12 or later.
- **"mixed":** every other measured case. That covers part 2 reading
  "later"; "no shift" with the window in the first half; and "no shift"
  with no width reaching half.
- **"not measured":** item 1 fails, part 2 has no reading, or part 3 has no
  result where the verdict needs one.

**Predicted verdict: "writes the answer out better."** Items 1 to 10 hold.

Reported with the verdict whatever it is:

- the ranked layers and both blocks' changes;
- every position's AUC for both models, the per-position difference with
  its interval, and the controls;
- each width's best recovery and every random set's;
- the newly solved set's size;
- the retrain's step-0 and step-100 accuracy against session 2's seed 0.

## Budget

- **Expected, about 3.0 to 3.4 h:**
  - setup and tests: session 2's took about 3 min;
  - the retrain: session 2's seed 0 took 122 min for 100 steps and ten
    evaluations (five points, two sets, about 8 min); here two GSM8K
    evaluations take about 2 min, so about 116 min;
  - part 1: about 1 min (two fp32 state dicts on the CPU);
  - part 2: hidden states for 1,319 prompts on two models, then 8 probe
    passes. One pass at this size took 84.5 s on 4 CPU threads of the Mac;
    on the T4 the fit's Hessian and step solve run in float32 (float64 is
    1/32 of the T4's float32 rate) and the gradient in float64. Expected
    about 10 min;
  - part 3: up to about 125 evaluations of about 300 problems. A full
    1,319-problem evaluation took 58 to 70 s at step 100 in session 2; a
    subset should take 20 to 35 s. Expected 40 to 60 min.
- **Caps:** setup 20 min, tests 8, train 180 (training stops itself at 165
  min, leaving room for the last evaluation; that allows steps averaging 99
  s), part 1 10, part 2 40, part 3 90 (it stops starting layer sets 5 min
  before its cap). The session stops at 5.8 h (20,880 s).
- **The week:** nanoserve's share for the week of 12-26 has at most 8.2 h
  used (session 2's three seeds, upper bounds). At the cap this session
  brings it to at most 14.0 of 15 h. The ledger row is logged before the
  push.

## Limits

- **One seed, one model, one task.** The answer is about this run of seed 0,
  retrained; the seed spread is session 2's.
- **The probe reads the prompt, not the answer.** "Decodable earlier" is
  measured at the last prompt token only, before any answer token. A model
  that decides while writing would not show up in part 2.
- **Patching swaps weights, not activations.** Part 3 asks which layers'
  trained weights are enough, given the base model's other layers. A layer
  that only matters together with a distant one shows up as a wider window.
- **The window search is strided above width 4** and stops at the first
  width that reaches half. A narrower window at a skipped start could exist.
  The per-width bests are reported.
- **"Late" is a coarse proxy for "writing out".** A window in the second
  half is consistent with output formatting, but it does not show it.
- **The newly solved set excludes the problems RL broke** (107 in session
  2's seed 0). Patching is not scored on them.

## Addendum, 2026-12-28 (before the pin, nothing run)

The text above is as first pushed. The first review found gaps between it
and the scorer; these rules replace the text above where they differ, and
the scorer and kernel at the pin follow them.

- **Part 1 has no reading.** The scorer reports the share, the ranked layers
  and both blocks' changes. Item 3 is the only judgment on part 1.
- **The verdict's order.** "Earlier" gives "knows the answer earlier" and
  "later" gives "mixed" whatever part 3 shows; only "no shift" waits on
  part 3, and a part 3 that is not measured then makes the verdict "not
  measured".
- **Item 4's controls get the same pick as the real labels.** The real
  curve is read at its best of 25 positions, and that pick alone lifts a
  probe with no signal: on synthetic sessions with 400 problems, a
  no-signal probe beat the three controls at that one position. Item 4 now
  holds for a model when the lower end of its interval at its best position
  is above every shuffle's best AUC over all 25 positions.
- **Part 3's set is checked.** The patched problems must be exactly the ones
  wrong at step 0 and right at step 100 in the session's own evaluations,
  in order, or part 3 is not measured.
- **Dropped resamples are reported.** A bootstrap resample in which either
  model has no position above 0.5 has no L90 and is left out of the shift's
  interval; the count is reported as shift_dropped.
- **A dry part runs before the retrain.** The three parts run on the
  model's first 2 layers, a slightly perturbed copy as "trained" and
  synthetic evaluations (every third problem right at step 0, every 50th
  more at step 100), on the same two T4s: weights, a 60-prompt probe, and
  patching at 16 tokens. It is not a result. If it fails, the session stops
  before the retrain, and item 1 needs its exit code 0. Cap 10 min.
- **Corrections to the budget:**
  - part 3 is up to 129 layer sets (118 windows, 3 anchors, 8 random), not
    about 125. At 35 s each that is 75 min, under its 90 min cap;
  - the part estimates above sum to about 2.8 to 3.2 h, not 3.0 to 3.4.
    With the dry part's few minutes the expected total is about 2.9 to 3.3
    h;
  - the session's cap is 21,480 s (6.0 h): 5.8 h plus the dry part's 10
    min. The week then holds at most 8.2 + 6.0 = 14.2 of 15 h.
- **Margin on the retrain.** Training stops itself at 165 min. Session 2's
  slowest seed took 132.7 min with ten evaluations, about 125 min without
  them, so the margin is about 1.3x. A slow host fails item 1; it does not
  change the verdict's reading.

## The outcome (2026-12-29)

Run on Kaggle's two T4s on 2026-12-29, once, at the pinned commit
3def94e0c0b07408fdacafba3e30198ee25cce9e (tag rl-s4-pin), which
Verifier 2 cleared before the push.

- **results/rl_s4_t4/:** the session's raw output, equal to its bundle,
  plus the kernel log.
- **results/rl_s4_t4/summary.json:** the frozen scorer's output; the
  scorer's bytes are the pin's.

**Verdict: "mixed."** Eight of the ten items hold; items 8 and 9 do not.
Part 2 reads "no shift", and part 3's best window at w starts at layer
10, in the first half. The prediction was "writes the answer out better."

**Post hoc, read with the verdict: the retrain did not learn session 2's
answer format.** It put 0.230 of its step-100 GSM8K answers in a `\boxed{}`
(0.086 at step 0); session 2's seed 0, the same seed and configuration, put 0.961
there, at nearly the same accuracy (0.529 against 0.527). Parts 1 to 3 describe this
retrain, which may not be the model that "writes the answer out better"
was about: the prediction took session 2's switch to boxed answers as
given, and none of the items anticipated a retrain without it. This
changes no item; items 8 and 9 fail as scored.

Layers are numbered 0 to 23. Part 2's positions count from the embedding
output, position 0; position k is the output of layer k − 1.

| Item | Measured | Band or rule | Holds |
|---|---|---|---|
| 1. The session ran as planned | the pinned commit, clean; two T4s; 210 tests passed; the dry part, the train part (100 steps, both evaluations, the checkpoint saved) and the three analysis parts each rc 0; 200 probe records; part 3 stopped "done" | every check | yes |
| 2. The retrain lands where session 2's seeds did | step-100 GSM8K 0.529 (95% interval 0.503 to 0.556); session 2's seed 0: 0.527 | 0.49 to 0.57 | yes |
| 3. Part 1, the change is spread | top-quarter share 0.292 (layers 3, 12, 13, 16, 20 and 22) | 0.26 to 0.36 | yes |
| 4. Part 2 finds signal | base: lower end 0.713 at position 15, against the controls' best 0.526; trained: 0.738 at position 16, against 0.517 | above every shuffle's best | yes |
| 5. Part 2 reads "no shift" | L90 at position 13 (base) and 14 (trained): shift +1, interval -2 to +1; 0 resamples dropped | "no shift" | yes |
| 6. Part 3's anchors are valid | the trained model whole solves 0.990 of the 291 newly solved problems; the base anchor 0.024 | at least 0.95; at most 0.05 | yes |
| 7. The decoder layers carry the change | all 24 layers recover 0.972 | at least 0.85 | yes |
| 8. No single layer, and no handful, decides it | w = 3 | 4 to 12 | no |
| 9. The deciding window is late | the best window at w is layers 10 to 12 | starts at layer 12 or later | no |
| 10. The window beats chance | 0.534, against 8 random sets of 3 layers at 0.377 to 0.477 | above all 8 | yes |

**The retrain against session 2's seed 0.** Both evaluate the same base
model at step 0: 0.381, identical problem by problem. At step 100 the
retrain scores 0.529 against 0.527, and the two agree on correctness for 986 of the 1,319
problems. The newly solved set has 291 problems (300 in session 2's seed 0),
and 95 went the other way (107).

**Part 1, which layers moved.** Relative change ||W100 − W0|| / ||W0||, in
units of 10⁻⁴; rank 1 moved most.

| Layer | Rank | Both blocks | Attention | MLP |
|---|---|---|---|---|
| 0 | 24 | 2.79 | 0.89 | 16.12 |
| 1 | 22 | 5.59 | 2.04 | 16.62 |
| 2 | 21 | 7.94 | 3.08 | 16.40 |
| 3 | 4 | 13.24 | 6.83 | 16.74 |
| 4 | 13 | 12.50 | 6.20 | 16.48 |
| 5 | 7 | 13.04 | 6.96 | 16.37 |
| 6 | 9 | 12.92 | 6.54 | 16.63 |
| 7 | 20 | 11.29 | 5.24 | 16.46 |
| 8 | 23 | 4.16 | 1.50 | 16.35 |
| 9 | 19 | 11.42 | 5.08 | 16.88 |
| 10 | 11 | 12.69 | 6.30 | 16.83 |
| 11 | 15 | 12.24 | 5.44 | 17.56 |
| 12 | 3 | 13.24 | 6.70 | 17.24 |
| 13 | 1 | 13.51 | 7.07 | 17.21 |
| 14 | 8 | 13.03 | 6.59 | 17.01 |
| 15 | 14 | 12.46 | 6.28 | 16.44 |
| 16 | 6 | 13.05 | 6.94 | 16.32 |
| 17 | 10 | 12.79 | 6.64 | 16.26 |
| 18 | 17 | 11.99 | 6.13 | 16.07 |
| 19 | 18 | 11.75 | 6.01 | 15.64 |
| 20 | 5 | 13.13 | 7.84 | 15.31 |
| 21 | 12 | 12.56 | 7.15 | 14.98 |
| 22 | 2 | 13.42 | 8.96 | 14.83 |
| 23 | 16 | 12.23 | 7.07 | 14.64 |

In the same units, the embedding moved 6.92 and the final norm 0.04.
Layers 0, 1, 2 and 8 moved least (2.79, 5.59, 7.94, 4.16); the other 20
lie between 11.29 and 13.51. The MLP blocks moved almost evenly (14.64 to
17.56); the attention blocks moved less and unevenly, from 0.89 at layer
0 to 8.96 at layer 22.

**Part 2, every position.** AUC of the out-of-fold probe scores, with 95%
intervals from the paired bootstrap; the controls are the three shuffles'
AUCs.

| Position | Base AUC | Trained AUC | Trained − base | Controls, base | Controls, trained |
|---|---|---|---|---|---|
| 0 | 0.477 (0.445 to 0.507) | 0.478 (0.448 to 0.509) | +0.001 (-0.050 to +0.052) | 0.454 / 0.496 / 0.489 | 0.463 / 0.455 / 0.475 |
| 1 | 0.647 (0.617 to 0.676) | 0.679 (0.651 to 0.708) | +0.033 (+0.000 to +0.067) | 0.470 / 0.506 / 0.494 | 0.441 / 0.494 / 0.487 |
| 2 | 0.649 (0.618 to 0.679) | 0.685 (0.657 to 0.712) | +0.036 (+0.003 to +0.070) | 0.501 / 0.508 / 0.486 | 0.495 / 0.493 / 0.502 |
| 3 | 0.659 (0.628 to 0.687) | 0.690 (0.661 to 0.718) | +0.031 (-0.001 to +0.065) | 0.508 / 0.501 / 0.478 | 0.486 / 0.517 / 0.512 |
| 4 | 0.663 (0.633 to 0.692) | 0.691 (0.662 to 0.720) | +0.028 (-0.003 to +0.061) | 0.502 / 0.504 / 0.525 | 0.493 / 0.507 / 0.513 |
| 5 | 0.665 (0.636 to 0.694) | 0.690 (0.660 to 0.717) | +0.024 (-0.009 to +0.055) | 0.504 / 0.525 / 0.501 | 0.485 / 0.479 / 0.505 |
| 6 | 0.666 (0.636 to 0.694) | 0.696 (0.667 to 0.723) | +0.030 (-0.004 to +0.063) | 0.500 / 0.509 / 0.492 | 0.484 / 0.459 / 0.485 |
| 7 | 0.670 (0.640 to 0.698) | 0.700 (0.671 to 0.726) | +0.030 (-0.002 to +0.063) | 0.501 / 0.502 / 0.519 | 0.492 / 0.450 / 0.477 |
| 8 | 0.669 (0.639 to 0.697) | 0.699 (0.669 to 0.726) | +0.031 (-0.004 to +0.064) | 0.512 / 0.492 / 0.503 | 0.484 / 0.478 / 0.486 |
| 9 | 0.670 (0.641 to 0.698) | 0.705 (0.677 to 0.732) | +0.035 (+0.002 to +0.066) | 0.515 / 0.480 / 0.485 | 0.485 / 0.494 / 0.482 |
| 10 | 0.671 (0.642 to 0.700) | 0.705 (0.676 to 0.732) | +0.033 (+0.000 to +0.066) | 0.520 / 0.487 / 0.477 | 0.479 / 0.495 / 0.474 |
| 11 | 0.681 (0.651 to 0.709) | 0.723 (0.694 to 0.749) | +0.042 (+0.010 to +0.073) | 0.516 / 0.490 / 0.482 | 0.503 / 0.486 / 0.480 |
| 12 | 0.690 (0.662 to 0.718) | 0.725 (0.696 to 0.752) | +0.035 (+0.001 to +0.068) | 0.495 / 0.490 / 0.482 | 0.480 / 0.495 / 0.489 |
| 13 | 0.719 (0.691 to 0.745) | 0.737 (0.709 to 0.763) | +0.018 (-0.014 to +0.051) | 0.496 / 0.493 / 0.481 | 0.494 / 0.502 / 0.481 |
| 14 | 0.716 (0.688 to 0.743) | 0.758 (0.731 to 0.782) | +0.042 (+0.009 to +0.073) | 0.494 / 0.491 / 0.497 | 0.488 / 0.482 / 0.489 |
| 15 | 0.741 (0.713 to 0.768) | 0.764 (0.738 to 0.789) | +0.023 (-0.009 to +0.054) | 0.493 / 0.497 / 0.492 | 0.500 / 0.477 / 0.480 |
| 16 | 0.730 (0.703 to 0.757) | 0.765 (0.738 to 0.789) | +0.034 (+0.001 to +0.066) | 0.518 / 0.515 / 0.501 | 0.484 / 0.471 / 0.485 |
| 17 | 0.725 (0.697 to 0.752) | 0.759 (0.732 to 0.784) | +0.034 (+0.001 to +0.066) | 0.526 / 0.491 / 0.493 | 0.503 / 0.500 / 0.472 |
| 18 | 0.719 (0.690 to 0.746) | 0.761 (0.733 to 0.785) | +0.042 (+0.008 to +0.074) | 0.493 / 0.496 / 0.506 | 0.506 / 0.498 / 0.462 |
| 19 | 0.714 (0.684 to 0.741) | 0.759 (0.732 to 0.784) | +0.045 (+0.012 to +0.078) | 0.508 / 0.521 / 0.513 | 0.496 / 0.499 / 0.469 |
| 20 | 0.714 (0.684 to 0.740) | 0.762 (0.735 to 0.786) | +0.048 (+0.015 to +0.082) | 0.498 / 0.515 / 0.501 | 0.491 / 0.483 / 0.459 |
| 21 | 0.698 (0.670 to 0.727) | 0.761 (0.735 to 0.787) | +0.063 (+0.029 to +0.096) | 0.476 / 0.500 / 0.499 | 0.506 / 0.474 / 0.476 |
| 22 | 0.680 (0.650 to 0.709) | 0.765 (0.738 to 0.790) | +0.085 (+0.050 to +0.120) | 0.471 / 0.494 / 0.503 | 0.499 / 0.476 / 0.483 |
| 23 | 0.677 (0.647 to 0.706) | 0.759 (0.733 to 0.785) | +0.082 (+0.048 to +0.117) | 0.454 / 0.519 / 0.497 | 0.499 / 0.464 / 0.476 |
| 24 | 0.666 (0.636 to 0.696) | 0.757 (0.730 to 0.783) | +0.092 (+0.056 to +0.126) | 0.466 / 0.506 / 0.492 | 0.509 / 0.503 / 0.489 |

**Part 3, every width and every random set.** Recovery over the
291 newly solved problems; the base anchor solves 7, the trained model 288.

| Width | Windows | Best window | Best recovery | Median recovery |
|---|---|---|---|---|
| 1 | 24 | layer 6 | 0.413 | 0.238 |
| 2 | 23 | layers 10 to 11 | 0.480 | 0.349 |
| 3 | 22 | layers 10 to 12 | 0.534 | 0.381 |

| Random set | Layers | Recovery |
|---|---|---|
| 1 | 1, 12, 13 | 0.473 |
| 2 | 8, 15, 16 | 0.409 |
| 3 | 9, 12, 15 | 0.470 |
| 4 | 6, 11, 18 | 0.477 |
| 5 | 4, 9, 16 | 0.416 |
| 6 | 3, 4, 19 | 0.377 |
| 7 | 8, 17, 22 | 0.388 |
| 8 | 4, 9, 19 | 0.420 |

**Read with care:**

- **The boxed format, in more detail.** Session 2's seed 0 put
  0.961 of its step-100 answers in a `\boxed{}`; the retrain, same seed and
  configuration, put 0.230 there (0.086 at step 0), at nearly the same
  accuracy. Its mean answer length at step 100 was 198 tokens, against 258.
  So in this loop the gain to 0.529 did not need the switch to boxed
  answers. It does not show the gain is reasoning: the checker reads the
  last number when there is no box, and the boxed share still rose by
  0.143. Item 5's reasoning leaned on a boxed rate of about 0.95,
  which this run did not reach. This is outside the scored items.
- **Half the gain is cheap.** Single trained layers recover up to
  0.413, and the 8 random sets of 3 layers recover 0.377 to 0.477. The best window
  beats the best random set by 0.057. The change is spread so that a few
  layers, almost any few, give a large part of it; w = 3 does not mark a
  sharp locus.
- **Single layers: middle, not late.** Alone, each of layers 3 to 11 recovers
  0.288 to 0.413; each of layers 16 to 22, 0.021 to 0.114. The best windows starting at
  layer 12 or later recover 0.238, 0.409, 0.420 at widths 1, 2 and 3.
- **The trained probe stays high to the last position.** The base curve
  peaks at position 15 (0.741) and falls to 0.666 at position 24; the trained
  curve stays between 0.757 and 0.765 from position 14 on. The difference is
  largest at the last three positions (0.082 to 0.092, each interval above 0).
  The two models have different labels and base rates, so this does not
  compare levels (part 2's own caution); L90, the scored reading, does not
  move by two positions.
- **Time:** 2.36 hours by the kernel log, against 2.9 to 3.3 expected and the 6.0 h
  cap. Steps averaged 60.0 s (session 2's seed 0: 66.9). Part 2 took 5.7 min
  (about 10 expected) and part 3 29.0 min for 80 layer sets (40 to 60 expected).
- **One seed, one model, one task,** as "Limits" says.
