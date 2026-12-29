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
