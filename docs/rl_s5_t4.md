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
