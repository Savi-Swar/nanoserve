# The Mac demo on main's defaults: prefill-first on MPS

## Why

The public demo (`:8790`, a LaunchAgent) serves Qwen2.5-0.5B-Instruct with the `paged`
engine on the Mac's GPU (MPS). It runs from a checkout at `6671ef2`, 268 commits behind
`77a4243` (where the pilot ran) and 271 behind `eb5f028` (main when this was written).
Moving it to main changes one thing that touches this engine's scheduling:

- **`NANOSERVE_PREFILL_FIRST`**, on by default since PR 54. After an admission, the engine
  goes back to admit any request already queued before it runs a decode step. A burst is
  then prefilled without a decode step between its prefills.

`NANOSERVE_SKIP_IDLE_STEP` (also on by default) does nothing here, because it acts only with
overlapped decode and `paged` runs without it. Packing stays off. The rule has been measured
only on CUDA cards (T4, L4). This run measures it on the demo's own machine and engine
before the demo moves.

Main's code already passed a correctness check, at 2026-12-10T18:11:22Z.

- `77a4243` served on `127.0.0.1:8791` with the demo's exact arguments.
- `:8790` ran `6671ef2`. Its process started at 2026-12-07T02:02:16Z, when the checkout was at
  that commit.
- Five greedy prompts, 48 tokens each, gave the same text and token count on both, 5 of 5.

The record is in `results/mac_demo_defaults/smoke/`: `smoke.json` holds both servers'
`/info` and outputs, `smoke.py` the script, `serve8791.log` the `:8791` log, and
`provenance.json` the commit and the evidence for each server.

## Pilot (measured before this prediction)

This calibration is a pilot. It ran before the prediction was written and informed its
bands, so none of its data enters the scored result. The A/B below is fresh runs, made after
this prediction is pushed.

`bench.admitprof` ran once on the demo's settings: `--device mps --engine paged --model
Qwen/Qwen2.5-0.5B-Instruct --max-batch 4 --concurrency 1 4 --batches 1 4 --reps 5`, at
`77a4243`. It ran under a HARD bench lock from 02:50:33Z to 02:51:45Z on 2026-12-11, on AC,
with a 1-minute load of 2.13 at the start and no foreign process above 50% CPU. The files are
in `results/mac_demo_defaults/pilot/`.

- **Decode step, batch 1:** 34.5 ms median (33.1 to 39.1).
- **Admission of short prompts (no cache hit):** 53.8 ms for 1, 77.5 ms for 4.
- **Bursts of 4 short prompts, sent over 15 ms**, time to first token p50 per burst over 5
  bursts:
  - rule off: 159 ms median of the 5 bursts (147.9 to 544.4);
  - rule on: 95 ms median (89.7 to 121.0);
  - paired by burst, the rule saved 58.4 ms (median), 38.0 ms at the least.
  - 8 of the 10 bursts were admitted as 1 then 3, and 2 as 2 then 2. With the rule off,
    the later requests waited one decode step after the first admission. With it on, they
    were admitted straight after.
- **Bursts of 1:** the ranges overlap (rule off 45.2 to 85.6 ms, on 44.9 to 68.6 ms).

## The run

`bench.compare` serves the `short` workload (32 prompts, 128 tokens per request, ignore EOS)
on MPS, from the deploy checkout at this prediction's merge commit, which each session's JSON
records. It runs two servers:

- `nanoserve`, every flag off: the demo as it runs today;
- `nanoserve_default`, the engine's defaults (prefill-first on), as the demo will run.

Each server serves concurrency 1 and 4, 3 runs each, with 8 requests per run (the closed loop
behind `bench.compare`: C workers, each one request at a time). A server is started for each
cell, with `--max-batch` equal to the concurrency, on `127.0.0.1`. Before its runs, each fresh
server gets `bench.compare`'s warmup: 4 requests at concurrency 1, not scored.

There are two sessions, `off_first` and then `on_first`. Both run under a HARD bench lock on
AC, with the load and any foreign process recorded. About 10 minutes each.

```
# off_first
python -m bench.compare --servers nanoserve nanoserve_default --workload short \
  --concurrency 1 4 --runs 3 --device mps --engine paged \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --out results/mac_demo_defaults/ab/off_first.json \
  --md results/mac_demo_defaults/ab/off_first.md
# on_first: the same with --servers nanoserve_default nanoserve, and
#   --out results/mac_demo_defaults/ab/on_first.json --md results/mac_demo_defaults/ab/on_first.md
```

**The result is the first complete `off_first` session and the first complete `on_first`
session.** An aborted or extra session is reported with the result, not substituted for one
of these.

## How much the rule should save, served

At concurrency 4, the 4 workers start together, so each run is about two waves of 4
requests. If a wave reaches the engine as 1 then 3, as 8 of 10 pilot bursts did, the
rule saves the 3 later requests about one decode step plus scheduling, about 58 ms in the
pilot. Those are 6 of a run's 8 first tokens, so the run's p50 moves by about that
much.

**The main risk to this estimate:** the closed loop's threads send within a few
milliseconds of each other, not over 15 ms. If every wave reaches the engine in one piece,
the rule has nothing to do and the saving is near zero. Item 2 then misses.

At concurrency 1, the server's batch is 1, so the rule cannot act.

Decode itself does not change. One extra admission inside a 128-token request adds about
50 ms over 127 steps, under 1% of time per output token. Throughput at 4 gains at most the
saved milliseconds over a run of about 10 s: about 1%.

## Prediction

Each order is scored on its own (3 runs per arm), and then pooled (6 runs per arm). A range
is a min–max over runs. Ranges are apart when they do not overlap. A saving is the
difference between the arms' medians of the run figures. A ratio is the ratio of the arms'
medians of the run figures, `nanoserve_default` over `nanoserve`.

**An item holds only if it holds in each order and pooled.** A gain that shows in one order
only is not a result.

1. **Concurrency 1 shows no effect.** The TTFT p50 ranges overlap, and `nanoserve_default`'s
   tokens/s is 0.97 to 1.03 of `nanoserve`'s. This is a check that nothing changed. With
   3 runs against 3, overlapping ranges cannot show the effect is zero, and the result
   will not cite them as showing that.
2. **The rule brings the first token sooner at concurrency 4.** `nanoserve_default`'s TTFT p50
   is lower, with ranges apart, by 25 to 90 ms.
3. **Decode is unchanged at concurrency 4.** `nanoserve_default`'s TPOT p50 is 0.97 to 1.03 of
   `nanoserve`'s.
4. **Throughput at concurrency 4 is not worse.** `nanoserve_default`'s tokens/s is 0.99 to
   1.04 of `nanoserve`'s, and not below it with ranges apart.
5. **The two sessions agree.** `nanoserve`'s median tokens/s at concurrency 1 differs by 5% or
   less between the two orders.

## Decision rule (written before the run)

- **Code.** The demo moves to main's code. The correctness check passed: 5 of 5 identical,
  recorded in `results/mac_demo_defaults/smoke/`.
- **The flag.** Prefill-first stays at main's default, on, unless `nanoserve_default` is
  worse with ranges apart, in either order, on any of:
  - tokens/s at concurrency 1 or 4;
  - TTFT p50 at concurrency 1 or 4;
  - TPOT p50 at concurrency 4.

  If it is, the plist sets `NANOSERVE_PREFILL_FIRST=0` in its EnvironmentVariables.

- **The claim.** The README and the site say the demo's first token comes sooner only if item
  2's direction holds with ranges apart in each order and pooled, whatever the size.
- **The restart** (the plist switch and `launchctl kickstart`) is a separate step. It needs
  its own go-ahead after this result.
- **This prediction is frozen** when it merges. The result is appended below it, misses
  included.

## Limits

- One machine (an Apple Silicon laptop on AC), one model (0.5B), one workload (short prompts,
  no prefix cache, as the demo serves).
- Each server's `--num-blocks` and `--max-queue` come from `bench.compare`, not the demo's 256
  and 8. Both are well above what 4 requests of about 150 tokens use.
- The demo's real traffic is not a closed loop of 4. The served run shows what the rule does
  to bursts of up to 4. It does not show the public demo's own traffic mix.

## Addendum (2026-12-11, written and pushed before any further run)

The prediction above is unchanged. This addendum covers what happened to the first attempts
and the rules for the sessions that follow. It was written after one complete session had
run, and it decides which sessions count only by the conditions they ran under, never by
their numbers.

### Attempts so far (none scored)

- **06:24Z to 07:09Z.** The quiet gate never passed: the Mac was on battery throughout. No
  session started.
- **16:21:53Z.** The gate passed and both sessions started under HARD. `bench.compare`
  refused each at startup because swap in use was 4.1 GB, over its 2 GB default. No run
  happened. These logs were overwritten by the next attempt; the gate log keeps their lines.
- **16:24Z.** A gate that also waited for swap under 2 GB, stopped after 1 minute when the
  next rule was adopted. No session started.
- **16:27:11Z,** with `--max-swap-gb 5` and an abort on any swap-out or on growth over
  0.25 GB:
  - `off_first` was aborted after 41 s, while its first server loaded the model: 12,124
    swap-outs and +190 MB of swap. No run happened.
  - `on_first` completed, with no swap-outs, but the lid was closed at 16:36:08Z. The Mac
    slept from 16:36:13Z to 16:41:59Z and stayed on battery to the end (16:56:45Z).
    `bench.compare` saw foreign processes:
    - at its start, IntelligencePlatformComputeService (103.3% CPU) and
      XProtectRemediatorSheepSwap (96.3%);
    - while it waited for quiet before runs, syspolicyd, XProtectRemediatorBundlore, mds,
      duetexpertd, and Claude's renderer (over 1 GB);
    - during two of the rule-on arm's c4 runs, Chrome's renderer (20.5%) and WindowServer
      (35.3%).

    It is not scored. Its numbers are reported with the result.

The files are in `results/mac_demo_defaults/unscored/`: the 16:27Z attempt's outputs and logs,
the sleep, wake and power-source lines of the power log for 16:20Z to 16:58Z, and the gate
log up to 17:00Z.

### Rules for the sessions that follow

1. **A session in which the Mac slept or left AC is reported in full, but not scored.** The
   next complete session of that order that stays on AC throughout is scored. This replaces
   "the first complete session" for that case only. Aborted and extra sessions are still
   reported, not substituted.
   This rule was written after `on_first` ran, and that session's numbers go against item 2:
   at concurrency 4, the median of its runs' TTFT p50 is 407 ms with the rule on and 228 ms
   with it off (the means in its table are 445 and 303). So the result reports the unscored
   `on_first`'s numbers in full beside the scored `on_first`. For each item, it states
   whether the verdict would change if the unscored session had been scored instead.
2. **Stale swap.** The Mac holds about 4.1 GB of swap that is not being used: free memory is
   about 50%, and there were no swap-outs over 30 to 60 s at rest. `bench.compare` runs with
   `--max-swap-gb 5` so that it starts. Its own swap-growth abort stays at its default, 1 GB
   since the session's start.
3. **Paging abort.** A monitor reads `bench.compare`'s partial result after every run.
   - A cell's timed window runs from its run 0's first request to its last run's last token.
   - Inside a window, the session is aborted on any swap-out, or on swap growth over 0.25 GB
     from the window's start.
   - Each cell starts a fresh server. The time before its window is startup: the model load
     and the 4 warmup requests. Startup swap is recorded per cell as a condition, but does
     not abort.
   - The monitor learns a window's start when run 0 finishes, so it checks that run
     afterwards and aborts within one run.
4. **AC and the lid.** A session starts only on AC with the lid open, and it is aborted the
   moment AC is lost or the lid is closed.
5. **Both orders run under the same rules.** For each scored session, the result records:
   - swap used, and the swap-in and swap-out deltas, for startup and for the timed window of
     each cell;
   - the foreign processes `bench.compare` saw.

   It also states the raised swap guard as a limit.

6. **This addendum comes first.** The driver starts no session until this addendum is merged
   on `main` through a verified PR. It then moves the deploy checkout to that `main`, so each
   session's recorded commit contains the addendum.

The monitor and the driver are in `results/mac_demo_defaults/driver/`, as run.

### Driver fix (2026-12-11, before any session)

After the addendum merged, `driver/ab3.sh` read an open lid as closed. Under `set -o pipefail`,
`ioreg | grep -q` fails, because `grep -q` exits at its first match and `ioreg` dies of
SIGPIPE. The merge check had the same pattern.
- Both checks now use `grep -c … >/dev/null`, which reads all of its input and still fails
  on no match.
- The merge check now also requires `main`'s copy of `driver/ab3.sh` to be byte-identical to
  the script that runs. So no session starts until the exact driver that gates it is on
  `main`, and each session's recorded commit contains it.

The bug could only block a session. None had started: the driver was stopped at 17:32:36Z
and again before this fix merged, and the gate log records both. The gates are otherwise
unchanged, and so is `driver/abmon.py`.

### Addendum 2 (2026-12-12, written and pushed before any further session): swap cap 7 GB

No session has run since the first addendum.
- The driver was re-armed at 17:34:25Z on 2026-12-11, then restarted at 00:38:31Z on
  2026-12-12. The restart wrapped it so that a lock file left empty at release is deleted:
  attempt 4's release at 16:56:45Z had truncated `~/Projects/.bench-lock` instead of
  deleting it, and the empty file throttled other sessions until it was removed at 00:38Z.
- The gate then waited 12 hours and never passed. In all 205 of its samples the Mac was on
  battery, and in 114 of them the lid was closed. It wrote no lock and started no session.
  The log is `unscored/gate_attempt5_0038_1238Z.log`.

**Why the cap changes.** Swap in use was 4,884 MB when the gate started. It stayed between
4,812 and 4,884 MB until 05:21Z. From 05:21:47Z to 05:33:33Z, with the lid open on
battery, it rose from 4,948 to 7,432 MB. During that time the gate's samples show processes under
`/Applications/Google` above 50% CPU (the log cuts the path at the space in the app's
name). Since then it has drained slowly, to 5,905 MB at 12:31:39Z, the gate's last sample
before it expired at 12:38Z. That is above rule 2's cap of 5 GB, so `bench.compare` would
refuse to start even on AC. Rebooting would clear the swap but take down both public demos
and every other session. The swap sitting there is not the hazard; active paging during a
timed window is, and rule 3 already aborts on that.

**What changes.**
1. Rule 2's cap rises from `--max-swap-gb 5` to `--max-swap-gb 7`. `bench.compare`'s own
   growth abort stays at its default, 1 GB since the session's start.
2. Rule 3 is unchanged. Inside a cell's timed window, a session is aborted on any swap-out,
   or on swap growth over 0.25 GB from the window's start. Startup is recorded, not aborted.
3. Every cell's row in the monitor's summary now also records swap used at the start of its
   startup and at the start of its timed window (`swap_mb_at_start`). The gate log already
   records swap at each order's start and end.
4. The driver's gate also requires this addendum on `main`, and `main`'s copy of
   `driver/abmon.py` to be byte-identical to the monitor it runs, as well as its own copy.
   It releases the lock by deleting the file. Nothing else in the driver or the monitor
   changes: the abort logic is the same, and the monitor only writes the extra field.

Which sessions are scored is unchanged: for each order, the first complete session on AC
with the lid open.

**Limit.** A session may now start with up to 7 GB of swap in use, well above the 4.1 GB
there was when the first addendum was written. The run guards against paging by aborting
on it inside the timed windows, not by starting from a clean memory state. If swap is over 7 GB at a session's start,
`bench.compare` refuses; that is reported as a refusal, not as a session.

### Addendum 3 (2026-12-12, written and pushed before any further session): a settle gate replaces the swap cap

No session has run since Addendum 2.
- The driver was re-armed as attempt 6 at 15:56:07Z, with `main` 995403f's driver and
  monitor. The Mac was on AC with the lid open in all 23 samples.
- The gate held on load, which ran from 3.14 to 9.39, and on processes above 50% CPU
  (Spotlight, XProtect, `frauddefensed` and search's processes).
- Swap went from 7,060 MB to 7,879 MB at 15:56:28Z and was 7,367 MB at 16:03:31Z, over
  Addendum 2's cap of 7 GB (7,168 MB) from the second sample on.
- The driver was stopped at 16:03:58Z, before any session, when search took the lock. The
  log is `unscored/gate_attempt6_1556_1604Z.log`.

**Why the cap goes.** Swap in use on this Mac rises with bursts from other work and drains
slowly. A fixed cap keeps chasing a number that only a reboot resets, and a reboot would take
down both public demos and every other session. The swap that sits there is not the hazard;
paging during the session is. So the start gate now looks at paging, as search's r3 run does.

**What changes.**
1. `bench.compare` runs with `--max-swap-gb 0`, which turns off its check on swap in use at
   the start. Rule 2's cap, and Addendum 2's 7 GB, no longer apply.
2. **Settle gate.** Once the other gates pass (lock free, AC, lid open, load at most 2.5, no
   process above 50% CPU), the driver writes a SOFT lock and counts swap-outs over 60-second
   windows. It takes HARD, and the session starts, right after the first window with 0
   swap-outs. If no window is clean within 10 minutes, it deletes its lock, logs the give-up,
   and starts no session. A give-up is reported, but it is not a session.
3. The gate log records every settle window, and swap used and the swap-out count when
   HARD is taken.
4. The driver's gate also requires this addendum on `main`.

**What stays the same.**
- Rule 3's aborts inside a cell's timed window: any swap-out, or swap growth over 0.25 GB
  from the window's start.
- `bench.compare`'s own growth abort, 1 GB since the session's start. It is measured from the
  session's start whatever `--max-swap-gb` is set to.
- `bench.compare`'s other refusals: under 30% free memory, or a foreign process holding a
  large resident set.
- `swap_mb_at_start` on every cell's row, for startup and for the timed window.
- The AC and lid rules, and which sessions are scored: for each order, the first complete
  session on AC with the lid open.

**Limit.** A session may start with any amount of swap in use. The run guards against
paging, not against stale swap. The settle gate shows no paging in the minute before HARD,
and rule 3 aborts on paging inside the timed windows. Paging during startup (the model load
and warmup) is still recorded, not aborted.

**A note on Addendum 2.** Addendum 2 named only `/Applications/Google` among the processes
above 50% CPU during the 05:21Z to 05:33Z burst. The same window's samples also show
Xcode's `clang` (05:21:27Z), a Python 3.15 process (05:26:30Z), `top` (05:28:11Z and
05:29:31Z), Claude (05:30:31Z), and a git pre-push hook's Python at 97 to 99% (05:30:51Z and
05:31:11Z). The largest step, 6,003 to 7,432 MB at 05:33:33Z, coincides with the Google
process at 99%. The log does not show which process caused the burst. The verifier pointed
this out on PR 62.

### Note on Addendum 3 (2026-12-12, before it merged)

The verifier made three points on PR 63.
1. **The settle gate now re-checks the pre-start gates.** As first pushed, the gate checked
   load and processes above 50% CPU before the settle, but not during it, which can last up
   to 10 minutes. AC and the lid were covered, because the monitor aborts on either at any
   time. Now a 60-second window counts as clean only if, at its end, the 1-minute load is at
   most 2.5 and no process is above 50% CPU, as well as having 0 swap-outs. Each settle line
   and the HARD line record load and those processes. The 10-minute give-up is unchanged.
2. **Why attempt 6 stopped.** Addendum 3 says the driver was stopped "when search took the
   lock". The log's stop line gives control's decision to replace the swap cap as the reason.
   Search's SOFT lock had appeared 7 seconds earlier, at 16:03:51Z. Both are true, but the
   reason for the stop was control's decision.
3. **The hot processes.** Attempt 6's samples also show `duetexpertd`. What the addendum
   calls search's processes are Python processes run from search's working directories
   `search-engine-demoserve` and `search-engine-latr3`, and a `searchcore` build binary from
   `search-engine-latr3`.

### Addendum 4 (2026-12-12, written and pushed before any further session): a settle before each cell

**What happened under Addendum 3.** Two sessions took HARD on `main` 53ad645. The records are
in `unscored/` and `ab/`, and the gate log is `unscored/gate_attempt7_to_9.log`.
- **Attempt 7** took HARD at 18:39:57Z with swap at 5,720 MB, after its third settle window.
  The first two windows had no swap-outs, but each had a process above 50% CPU.
  - Before that, the driver was paused from 18:06:50Z to 18:36:56Z, so that search's demo
    could redeploy, as control asked. The resume check read a process's age with
    `ps -o etimes`, which macOS does not have. So it never passed, and the driver resumed at
    its 30-minute fallback. That is why the resume line in the gate log holds `ps`'s field
    list instead of an age.
  - `off_first`: the first server's startup (18:39:57Z to 18:41:04Z) paged 98,520 times, and
    swap grew 1,507 MB. Its first timed run had no swap-outs, but `bench.compare` then aborted
    the session: swap had grown 1.5 GB since the session's start, over its 1 GB limit.
  - `on_first`: its concurrency-1 cell finished, with no swap-outs in its timed window. The
    lid was closed at 18:50:44Z, during the concurrency-4 cell and before any of its runs
    had finished, and the monitor aborted the session.
- **Attempt 8** took HARD at 19:05:42Z with swap at 6,034 MB, after its sixth settle window.
  The first five each had load above 2.5 or a process above 50% CPU.
  - `off_first`: the first server's startup (19:05:42Z to 19:07:43Z) paged 68,864 times, and
    swap grew 1,036 MB. Paging went on into the timed window: by 19:08:07Z there were 1,848
    swap-outs in it, and the monitor aborted the session. By the time the server stopped,
    the window held 51,416 swap-outs. `bench.compare`'s own growth abort also fired, at
    1.8 GB.
  - `on_first` completed from 19:08:27Z to 19:32:30Z, on AC with the lid open throughout.
    It had no swap-outs in any of its 4 timed windows. Its cells' startups paged 244,
    37,696, 0 and 5,044 times. Swap was 7,834 MB at its start. Under Addendum 1's rule 1,
    this is the scored `on_first`. Its files are `ab/on_first.json` and `ab/on_first.md`,
    with its log and monitor record in `ab/on_first_attempt8/`.
- **Attempt 9** (`off_first` only) was stopped at 19:33:08Z, in its settle and before HARD,
  for this addendum.

`off_first` has now paged twice in a row while its first server loaded. A session-wide settle
before HARD cannot prevent that, because the paging starts after HARD, when the model loads.

**What changes.**
1. **A settle before each cell.** `bench.compare` runs with `--settle-swapouts-s 60
   --settle-timeout-s 600`. After a cell's server has started and served its 4 warmup
   requests, and right before its first timed run, compare counts swap-outs over 60-second
   windows. The first window with 0 swap-outs ends the settle. If no window is clean within
   10 minutes, compare aborts the session (exit 4) before that cell's first timed run, and
   the driver releases HARD and reports it. A give-up is reported; it is not a session.
   The windows are recorded in each cell's `pre_run.settle`.
2. **This changes a pre-registered abort.** `bench.compare`'s 1 GB growth abort used to count
   from the session's start. It now counts from each cell's settle end, the start of that
   cell's timed runs (`--swap-growth-from cell`). The limit stays 1 GB. Control approved this
   on 2026-12-12.
   - **Why.** Attempt 7's `off_first` grew 1,507 MB during its first server's startup, and
     attempt 8's grew 1,036 MB. The old count added that to the timed runs. Attempt 7's
     timed window had no swap-outs at all, and still the session was aborted. Once a settle
     shows 0 swap-outs and the monitor's in-window aborts hold, paging during startup does
     not touch the timed numbers.
   - **It applies to every cell in both orders, attempt 8's `on_first` included.** That
     session ran under the old count and passed it: its swap grew at most 177 MB over the
     session's start, by `bench.compare`'s count (201 MB by the monitor's). It also passes
     the new count: in each of its 4 timed windows, swap never rose above the window's
     start. So the change does not alter its status. The verifier rules whether it stands as
     the scored `on_first`, or whether `on_first` runs again under this addendum.
   - **Startup is reported, not hidden.** For each server and each order, the result table
     gives startup swap growth and swap-outs, from the monitor's summary. If one arm pages
     more at startup than the other, that appears as a finding.
3. The driver's gate also requires this addendum on `main`. Both its load checks now also
   fail when the load cannot be read, as the verifier asked on PR 63.

**What stays the same.** The monitor's aborts inside a cell's timed window, which starts at
run 0's first request: any swap-out, or swap growth over 0.25 GB from the window's start. The
settle is before the window, so the monitor counts it as startup, recorded but not aborted on.
Also unchanged: the settle before HARD, the AC and lid rules, and `swap_mb_at_start` on every
row.

**Pairing attempt 8's `on_first` with a later `off_first`.** The rules allow it, and require
it.
- The frozen text says: "The result is the first complete `off_first` session and the first
  complete `on_first` session." Addendum 1's rule 1 scores, for each order, the next complete
  session on AC.
- Nothing requires the two orders to share a HARD hold or a commit. Each is its own
  `bench.compare` run with its own JSON. The frozen "this prediction's merge commit" was
  already replaced by Addendum 1's rule 6, which moves the deploy checkout to `main` before
  each session.
- Attempt 8's `on_first` is the first complete `on_first`, so it is the one scored. A later
  `on_first` would be an extra session: reported, not substituted.

What must match between the scored `on_first` and the `off_first` it is paired with, and is
checked in the result:
- **Code.** The serving code is identical: `git diff` between 53ad645 and the `off_first`'s
  commit is empty for `server/`, `serve.py` and everything else the servers run. Only
  `bench/compare.py`, the driver, the docs and tests may differ. In `bench/compare.py`, only
  the settle and the growth baseline may differ.
- **Flags.** The same servers, in the order's sequence, the same workload, concurrencies,
  runs, requests per run, `max_tokens`, warmup, model, engine, device and
  `--max-swap-gb 0`. The servers' own command lines must match per cell. The settle and
  growth-baseline flags are the only differences, as this addendum adds them.
- **Conditions.** Each session ran on AC with the lid open throughout, with HARD taken after a
  clean settle and no swap-outs in any timed window.
- **Swap at start.** Each session's swap used at start and each cell's `swap_mb_at_start` are
  recorded. They are not required to match, because swap in use drifts with other work on
  this Mac. That is a limit of the pairing.
- **Settle and growth count.** The `on_first` ran without a settle before each cell, and
  with the growth abort counted from the session's start. It needed no settle, since its
  timed windows had no swap-outs, and it passes the growth abort under either count. The
  `off_first` runs with both changes, which only add waiting before timing and move where
  growth is counted from.

The verifier rules on this pairing before the next session runs. If the verifier rules against
it, both orders run again under this addendum and are scored as a pair. Attempt 8's `on_first`
is then reported beside them, with the per-item counterfactual, as Addendum 1's rule 1 does.

**Limit.** The two orders of the result may run about an hour apart or more, with different
swap in use and different background work, on the same code and flags.

### The verifier's rulings on Addendum 4 (2026-12-12, before it merged)

**(b) Attempt 8's `on_first` stands, with no re-run.** It was complete under the rules in force
when it ran: Addendum 3, the growth abort counted from the session's start (it grew at most
177 MB), and the monitor's in-window aborts. It also passes Addendum 4's count per cell.
Addendum 1's rule 1 scores the first complete session of each order, and its numbers have
already been committed and seen. Re-running `on_first` now and scoring the new run would
choose a session after seeing a result, which is what rule 1 prevents. A later `on_first` is
reported as an extra session and never substituted.

**(a) The pairing is allowed, on four conditions.**
1. The `off_first` is the first complete `off_first` under Addendum 4. There are no re-runs
   and no picking. A give-up (exit 4) is reported, and it is not a session.
2. Its recorded commit passes the pairing test, which now also checks two things:
   - `driver/abmon.py` is byte-identical to 53ad645's, since the monitor decides what counts
     as a clean window;
   - `bench/compare.py` is the blob of 7cbe62b, so any later change to it must edit the
     test and go back to the verifier.
3. The servers' command lines are identical for each cell, and so are `bench.compare`'s
   arguments other than the three that Addendum 4 adds. The result checks this.
4. The result states one limit. The `off_first`'s cells waited for a settle, at least 60
   seconds idle after warmup, and the `on_first`'s did not. Each order's ratio is still
   computed within one session, and both arms of the `off_first` get the settle, so neither
   arm gains from it. The result reports each `off_first` cell's `pre_run.settle.waited_s`.

The pairing is valid because the frozen text and rule 1 define the result as the first
complete session of each order, and nothing requires both orders under one HARD hold. Each
order is scored within its own session. The swap in use and the time between the two orders
are a stated limit.

### Addendum 5 (2026-12-13, written and pushed before any further session): the timed processes ran at background priority

**What was found.**
- At 06:45Z on 2026-12-13, control found attempt 14's `bench.compare` (pid 80436) and its
  server (pid 81110) at PRI 4 and nice 10, while the driver and the monitor read PRI 31.
  PRI 4 is macOS's background band (`taskpolicy -b`): E-cores only, with timers coalesced.
  On this Mac a 5 ms sleep under it wakes at a median of about 73 ms.
- **Cause 1.** Every driver of this A/B starts `bench.compare` through `~/Projects/bin/guarded`
  with `GUARDED_OWNER=nanoserve-demo`, under its own HARD lock. Since 2026-12-08, `guarded`
  put any command under `taskpolicy -b` while a lock file existed. `GUARDED_OWNER` kept the
  holder's lock from blocking or stopping its own command. It did not exempt that command
  from `-b`.
- **Cause 2.** zsh's `BG_NICE` option, which is on in scripts too, adds nice +5 to each
  `cmd &`. The driver's `&` and `guarded`'s own `&` together gave compare and its servers
  nice 10.
- **What it covers.** The same driver line appears in `ab.sh`, `ab2.sh`, and `driver/ab3.sh`
  at every commit the driver ran from: 3b58e46, 995403f, 53ad645, 7a8e64a and 1baf642. The
  calibration script ran `bench.admitprof` the same way under its own HARD lock. So all of
  these were measured at background priority:
  - the pilot (`pilot/admitprof_mps.json`, 2026-12-11 02:50Z);
  - the unscored session of 2026-12-11;
  - attempts 4 to 14;
  - attempt 8's scored `on_first`.
- **How it is known.** It was observed directly only in attempt 14. No record kept a process's
  priority, so for the other sessions it follows from the driver line and `guarded`'s rule.
  Attempt 8's rule-off cells at concurrency 1 had TPOT p50 of 41.2, 41.2 and 41.3 ms. Attempt
  13's, which ran the same way, had 40.9, 41.2 and 41.3 ms.
- **What it means.** Both arms of every session ran at the same priority, so each comparison
  within a session was even. But this is not the A/B the rest of this document describes,
  whose timed window is the machine's foreground work. Scheduling on E-cores only, with
  coalesced timers, changes decode step times and the timing of admission, which is what
  the rule acts on.

**Attempt 14** took HARD at 06:06:41Z on 1baf642. After control's report, it was stopped by
hand at 06:49Z by its own process ids, and the lock was released with `rm -f`. It had run 42
minutes against about 25. Most of that was `bench.compare` waiting for a quiet machine: before
its concurrency-1 cell's second run it waited the full 900 s, then ran anyway with the run
flagged. Meanwhile "Claude Helper (Renderer)" used about 1,150% CPU. Compare was waiting
again before the third run when the session was stopped. It is unscored. Its records, with
those of attempts 12 and 13, are in `unscored/`:
- **Attempt 12** (03:56:17Z, 7a8e64a) was aborted when the lid closed at 04:03:21Z. Another
  session's unguarded test runs overlapped its HARD hold.
- **Attempt 13** (04:13:11Z, 7a8e64a) was aborted when AC was lost at 04:25:03Z. Its two
  finished cells had no swap-outs in their timed windows.
- **Attempts 9, 10 and 11** never took HARD. 9 was stopped for Addendum 4. 10 could not move
  the deploy checkout because two untracked files were in the way. 11 gave up in its settle
  before HARD.

The gate log for attempts 10 to 14 is `unscored/gate_attempt10_to_14.log`; attempt 9 is in `unscored/gate_attempt7_to_9.log`.

**What changes.**
1. **Attempt 8's `on_first` is withdrawn from scoring.** The verifier's ruling (b) on Addendum
   4 let it stand under the rules then in force, and those rules did not know that the timed
   processes ran at background priority. This is not a session chosen after seeing a result.
   Every session so far had the same defect, in both orders and both arms, and the rule
   below applies only to sessions that start after this addendum merges. Its files move to
   `unscored/attempt8_2026-12-12T1905Z/` in the result PR. Its numbers are reported beside the
   scored result, with the counterfactual for each item, as Addendum 1's rule 1 does.
   - **What is withdrawn, and which way it went.** Attempt 8's `on_first` (53ad645, started
     2026-12-12T19:08Z) went against item 2. At concurrency 4, the median of its runs' TTFT
     p50 was 364.7 ms with the rule on (runs 168.6, 364.7 and 512.4 ms) and 237.3 ms with it
     off (runs 215.4, 237.3 and 258.6 ms). Item 2 predicts the rule on lower, with ranges
     apart. The means in its table are 348.6 and 237.1 ms. This addendum withdraws a session
     whose numbers went against the prediction, and says so here, before any new session.
   - **In the result's summary**, next to the scored verdict for each item, the result gives
     the verdict that item would have had if attempt 8's `on_first` had been scored in place
     of the new `on_first`. It does not leave this only to a table further down.
2. **Both orders run again, scored afresh.** For each order, the first complete session that
   starts after this addendum is merged is scored. Aborted and extra sessions are reported,
   not substituted.
   - The driver runs both orders in one HARD hold, `off_first` then `on_first`. If a session
     aborts after one order has completed, that order stands as its first complete session,
     and the other order runs in the next session.
   - The two scored orders must have run the same measured code. Between their recorded
     commits, and from 1baf642, nothing in the A/B's import closure may differ. That closure
     is `serve.py`, `server/`, `bench/compare.py` and everything they import, plus
     `driver/abmon.py`. The test that checked attempt 8's pairing is replaced by one that
     checks this.
   - The flags and conditions listed under "Pairing" in Addendum 4 must also match between
     the two orders, and the result checks them.
3. **Normal priority, checked, not assumed.** Normal priority here means PRI 31 and nice 0. A
   busy process reads PRI 31 and nice 0 normally, PRI 4 under `taskpolicy -b`, and nice 10
   under `nice -n 10`.
   - The driver turns off zsh's background nice (`setopt NO_BG_NICE`).
   - After HARD and before any timed work, a probe started through `guarded` exactly as
     compare is started must read PRI 31 and nice 0, and so must the driver itself. Otherwise
     the driver releases the lock and stops (exit 8), and there is no session. Both readings
     go in the gate log, and the driver's heads each order's `<order>_qos.log`.
   - During each order, the driver reads compare and every python process under it every 10
     s, into `<order>_qos.log`. Any other reading aborts the session (exit 91), and no further
     order runs.
   - Control changed `guarded` on 2026-12-13 so that a lock holder's own steps (`GUARDED_OWNER`
     matching the lock) run without `-b`. They also have to run without background nice, and
     the probe checks both.
   - The driver also requires this addendum on `main`.
4. **The pilot and the prediction.** The pushed prediction stays as written. The pilot that
   sized its bands was measured at background priority, and the result says so beside each
   item. The pilot is not re-run before the scored sessions: re-sizing the bands now would
   happen after attempt 8's `on_first` had been seen.

**What stays the same.** The gates and aborts of Addenda 1 to 4:
- AC and the lid;
- the settle before HARD and the settle before each cell;
- the growth abort counted from each cell's settle;
- the monitor's aborts inside each timed window;
- startup reported per server and order.

Also unchanged: `OMP_NUM_THREADS=4`, which `guarded` sets when it is unset, in both arms, as
in every session so far. The result records it as a condition.

**Limits.**
- The live demo on :8790 runs under launchd, as a daemon, at PRI 20, without
  `OMP_NUM_THREADS`. The A/B measures the rule at normal priority. It does not reproduce the
  deployment's scheduling class.
- Whether background priority changed the rule's effect is not known until the new sessions
  run. Attempt 8's `on_first` is reported beside them.
- Other work on the Mac can still slow a session down. `bench.compare` waits for a quiet
  machine before each run, and flags a run that it starts without one; the result reports
  any flagged run.
