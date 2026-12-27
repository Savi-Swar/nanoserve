# attempt 14 (off_first), 2026-12-13: unscored

- HARD taken 06:06:41Z after a clean 60 s settle: git 1baf642, swap 5,859 MB, load 2.48, nothing hot, AC, lid open.
- At 06:45Z control found bench.compare (pid 80436) and its server, serve.py (pid 81110), at PRI 4 and nice 10. That is guarded's `taskpolicy -b` under a lock file, plus zsh's background nice, applied twice. The driver and the monitor were at PRI 31. See Addendum 5.
- Stopped by hand at 06:49Z, by its own pids: driver 26997, guarded 80353, abmon 80354, compare 80436, serve.py 81110. All exited on TERM. The lock was released with rm -f.
- Progress: nanoserve/paged c1 had run 0 (TPOT p50 42.2 ms) and run 1 (TPOT p50 41.1 ms) done. Before run 1, compare waited the full 900 s for a quiet machine, then ran anyway, flagged; a desktop app's renderer process was at about 1,150% CPU. Compare was waiting again before run 2 when it was stopped.
- compare wrote no JSON (it was stopped mid-cell), and the monitor wrote no summary (it was stopped too). Only the compare log is committed.
- Nothing is scored.

## Correction, 2026-12-13 (result PR)

The line above saying compare wrote no JSON is wrong. Compare had written a partial `off_first.json`: git 1baf642, nanoserve/paged c1 runs 0 and 1, `complete: false`. It was found untracked in the deploy worktree (~/Projects/nanoserve-demo) after Addendum 5 merged, and it is committed here as `off_first.json`. Nothing is scored.
