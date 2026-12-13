# attempt 13 (off_first), 2026-12-13: unscored

- HARD taken 04:13:11Z after a clean 60 s settle (git 7a8e64a, swap 8,102 MB, load 2.32, nothing hot, AC, lid open).
- Two cells ran to the end of their timed windows, both with 0 swap-outs in the window:
  - nanoserve/paged c1: settle waited 60.1 s; startup paged 9,716 swap-outs (+136 MB); timed window 04:15:19 to 04:19:02Z.
  - nanoserve/paged c4: settle waited 60.2 s; startup paged 0; timed window 04:21:04 to 04:22:14Z.
- **Abort (rule 3, in-window): AC lost at 04:25:03Z,** during the third cell (nanoserve_default). The lock was released with rm at 04:25:08Z. pmset then reported battery at 92%, discharging.
- Nothing is scored. The session is not complete, and cells from an aborted session are never substituted. The first complete off_first under Addendum 4 is still to come; attempt 14 is next.
