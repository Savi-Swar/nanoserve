# attempt 12 (off_first), 2026-12-13: unscored

- HARD taken 03:56:17Z after a clean 60 s settle (git 7a8e64a, swap 7,218 MB, load 2.09, nothing hot).
- **Abort (rule 3, in-window):** the lid closed at 04:03:21Z, during the first cell (nanoserve/paged c1, run 0 of 3 done). Control reports Savi closed it himself; it was not part of his sleep-setting change. The lock was released with rm at 04:03:27Z.
- **Second contaminant (reported by search via control):** search ran 11 unguarded pytest runs, each using about 1 core and run one after another, from about 03:53Z to 04:00Z. These overlap the HARD lock from 03:56:17Z, and they may account for some of the 10,596 swap-outs in the cell's timed window (03:58:35Z to 04:03:27Z). The gate's hot() check saw no process above 50% CPU at HARD (03:56:17Z). The monitor's foreign-CPU list in run 0 shows only `top` at 50.6%, and spotlightknowledged.updater (131%) delayed run 1.
- Startup paged 68,464 swap-outs (+974 MB); the timed window paged 10,596 (+38 MB).
- Nothing is scored. The first complete off_first under Addendum 4 is still to come; attempt 13 is next.
