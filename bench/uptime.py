"""Uptime of the public endpoint, from an outside probe log.

.github/workflows/uptime.yml curls the public /healthz from a GitHub runner
every 15 minutes and appends one CSV row to uptime/probes.csv on the
`uptime` branch:

    utc_iso,http_code,seconds

A probe is up when the code is 200 within the timeout. Uptime is up probes
over all probes. A scheduled run GitHub skips or delays is simply not a
probe: it is neither up nor down, and the report shows the probe count and
the largest gap between probes so a thin record is visible. Stdlib only.

    python -m bench.uptime report uptime/probes.csv
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import sys
from dataclasses import asdict, dataclass


@dataclass
class Report:
    probes: int
    up: int
    uptime_pct: float
    first: str | None
    last: str | None
    span_days: float
    largest_gap_min: float
    longest_outage_min: float  # first failed probe to the next good one
    outages: int


def _ts(s: str) -> dt.datetime:
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))


def load(path: str) -> list[tuple[dt.datetime, bool]]:
    rows = []
    with open(path, newline="") as f:
        for r in csv.reader(f):
            if not r or r[0].startswith("#") or r[0] == "utc_iso":
                continue
            rows.append((_ts(r[0]), r[1].strip() == "200"))
    rows.sort()
    return rows


def report(rows: list[tuple[dt.datetime, bool]]) -> Report:
    if not rows:
        return Report(0, 0, 0.0, None, None, 0.0, 0.0, 0.0, 0)
    up = sum(ok for _, ok in rows)
    gaps = [(b[0] - a[0]).total_seconds() / 60 for a, b in zip(rows, rows[1:])]
    outages, longest, down_since = 0, 0.0, None
    for t, ok in rows:
        if not ok and down_since is None:
            down_since, outages = t, outages + 1
        elif ok and down_since is not None:
            longest = max(longest, (t - down_since).total_seconds() / 60)
            down_since = None
    if down_since is not None:  # still down at the last probe
        longest = max(longest, (rows[-1][0] - down_since).total_seconds() / 60)
    return Report(
        probes=len(rows),
        up=up,
        uptime_pct=100.0 * up / len(rows),
        first=rows[0][0].isoformat(),
        last=rows[-1][0].isoformat(),
        span_days=(rows[-1][0] - rows[0][0]).total_seconds() / 86400,
        largest_gap_min=max(gaps, default=0.0),
        longest_outage_min=longest,
        outages=outages,
    )


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("report")
    r.add_argument("csv")
    a = p.parse_args(argv)
    print(json.dumps(asdict(report(load(a.csv))), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
