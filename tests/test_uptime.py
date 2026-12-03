from bench.uptime import load, report

ROWS = """utc_iso,http_code,seconds
2026-12-03T22:00:00Z,200,0.31
2026-12-03T22:15:00Z,200,0.29
2026-12-03T22:30:00Z,000,20.00
2026-12-03T22:45:00Z,502,0.10
2026-12-03T23:00:00Z,200,0.33
2026-12-03T23:45:00Z,200,0.30
"""


def test_report_counts_probes_outages_and_gaps(tmp_path):
    p = tmp_path / "probes.csv"
    p.write_text(ROWS)
    r = report(load(str(p)))
    assert (r.probes, r.up, r.outages) == (6, 4, 1)
    assert round(r.uptime_pct, 2) == 66.67
    assert r.longest_outage_min == 30.0  # 22:30 down -> 23:00 up
    assert r.largest_gap_min == 45.0  # a skipped schedule is a gap, not downtime


def test_still_down_at_the_end_and_empty(tmp_path):
    p = tmp_path / "probes.csv"
    p.write_text(
        "2026-12-03T22:00:00Z,200,0.3\n2026-12-03T22:15:00Z,000,20\n2026-12-03T22:30:00Z,000,20\n"
    )
    r = report(load(str(p)))
    assert r.outages == 1 and r.longest_outage_min == 15.0
    assert report([]).probes == 0
