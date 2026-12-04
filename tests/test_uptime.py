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


def test_render_status_page(tmp_path):
    import datetime as dt

    from bench import uptime

    csv_path = tmp_path / "p.csv"
    csv_path.write_text(
        "utc_iso,http_code,seconds\n"
        "2026-12-01T00:00:00Z,200,0.2\n"
        "2026-12-02T00:00:00Z,200,0.2\n"
        "2026-12-02T00:15:00Z,000,20\n"
        "2026-12-02T00:30:00Z,200,0.2\n"
        "2026-12-03T00:00:00Z,200,0.2\n"
    )
    now = dt.datetime(2026, 12, 3, 1, 0, tzinfo=dt.timezone.utc)
    uptime.render(str(csv_path), str(tmp_path / "out"), "https://x", now=now)
    md = (tmp_path / "out" / "STATUS.md").read_text()
    svg = (tmp_path / "out" / "status.svg").read_text()
    assert "**Current: up at 2026-12-03 00:00 UTC**" in md
    assert "| 24 hours | 1 | 100.000% | 0 |" in md
    assert "| 7 days | 5 | 80.000% | 1 | 15 min |" in md
    assert svg.count("<rect") == 90
    # 12-01 all up (green), 12-02 one of three down (red), 11-30 no data (grey)
    assert "2026-12-01: 1/1 up" in svg and "2026-12-02: 2/3 up" in svg
    days = uptime.daily(uptime.load(str(csv_path)), now.date())
    assert [uptime.bar_color(n, u) for _, n, u in days[-4:]] == [
        "#c9ccd1",
        "#2da44e",
        "#cf222e",
        "#2da44e",
    ]
