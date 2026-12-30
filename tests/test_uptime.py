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


# ---- host state: the endpoint runs on a laptop, so split probes by whether
# it was awake (pmset -g log), and report awake-only uptime beside the total

PMSET = """\
2026-12-10 09:00:00 -0500 Assertions          \tPID 1(x) Created Foo
2026-12-10 10:00:00 -0500 Sleep               \tEntering Sleep state due to 'Clamshell Sleep':TCPKeepAlive=active Using Batt (Charge:50%) 600 secs
2026-12-10 10:10:00 -0500 DarkWake            \tDarkWake from Deep Idle [CDNP] : due to rtc Using BATT (Charge:49%) 5 secs
2026-12-10 10:10:05 -0500 Sleep               \tEntering Sleep state due to 'Maintenance Sleep':TCPKeepAlive=active Using Batt (Charge:49%) 300 secs
2026-12-10 10:15:05 -0500 Wake Requests       \t[*process=dasd request=SleepService deltaSecs=900]
2026-12-10 10:15:05 -0500 Wake                \tWake from Deep Idle [CDNVA] : due to UserActivity Using AC (Charge:49%)
"""


def _host(tmp_path, now="2026-12-10T16:00:00Z"):
    import datetime as dt

    from bench import uptime

    rec = uptime.host_sleep(PMSET.splitlines(True), uptime._ts(now))
    p = tmp_path / "host.json"
    p.write_text(uptime.dump_host(rec))
    assert json.loads(p.read_text()) == rec
    return uptime, rec, uptime.load_host(str(p)), dt


import json  # noqa: E402


def test_host_sleep_record_from_pmset(tmp_path):
    uptime, rec, _, _ = _host(tmp_path)
    assert rec["covered_from"] == "2026-12-10T14:00:00Z"  # the log's first entry
    assert rec["covered_to"] == "2026-12-10T16:00:00Z"  # the export
    assert rec["pad_s"] == 90.0
    assert rec["intervals"] == [
        [
            "2026-12-10T15:00:00Z",
            "2026-12-10T15:10:00Z",
            "DarkWake",
            "Clamshell Sleep",
            "battery",
        ],
        [
            "2026-12-10T15:10:05Z",
            "2026-12-10T15:15:05Z",
            "Wake",
            "Maintenance Sleep",
            "battery",
        ],
    ]


def test_host_state_awake_asleep_and_unknown(tmp_path):
    uptime, _, h, _ = _host(tmp_path)
    t = uptime._ts
    assert (
        uptime.host_state(t("2026-12-10T13:59:59Z"), h) == "unknown"
    )  # before the log
    assert uptime.host_state(t("2026-12-10T14:30:00Z"), h) == "awake"
    assert uptime.host_state(t("2026-12-10T14:58:29Z"), h) == "awake"  # 91 s before
    assert uptime.host_state(t("2026-12-10T14:58:30Z"), h) == "asleep"  # 90 s pad
    assert uptime.host_state(t("2026-12-10T15:05:00Z"), h) == "asleep"
    assert (
        uptime.host_state(t("2026-12-10T15:10:02Z"), h) == "asleep"
    )  # dark wake, padded
    assert uptime.host_state(t("2026-12-10T15:16:35Z"), h) == "asleep"
    assert uptime.host_state(t("2026-12-10T15:16:36Z"), h) == "awake"
    assert (
        uptime.host_state(t("2026-12-10T16:00:01Z"), h) == "unknown"
    )  # after the export
    assert uptime.host_state(t("2026-12-10T14:30:00Z"), None) == "unknown"


def test_overlapping_intervals_use_the_longest_end(tmp_path):
    from bench import uptime

    rec = {
        "covered_from": "2026-12-10T00:00:00Z",
        "covered_to": "2026-12-11T00:00:00Z",
        "pad_s": 0,
        "intervals": [  # a long sleep, then a short one starting inside it
            ["2026-12-10T01:00:00Z", "2026-12-10T05:00:00Z", "Wake", "x", "AC"],
            ["2026-12-10T02:00:00Z", "2026-12-10T02:01:00Z", "Wake", "x", "AC"],
        ],
    }
    p = tmp_path / "h.json"
    p.write_text(json.dumps(rec))
    h = uptime.load_host(str(p))
    assert uptime.host_state(uptime._ts("2026-12-10T04:00:00Z"), h) == "asleep"
    assert uptime.host_state(uptime._ts("2026-12-10T05:00:01Z"), h) == "awake"


def test_split_and_status_page_by_host_state(tmp_path):
    uptime, _, h, dt = _host(tmp_path)
    probes = tmp_path / "p.csv"
    probes.write_text(
        "utc_iso,http_code,seconds\n"
        "2026-12-10T13:30:00Z,000,0.2\n"  # unknown, down
        "2026-12-10T14:30:00Z,200,0.3\n"  # awake, up
        "2026-12-10T14:45:00Z,000,20\n"  # awake, down
        "2026-12-10T15:05:00Z,000,0.2\n"  # asleep, down
        "2026-12-10T15:10:02Z,200,0.4\n"  # asleep (dark wake), up
        "2026-12-10T15:30:00Z,200,0.3\n"  # awake, up
    )
    rows = uptime.load(str(probes))
    s = uptime.split(rows, h)
    assert (s.awake, s.awake_up, s.asleep, s.asleep_up, s.unknown, s.unknown_up) == (
        3,
        2,
        2,
        1,
        1,
        0,
    )
    assert round(s.awake_uptime_pct, 3) == 66.667
    assert uptime.split(rows, None).unknown == 6
    assert uptime.split([], h).awake_uptime_pct is None

    now = dt.datetime(2026, 12, 10, 16, 0, tzinfo=dt.timezone.utc)
    uptime.render(
        str(probes),
        str(tmp_path / "out"),
        "https://x",
        now=now,
        host_path=str(tmp_path / "host.json"),
    )
    md = (tmp_path / "out" / "STATUS.md").read_text()
    assert "runs on a laptop" in md and "down while the laptop sleeps" in md
    assert "No availability is claimed beyond the measured figures" in md
    assert "| 24 hours | 3 | 2 | 66.667% | 2 | 1 | 1 |" in md
    assert "| 24 hours | 6 | 50.000% |" in md  # the overall figure stays
    assert "covering 2026-12-10 14:00 UTC onward" in md
    assert "unknown, not awake" in md

    uptime.render(str(probes), str(tmp_path / "out2"), "https://x", now=now)
    md2 = (tmp_path / "out2" / "STATUS.md").read_text()
    assert "runs on a laptop" in md2
    assert "every probe's host state is unknown" in md2


def test_render_runs_as_a_standalone_script(tmp_path):
    """The uptime workflow runs `python3 src/bench/uptime.py render` from a
    sparse checkout, so render must not import the bench package."""
    import subprocess
    import sys
    from pathlib import Path

    uptime_py = Path(__file__).resolve().parents[1] / "bench" / "uptime.py"
    _, rec, _, _ = _host(tmp_path)
    (tmp_path / "p.csv").write_text(
        "utc_iso,http_code,seconds\n2026-12-10T14:30:00Z,200,0.3\n"
    )
    r = subprocess.run(
        [
            sys.executable,
            "-I",
            str(uptime_py),
            "render",
            "p.csv",
            "--out",
            "out",
            "--host-sleep",
            "host.json",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr
    assert "## By the host's state" in (tmp_path / "out" / "STATUS.md").read_text()


# ---- the committed snapshot: README and docs/outage_2026-12-12.md figures

SNAP = "results/uptime/probes_20261213T0353Z.csv"
HOST = "results/uptime/host_sleep.json"
SPLIT = "results/uptime/split_20261213T0353Z.json"


def _root():
    from pathlib import Path

    return Path(__file__).resolve().parents[1]


def test_committed_split_recomputes():
    from dataclasses import asdict

    from bench import uptime

    root = _root()
    rows = uptime.load(str(root / SNAP))
    got = asdict(uptime.report(rows))
    h = uptime.split(rows, uptime.load_host(str(root / HOST)))
    got["by_host_state"] = asdict(h) | {"awake_uptime_pct": h.awake_uptime_pct}
    assert json.loads((root / SPLIT).read_text()) == got


def test_readme_and_outage_note_figures_match_the_snapshot():
    import datetime as dt

    from bench import uptime
    from tests.test_readme_numbers import directed

    root = _root()
    rows = uptime.load(str(root / SNAP))
    host = uptime.load_host(str(root / HOST))
    r, s = uptime.report(rows), uptime.split(rows, host)
    readme = (root / "README.md").read_text()
    # our uptime rounds down in README.md; the outage note below keeps the
    # nearest
    up_pct = directed(r.uptime_pct, "{:.2f}", "down")
    awake_pct = directed(s.awake_uptime_pct, "{:.2f}", "down")
    for fig in (
        f"{r.up} of {r.probes} probes ({up_pct}%)",
        f"Of the {s.awake} probes with the host awake, {s.awake_up} were up "
        f"({awake_pct}%)",
        f"of the {s.asleep} with it asleep, {s.asleep_up} were",
        f"{s.unknown} fall outside the sleep record",
        f"All {s.awake - s.awake_up} failures with the host awake",
        f"{awake_pct}% of probes up while the host was awake against {up_pct}% overall",
        f"the sleep record, which starts on {host['_from']:%-d} December",
    ):
        assert " ".join(fig.split()) in " ".join(readme.split()), fig

    # the outage note: probes since 12-09 by host state, and the awake failures
    note = (root / "docs" / "outage_2026-12-12.md").read_text()
    since = [(t, ok) for t, ok in rows if t >= uptime._ts("2026-12-09T00:00:00Z")]
    s9 = uptime.split(since, host)
    awake_down = [
        t.strftime("%Y-%m-%dT%H:%M:%SZ")
        for t, ok in since
        if not ok and uptime.host_state(t, host) == "awake"
    ]
    assert awake_down == [
        "2026-12-10T03:30:55Z",
        "2026-12-10T03:46:17Z",
        "2026-12-10T04:01:38Z",
        "2026-12-10T04:17:00Z",
        "2026-12-10T04:32:22Z",
        "2026-12-10T04:47:44Z",
        "2026-12-10T05:03:05Z",
        "2026-12-13T02:53:00Z",
        "2026-12-13T03:08:22Z",
    ]
    # the power of the latest sleep interval at or before each asleep failure
    iv = sorted((uptime._ts(a), b, w, why, pw) for a, b, w, why, pw in host_rows(root))
    pad = dt.timedelta(seconds=host["pad_s"])
    power = {"battery": 0, "AC": 0}
    for t, ok in since:
        if not ok and uptime.host_state(t, host) == "asleep":
            power[max(x for x in iv if x[0] <= t + pad)[4]] += 1
    down = len(since) - s9.awake_up - s9.asleep_up
    flat = " ".join(note.split())
    for fig in (
        f"{len(since)} probes since 12-09, {down} failed",
        f"| host asleep | {s9.asleep} | {s9.asleep_up} | {s9.asleep - s9.asleep_up} |",
        f"| host awake | {s9.awake} | {s9.awake_up} | {s9.awake - s9.awake_up} |",
        f"{power['battery']} on battery and {power['AC']} on AC",
        f"{r.up} of {r.probes} probes were up overall ({r.uptime_pct:.2f}%)",
        f"{s.awake_up} of {s.awake} with the host awake ({s.awake_uptime_pct:.2f}%)",
    ):
        assert fig in flat, fig
    for t in awake_down:
        assert t[11:16] in note


def host_rows(root):
    return json.loads((root / HOST).read_text())["intervals"]
