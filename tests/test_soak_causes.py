"""bench/soak_causes.py: sleep intervals from `pmset -g log`, and the split
of soak failures into asleep and awake."""

import csv
import json
import os

import pytest

from bench import soak
from bench import soak_causes as sc

# a pmset excerpt in local time (-0500); "Wake Requests" and "WakeDetails"
# rows follow every sleep and must not end it
PMSET = """\
2026-12-05 00:00:00 -0500 Sleep               \tEntering Sleep state due to 'Clamshell Sleep':TCPKeepAlive=active Using Batt (Charge:77%) 120 secs
2026-12-05 00:00:01 -0500 Wake Requests       \t[process=dasd request=SleepService deltaSecs=1061]
2026-12-05 00:00:01 -0500 PM Client Acks      \tDelays to Sleep notifications: [com.apple.bluetooth.sleep is slow(1541 ms)]
2026-12-05 00:10:00 -0500 DarkWake            \tDarkWake from Deep Idle [CDNP] : due to rtc/Maintenance Using BATT
2026-12-05 00:10:00 -0500 WakeDetails         \tDriverReason:NUB.SPMI0.SW3 - DriverDetails:
2026-12-05 00:10:20 -0500 Sleep               \tEntering Sleep state due to 'Maintenance Sleep':TCPKeepAlive=active Using Batt (Charge:72%) 2 secs
2026-12-05 00:30:00 -0500 Wake                \tWake from Deep Idle [CDNVA] : due to lid Using AC
2026-12-05 00:31:00 -0500 Assertions          \tPID 1(caffeinate) Summary PreventSystemSleep
"""


def test_sleep_intervals_skip_wake_request_rows():
    iv = sc.sleep_intervals(PMSET.splitlines(keepends=True))
    assert iv == [
        {
            "start_utc": "2026-12-05T05:00:00Z",
            "end_utc": "2026-12-05T05:10:00Z",
            "woke_by": "DarkWake",
            "reason": "Clamshell Sleep",
            "power": "battery",
        },
        {
            "start_utc": "2026-12-05T05:10:20Z",
            "end_utc": "2026-12-05T05:30:00Z",
            "woke_by": "Wake",
            "reason": "Maintenance Sleep",
            "power": "battery",
        },
    ]


def _leg(tmp_path, rows):
    d = tmp_path / "soak"
    d.mkdir()
    with open(d / "leg-01.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=soak.FIELDS)
        w.writeheader()
        for t, kind, code, err in rows:
            w.writerow(
                {
                    "utc_iso": t,
                    "leg": 1,
                    "kind": kind,
                    "code": code,
                    "ttft_s": "0.1" if code == 200 else "",
                    "total_s": "0.5",
                    "tokens": 4 if code == 200 else 0,
                    "error": err,
                }
            )
    return str(d)


def _sleep_csv(tmp_path):
    p = tmp_path / "sleep.csv"
    iv = sc.sleep_intervals(PMSET.splitlines(keepends=True))
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sc.SLEEP_FIELDS)
        w.writeheader()
        w.writerows(iv)
    return sc.load_sleep(str(p))


ROWS = [
    ("2026-12-05T04:50:00Z", "chat", 200, ""),  # awake
    ("2026-12-05T04:59:20Z", "chat", 0, "URLError"),  # 40 s before sleep
    ("2026-12-05T05:05:00Z", "chat", 0, "URLError"),  # asleep
    ("2026-12-05T05:05:30Z", "health", 0, "URLError"),  # asleep
    ("2026-12-05T05:20:00Z", "burst", 503, "Service Unavailable"),  # asleep, burst
    ("2026-12-05T05:40:00Z", "chat", 429, "retry-after=1"),  # awake, server
    ("2026-12-05T05:45:00Z", "health", 0, "URLError"),  # awake, excluded
    ("2026-12-05T05:50:00Z", "health", 200, ""),  # awake
]


def test_failures_split_by_sleep_with_pads(tmp_path):
    rows = soak.load(_leg(tmp_path, ROWS))
    ex = [sc._window("2026-12-05T05:44:00Z,2026-12-05T05:46:00Z,manual stop")]
    r = sc.analyze(rows, _sleep_csv(tmp_path), ex, pad_s=60)
    assert r["mac_asleep_h"] == pytest.approx((10 * 60 + 19 * 60 + 40) / 3600, abs=0.01)
    assert r["excluded_windows"] == [
        {
            "from": "2026-12-05T05:44:00Z",
            "to": "2026-12-05T05:46:00Z",
            "why": "manual stop",
            "rows": 1,
            "failures": 1,
        }
    ]
    c, h = r["chat"], r["health"]
    assert (c["n"], c["ok"]) == (4, 1)
    # the request 40 s before sleep counts as asleep once the pad is 40 s
    assert c["failures_asleep_by_pad"] == {"0": 1, "30": 1, "90": 2, "180": 2}
    assert (c["awake_n"], c["awake_ok"]) == (2, 1)
    assert c["failures_awake"] == [
        {
            "utc_iso": "2026-12-05T05:40:00Z",
            "leg": "1",
            "code": 429,
            "error": "retry-after=1",
        }
    ]
    # the excluded health failure is in neither count
    assert (h["n"], h["ok"], h["awake_n"], h["awake_ok"]) == (2, 1, 1, 1)
    assert r["burst"]["codes"] == {"503": 1}
    assert r["burst"]["codes_awake"] == {}


def test_cli_writes_the_json(tmp_path, monkeypatch, capsys):
    d = _leg(tmp_path, ROWS)
    sp = tmp_path / "s.csv"
    monkeypatch.setattr("sys.stdin", __import__("io").StringIO(PMSET))
    assert sc.main(["sleep", "--out", str(sp)]) == 0
    out = tmp_path / "causes.json"
    assert sc.main(["analyze", d, "--sleep", str(sp), "--out", str(out)]) == 0
    res = json.loads(out.read_text())
    assert res["chat"]["n"] == 4 and res["health"]["n"] == 3
    assert os.path.exists(sp)
    assert "Mac asleep" in capsys.readouterr().out


def test_overlapping_sleep_intervals_count_once(tmp_path):
    """Two Sleep lines before a wake give overlapping intervals: hours
    asleep are their union, and the split by power adds up to it."""
    rows = soak.load(_leg(tmp_path, ROWS))
    sl = [
        {"a": soak._ts(a), "b": soak._ts(b), "reason": r, "power": p}
        for a, b, r, p in (
            ("2026-12-05T05:00:00Z", "2026-12-05T05:30:00Z", "Clamshell Sleep", "AC"),
            (
                "2026-12-05T05:10:00Z",
                "2026-12-05T05:40:00Z",
                "Maintenance Sleep",
                "battery",
            ),
        )
    ]
    r = sc.analyze(rows, sl, pad_s=0)
    assert r["mac_asleep_h"] == pytest.approx(40 / 60, abs=0.01)
    assert r["mac_asleep_h_by_power"] == {
        "AC": 0.5,
        "battery": pytest.approx(1 / 6, abs=0.01),
    }
    assert sum(r["mac_asleep_h_by_reason"].values()) == pytest.approx(
        r["mac_asleep_h"], abs=0.02
    )
    assert r["chat"]["awake_by_pad"]["0"]["n"] == r["chat"]["awake_n"]
