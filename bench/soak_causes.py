"""Why the public soak failed: the host's sleep, the tunnel, or the server.

The soak client (bench/soak.py) runs on GitHub runners and records what a
user sees, so its failures mix three causes: the Mac asleep (nothing
answers, the TLS handshake through Tailscale Funnel ends early, code 0), the
tunnel or server unreachable while the Mac is awake (code 0 or 502), and
the server answering with an error (5xx, or a 429 on the steady load).

This joins the soak's leg CSVs with the Mac's sleep intervals, taken from
`pmset -g log`, and splits every failure by whether the Mac was asleep
within `pad` seconds of it. The pad covers a request sent just before sleep
that times out during it (chat requests time out after 60 s) and the
seconds after a wake before the tunnel reconnects. The split is reported
for several pads, so it does not hang on one choice.

Burst rows are reported apart, as bench/soak.py does: a burst sends more
requests than the public config's queue holds, so 429s and 503s there are
the limiter and the queue shedding load.

    pmset -g log | python -m bench.soak_causes sleep --out soak/<id>/mac_sleep.csv
    python -m bench.soak_causes analyze soak/<id> --sleep soak/<id>/mac_sleep.csv \\
        --exclude 2026-12-07T01:58:13Z,2026-12-07T02:03:40Z,"manual stop" \\
        --out soak/<id>/causes.json
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import re
import sys

from bench import soak

PADS_S = (0, 30, 90, 180)
PAD_S = 90
# the event name, then the column's padding: "Wake Requests" and the like
# are other rows
_PM = re.compile(
    r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d [-+]\d{4}) (Sleep|Wake|DarkWake)(?: {2,}|\t)\s*(.*)$"
)
SLEEP_FIELDS = ["start_utc", "end_utc", "woke_by", "reason", "power"]


def _iso(t: dt.datetime) -> str:
    return t.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sleep_intervals(lines) -> list[dict]:
    """One interval per `Sleep` line of `pmset -g log`: from it to the next
    `Wake` or `DarkWake`. A dark wake runs maintenance with the display off;
    it ends the interval, because the network is briefly up during it."""
    ev = []
    for line in lines:
        m = _PM.match(line.rstrip("\n"))
        if m:
            t = dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S %z")
            ev.append((t.astimezone(dt.timezone.utc), m.group(2), m.group(3)))
    ev.sort(key=lambda e: e[0])
    out = []
    for i, (t, kind, detail) in enumerate(ev):
        if kind != "Sleep":
            continue
        nxt = next((e for e in ev[i + 1 :] if e[1] != "Sleep"), None)
        if nxt is None:
            continue
        r = re.search(r"due to '([^']+)'", detail)
        power = (
            "AC" if "Using AC" in detail else "battery" if "Using Bat" in detail else ""
        )
        out.append(
            {
                "start_utc": _iso(t),
                "end_utc": _iso(nxt[0]),
                "woke_by": nxt[1],
                "reason": r.group(1) if r else "",
                "power": power,
            }
        )
    return out


def load_sleep(path: str) -> list[dict]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["a"], r["b"] = soak._ts(r["start_utc"]), soak._ts(r["end_utc"])
    return rows


def _asleep(t: dt.datetime, sl: list[dict], pad_s: float) -> bool:
    p = dt.timedelta(seconds=pad_s)
    return any(s["a"] - p <= t <= s["b"] + p for s in sl)


def _excluded(t: dt.datetime, ex: list[tuple]) -> str | None:
    for a, b, why in ex:
        if a <= t <= b:
            return why
    return None


def analyze(
    rows: list[dict], sl: list[dict], exclude: list[tuple] = (), pad_s: float = PAD_S
) -> dict:
    if not rows:
        return {"rows": 0}
    t0, t1 = rows[0]["t"], rows[-1]["t"]
    inside = [s for s in sl if s["b"] >= t0 and s["a"] <= t1]
    by_reason: dict = {}
    for s in inside:
        k = f"{s['reason']} ({s['power']})"
        by_reason[k] = by_reason.get(k, 0) + 1
    # a Sleep line can follow another before the wake, so intervals can
    # overlap: hours asleep are their union, and each interval is credited
    # only with time no earlier one covered, so the split by power and
    # reason adds up to the union
    asleep_s, upto = 0.0, t0
    by_power_s: dict = {}
    by_reason_s: dict = {}
    for s in sorted(inside, key=lambda s: s["a"]):
        a, b = max(s["a"], upto, t0), min(s["b"], t1)
        if b > a:
            d = (b - a).total_seconds()
            asleep_s += d
            by_power_s[s["power"]] = by_power_s.get(s["power"], 0.0) + d
            k = f"{s['reason']} ({s['power']})"
            by_reason_s[k] = by_reason_s.get(k, 0.0) + d
        upto = max(upto, s["b"])
    out: dict = {
        "first": rows[0]["utc_iso"],
        "last": rows[-1]["utc_iso"],
        "span_h": round((t1 - t0).total_seconds() / 3600, 2),
        "mac_asleep_h": round(asleep_s / 3600, 2),
        "mac_asleep_h_by_power": {
            k: round(v / 3600, 2) for k, v in sorted(by_power_s.items())
        },
        "mac_asleep_h_by_reason": {
            k: round(v / 3600, 2) for k, v in sorted(by_reason_s.items())
        },
        "sleep_entries": len(inside),
        "sleep_entries_by_reason": dict(sorted(by_reason.items())),
        "pad_s": pad_s,
        "excluded_windows": [
            {
                "from": _iso(a),
                "to": _iso(b),
                "why": why,
                "rows": sum(1 for r in rows if a <= r["t"] <= b),
                "failures": sum(
                    1
                    for r in rows
                    if a <= r["t"] <= b and r["kind"] != "burst" and not soak._ok(r)
                ),
            }
            for a, b, why in exclude
        ],
    }
    for kind in ("chat", "health"):
        rs = [r for r in rows if r["kind"] == kind and not _excluded(r["t"], exclude)]
        fails = [r for r in rs if not soak._ok(r)]
        awake = [r for r in rs if not _asleep(r["t"], inside, pad_s)]
        k = {
            "n": len(rs),
            "ok": len(rs) - len(fails),
            "availability_pct": round(100.0 * (len(rs) - len(fails)) / len(rs), 3),
            "failures_by_code": dict(
                sorted(soak._count(str(r["code"]) for r in fails).items())
            ),
            "awake_n": len(awake),
            "awake_ok": sum(1 for r in awake if soak._ok(r)),
            "awake_failures_by_code": dict(
                sorted(
                    soak._count(
                        str(r["code"]) for r in awake if not soak._ok(r)
                    ).items()
                )
            ),
            "failures_asleep_by_pad": {
                str(p): sum(1 for r in fails if _asleep(r["t"], inside, p))
                for p in PADS_S
            },
            # "awake" = more than the pad from any sleep interval; the
            # padded zone is in neither count
            "awake_by_pad": {
                str(p): {
                    "n": len(aw := [r for r in rs if not _asleep(r["t"], inside, p)]),
                    "ok": sum(1 for r in aw if soak._ok(r)),
                }
                for p in PADS_S
            },
        }
        k["awake_availability_pct"] = (
            round(100.0 * k["awake_ok"] / k["awake_n"], 3) if awake else None
        )
        k["failures_awake"] = [
            {f: r[f] for f in ("utc_iso", "leg", "code", "error")}
            for r in awake
            if not soak._ok(r)
        ]
        out[kind] = k
    burst = [r for r in rows if r["kind"] == "burst"]
    out["burst"] = {
        "n": len(burst),
        "codes": dict(sorted(soak._count(str(r["code"]) for r in burst).items())),
        "codes_awake": dict(
            sorted(
                soak._count(
                    str(r["code"]) for r in burst if not _asleep(r["t"], inside, pad_s)
                ).items()
            )
        ),
        "rows_502": [
            {
                "utc_iso": r["utc_iso"],
                "leg": r["leg"],
                "asleep": _asleep(r["t"], inside, pad_s),
            }
            for r in burst
            if r["code"] == 502
        ],
        "errors_5xx": dict(
            sorted(soak._count(r["error"] for r in burst if r["code"] >= 500).items())
        ),
    }
    return out


def _window(s: str) -> tuple:
    a, b, *why = s.split(",", 2)
    return soak._ts(a), soak._ts(b), (why[0] if why else "")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sleep", help="pmset -g log on stdin -> sleep intervals CSV")
    s.add_argument(
        "--since", default=None, help="drop intervals ending before (UTC ISO)"
    )
    s.add_argument(
        "--until", default=None, help="drop intervals starting after (UTC ISO)"
    )
    s.add_argument("--out", required=True)
    a_ = sub.add_parser("analyze")
    a_.add_argument("soak_dir")
    a_.add_argument("--sleep", required=True)
    a_.add_argument("--exclude", action="append", default=[], help="from,to[,why]")
    a_.add_argument("--pad", type=float, default=PAD_S)
    a_.add_argument("--out", default=None)
    a = p.parse_args(argv)
    if a.cmd == "sleep":
        iv = sleep_intervals(sys.stdin)
        if a.since:
            iv = [r for r in iv if r["end_utc"] >= a.since]
        if a.until:
            iv = [r for r in iv if r["start_utc"] <= a.until]
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=SLEEP_FIELDS)
            w.writeheader()
            w.writerows(iv)
        print(f"{len(iv)} sleep intervals -> {a.out}")
        return 0
    res = analyze(
        soak.load(a.soak_dir),
        load_sleep(a.sleep),
        [_window(x) for x in a.exclude],
        a.pad,
    )
    text = json.dumps(res, indent=1)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text + "\n")
    for kind in ("chat", "health"):
        k = res[kind]
        print(
            f"{kind}: {k['availability_pct']}% ({k['ok']}/{k['n']}), awake "
            f"{k['awake_availability_pct']}% ({k['awake_ok']}/{k['awake_n']}); "
            f"failures asleep by pad {k['failures_asleep_by_pad']} of "
            f"{k['n'] - k['ok']}"
        )
    print(
        f"Mac asleep {res['mac_asleep_h']} h of {res['span_h']} h; burst {res['burst']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
