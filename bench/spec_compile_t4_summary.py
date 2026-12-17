"""Score the T4 session of compiled layers on the speculative path
(scripts/kaggle_spec_compile.py) against its prediction
(docs/spec_compile_t4.md).

Reads one session's out directory: setup.result.json, tests.result.json,
and per part (uc, cc) <part>.result.json (the profile's rc),
<part>/spec_draft_profile.json and <part>/gpu_samples.csv.

Every served run times three arms back to back: eager plain, the graphed
plain decode and the speculative one, the graphed plain next to the
speculative one in both orders. A group's speedup is the mean over its
served runs of that run's graphed plain seconds per token over its
speculative one (the runner's vs_graphed_plain). An order's speedup is the
same mean over the runs in that order. The graphed plain gain is part uc's
mean graphed plain seconds per token over part cc's, over the served runs
of every group; the lever is the same for the speculative decode on code.

An arm's GPU reading pools the samples whose timestamps fall inside that
arm's windows (the runner's wall-clock start and end of each arm, the
samples' local time turned to epoch seconds by the profile's
utc_offset_s), over the served runs of every group.

Bands are inclusive. The row is met when item 1 holds and code against the
compiled graphed plain decode in part cc is 1.8x or more, missed when item
1 holds and it is under, and not called otherwise. Nothing here raises on
a partial or broken session.

    python -m bench.spec_compile_t4_summary out --ref <sha prefix> \\
        --out results/spec_compile_t4/summary.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os

from bench import spec_graph_t4_summary as base
from bench import spec_verify_t4_summary as sv
from bench.spec_graph_t4_summary import _d, _in, _load, _mean, _num, _same

PROFILE_JSON = base.PROFILE_JSON
PARTS = ("uc", "cc")
GROUPS = base.GROUPS
SETUP_RCS = base.SETUP_RCS
ARMS = ("spec", "gplain", "plain")
ORDERS = {
    "gplain_first": ["plain", "gplain", "spec"],
    "spec_first": ["spec", "gplain", "plain"],
}
COMMON_ARGS = base.COMMON_ARGS | {
    "draft_graph": True,
    "verify_graph": True,
    "plain_graph": True,
    "merge_catchup": True,
    "pair_graphed": True,
}
UNCOMPILED = {"draft_compile": False, "verify_compile": False, "plain_compile": False}
COMPILED = {k: True for k in UNCOMPILED}
ARGS = {
    "uc": COMMON_ARGS | UNCOMPILED | {"runs": 3, "fixed": [4]},
    "cc": COMMON_ARGS | COMPILED | {"runs": 5, "fixed": [2, 4, 6]},
}

# the prediction (docs/spec_compile_t4.md)
GPLAIN_GAIN = (1.04, 1.18)  # item 2: graphed plain, part uc's step over part cc's
CODE = (1.40, 1.60)  # item 3: code against the compiled graphed plain decode
REWRITE = (1.25, 1.45)  # item 4
PROSE = (0.98, 1.16)  # item 5
ORDER_FLOOR = CODE[0]  # item 6: code at least this in each order
LEVER = (1.06, 1.20)  # item 7: the speculative decode on code, uc's step over cc's
CLOCK = (0.97, 1.03)  # item 8: speculative arm's SM clock over graphed plain's
MIN_SAMPLES = 10  # item 8: samples an arm needs in a part
TARGET = 1.8


def _runs(profile: dict | None, group: str) -> list[dict]:
    return base._runs(profile, group)


def paired(profile: dict | None, group: str, order: list | None = None) -> float | None:
    """The mean over the group's served runs (those in one order, if given)
    of each run's graphed plain step over its speculative one."""
    rs = [r for r in _runs(profile, group) if order is None or r.get("order") == order]
    return _mean([_num(r.get("vs_graphed_plain")) for r in rs])


def _steps(profile: dict | None, key: str, groups=GROUPS) -> list:
    return [_num(r.get(key)) for g in groups for r in _runs(profile, g)]


def _ratio(a: float | None, b: float | None) -> float | None:
    return a / b if a is not None and b is not None and b > 0 else None


def samples(path: str, utc_offset_s) -> list[tuple[float, float, float]]:
    """(epoch seconds, SM MHz, watts) per sampled row with both readings."""
    off = _num(utc_offset_s)
    if off is None:
        return []
    tz = dt.timezone(dt.timedelta(seconds=off))
    try:
        rows = open(path, errors="replace").read().splitlines()[1:]
    except OSError:
        return []
    out = []
    for row in rows:
        c = [x.strip() for x in row.split(",")]
        if len(c) < 6:
            continue
        try:
            t = dt.datetime.strptime(c[0], "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=tz)
            out.append((t.timestamp(), float(c[1].split()[0]), float(c[2].split()[0])))
        except (ValueError, IndexError):
            continue
    return out


def _windows(profile: dict | None, arm: str) -> list[tuple[float, float]]:
    ws = []
    for g in GROUPS:
        for r in _runs(profile, g):
            w = _d(r.get("windows")).get(arm)
            if isinstance(w, list) and len(w) == 2 and None not in map(_num, w):
                ws.append((float(w[0]), float(w[1])))
    return ws


def arm_gpu(profile: dict | None, path: str) -> dict:
    """Per arm: how many windows, the samples inside them, and their mean SM
    clock and power."""
    rows = samples(path, _d(_d(profile).get("environment")).get("utc_offset_s"))
    out = {}
    for arm in ARMS:
        ws = _windows(profile, arm)
        got = [x for x in rows if any(a <= x[0] <= b for a, b in ws)]
        out[arm] = {
            "windows": len(ws),
            "n": len(got),
            "sm_mhz_mean": _mean([x[1] for x in got]),
            "power_w_mean": _mean([x[2] for x in got]),
        }
    return out


def session(out_dir: str) -> dict:
    j = lambda *n: _load(os.path.join(out_dir, *n))  # noqa: E731
    setup = j("setup.result.json") or {}
    tests = j("tests.result.json")
    parts = {}
    for p in PARTS:
        res = j(f"{p}.result.json")
        prof = j(p, PROFILE_JSON)
        parts[p] = {
            "rc": None if res is None else res.get("rc"),
            "present": prof is not None,
            "git_dirty": _d(_d(prof).get("environment")).get("git_dirty"),
            "drafter": _d(prof).get("drafter"),
            "verifier": _d(prof).get("verifier"),
            "args": {k: _d(_d(prof).get("args")).get(k) for k in ARGS[p]},
            "profile": prof,
        }
    return {
        "setup": {k: setup.get(k) for k in ("sha", "dirty", *SETUP_RCS, "gpu")},
        "tests": None
        if tests is None
        else {k: tests.get(k) for k in ("rc", "ok", "cuda_skipped", "last", "skipped")},
        "parts": parts,
    }


def _paired_runs(profile: dict | None) -> bool:
    """Every group's served runs are all there, alternate the two orders,
    and each carries its paired ratio and a window for each arm."""
    want = _d(_d(profile).get("args")).get("runs")
    for g in GROUPS:
        rs = _runs(profile, g)
        if not isinstance(want, int) or len(rs) != want or not rs:
            return False
        for i, r in enumerate(rs):
            order = ORDERS["gplain_first" if i % 2 == 0 else "spec_first"]
            w = _d(r.get("windows"))
            if r.get("order") != order or _num(r.get("vs_graphed_plain")) is None:
                return False
            if sorted(w) != sorted(ARMS):
                return False
    return True


def item_1(s: dict, ref: str, gpu: dict) -> dict:
    """The session as written: the pinned commit on a clean tree, the tests
    passed with the CUDA tests run, both parts returned 0 with their profiles
    from a clean tree and the arguments the doc writes; in both, every
    graphed draft, verify and plain forward replayed a graph, catch-ups were
    merged, every served run timed its three arms in the order written, and
    every arm has GPU samples inside its windows."""
    st, t, p = s["setup"], s["tests"] or {}, s["parts"]
    sha = st.get("sha")
    pgs = [
        _d(_d(v).get("plain_graph"))
        for k in PARTS
        for v in _d(_d(p[k].get("profile")).get("groups")).values()
    ]
    merged = [_d(p[k]["drafter"]).get("merged") for k in PARTS]
    checks = {
        "sha": bool(ref) and isinstance(sha, str) and sha.startswith(ref),
        "clean": _same(st.get("dirty"), ""),
        "setup_rc": all(_same(st.get(k), 0) for k in SETUP_RCS),
        "tests": t.get("ok") is True and _same(t.get("rc"), 0),
        "cuda_test": base._cuda_ran(t),
        "rc": all(_same(p[k]["rc"], 0) for k in PARTS),
        "file": all(p[k]["present"] for k in PARTS),
        "git_clean": all(p[k]["git_dirty"] is False for k in PARTS),
        "draft_steps": all(sv._counted(p[k]["drafter"]) for k in PARTS),
        "verify_steps": all(sv._counted(p[k]["verifier"]) for k in PARTS),
        "plain_steps": len(pgs) == 2 * len(GROUPS) and all(map(sv._counted, pgs)),
        "merged": all(
            isinstance(m, int) and not isinstance(m, bool) and m > 0 for m in merged
        ),
        "paired": all(_paired_runs(p[k]["profile"]) for k in PARTS),
        "samples": all(
            gpu[k][a]["windows"] > 0 and gpu[k][a]["n"] > 0 for k in PARTS for a in ARMS
        ),
        "as_written": all(
            all(_same(p[k]["args"].get(a), v) for a, v in ARGS[k].items())
            for k in PARTS
        ),
    }
    return {"hit": all(checks.values()), "checks": checks}


def items(s: dict, ref: str, out_dir: str) -> tuple[dict, dict, dict]:
    prof = {p: s["parts"][p]["profile"] for p in PARTS}
    gpu = {
        p: arm_gpu(prof[p], os.path.join(out_dir, p, "gpu_samples.csv")) for p in PARTS
    }
    one = item_1(s, ref, gpu)
    gain = _ratio(
        _mean(_steps(prof["uc"], "gplain_step_s")),
        _mean(_steps(prof["cc"], "gplain_step_s")),
    )
    g = {k: paired(prof["cc"], k) for k in GROUPS}
    orders = {o: paired(prof["cc"], "code", v) for o, v in ORDERS.items()}
    lever = _ratio(
        _mean(_steps(prof["uc"], "spec_step_s", ["code"])),
        _mean(_steps(prof["cc"], "spec_step_s", ["code"])),
    )
    clock = {
        p: _ratio(gpu[p]["spec"]["sm_mhz_mean"], gpu[p]["gplain"]["sm_mhz_mean"])
        for p in PARTS
    }
    enough = all(
        gpu[p][a]["n"] >= MIN_SAMPLES for p in PARTS for a in ("spec", "gplain")
    )
    if not one["hit"] or g["code"] is None:
        name = "not called"
    else:
        name = "met" if g["code"] >= TARGET else "missed"
    rw = {"row": name, "code_vs_compiled_graphed_plain": g["code"], "target": TARGET}
    return (
        {
            "1": one,
            "2": {"hit": _in(gain, GPLAIN_GAIN), "gplain_gain": gain},
            "3": {"hit": _in(g["code"], CODE), "code": g["code"]},
            "4": {"hit": _in(g["rewrite"], REWRITE), "rewrite": g["rewrite"]},
            "5": {"hit": _in(g["prose"], PROSE), "prose": g["prose"]},
            "6": {
                "hit": all(v is not None and v >= ORDER_FLOOR for v in orders.values()),
                "orders": orders,
            },
            "7": {"hit": _in(lever, LEVER), "lever": lever},
            "8": {
                "hit": enough and all(_in(v, CLOCK) for v in clock.values()),
                "clock": clock,
            },
            "9": {"hit": name == "missed", "row": name},
        },
        rw,
        gpu,
    )


def report(out_dir: str, s: dict, gpu: dict) -> dict:
    """Unscored: per part its rc, replay and merged counts, the costs, the
    GPU's samples over the part and per arm, and per group the paired
    speedup in each order, the graphed plain and speculative steps, the
    speedup against eager plain, rows that match plain decoding, the
    round's accounting and the fixed lengths."""
    parts = {}
    for p in PARTS:
        x = s["parts"][p]
        prof = x["profile"]
        acc = base._accounting(os.path.join(out_dir, p)) if prof is not None else {}
        costs = _d(_d(prof).get("costs"))
        med = lambda key: {  # noqa: E731
            n: _num(_d(v).get("median")) for n, v in _d(costs.get(key)).items()
        }
        groups = {}
        for gname in GROUPS:
            rs = _runs(prof, gname)
            groups[gname] = base._group_report(prof, gname, acc) | {
                "paired": paired(prof, gname),
                "paired_by_order": {
                    o: paired(prof, gname, v) for o, v in ORDERS.items()
                },
                "gplain_step_ms": _mean(
                    [1e3 * v for v in _steps(prof, "gplain_step_s", [gname]) if v]
                ),
                "spec_step_ms": _mean(
                    [1e3 * v for v in _steps(prof, "spec_step_s", [gname]) if v]
                ),
                "gplain_rows_exact_min": min(
                    (
                        r.get("gplain_rows_exact")
                        for r in rs
                        if isinstance(r.get("gplain_rows_exact"), int)
                    ),
                    default=None,
                ),
            }
        parts[p] = {
            "rc": x["rc"],
            "status": "ok" if _same(x["rc"], 0) and x["present"] else "failed",
            "drafter": x["drafter"],
            "verifier": x["verifier"],
            "draft_step_ms": base.draft_step_ms(prof),
            "merged2_ms": _num(_d(costs.get("draft_merged2_ms")).get("median")),
            "verify_ms": med("verify_ms"),
            "gpu": base.gpu_samples(os.path.join(out_dir, p, "gpu_samples.csv")),
            "gpu_by_arm": gpu[p],
            "groups": groups,
        }
    return {"parts": parts}


def summarize(out_dir: str, ref: str) -> dict:
    out_dir = str(out_dir)
    s = session(out_dir)
    it, rw, gpu = items(s, ref, out_dir)
    rep = report(out_dir, s, gpu)
    for p in s["parts"].values():
        del p["profile"]
    return {"ref": ref, "items": it, "row": rw, "report": rep, "session": s}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out_dir")
    p.add_argument("--ref", required=True, help="the pinned commit's sha prefix")
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    res = summarize(a.out_dir, a.ref)
    if a.out:
        with open(a.out, "w") as f:
            f.write(json.dumps(res, indent=1) + "\n")
    hits = {k: v["hit"] for k, v in res["items"].items()}
    print(json.dumps({"items": hits, **res["row"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
