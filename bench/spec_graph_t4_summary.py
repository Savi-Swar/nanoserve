"""Score the T4 session of the draft model through the CUDA-graphed step
(scripts/kaggle_spec_graph.py) against its prediction
(docs/spec_graph_t4.md).

Reads one session's out directory: setup.result.json, tests.result.json,
and per part (eager1, graph, eager2, compiled) <part>.result.json (the
profile's rc), <part>/spec_draft_profile.json and <part>/gpu_samples.csv.

A part's speedup of a prompt group against eager plain is the mean over its
served runs of the run's decode_speedup (seconds per token after the first,
plain over speculative, in the same part). Against graphed plain (part graph
only) it is the group's graphed plain seconds per token
(groups[g].plain_graph.step_s) over the mean of the served runs'
spec_step_s. The draft step through the graph is part graph's
costs.draft_step_ms.median. Bands are inclusive. The row is met when item 1
holds and code against graphed plain in part graph is 1.8x or more, missed
when item 1 holds and it is under 1.8x, and not called otherwise.

Nothing here raises on a partial or broken session: a missing file, bad
JSON or a missing key makes the item false, and the row not called where
item 1 fails. The compiled part is reported and never scored.

    python -m bench.spec_graph_t4_summary out --ref <12-char sha> \\
        --out results/spec_graph_t4/summary.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics

PROFILE_JSON = "spec_draft_profile.json"
SCORED_PARTS = ("eager1", "graph", "eager2")
PARTS = (*SCORED_PARTS, "compiled")
EAGER_PARTS = ("eager1", "eager2")
GROUPS = ("code", "rewrite", "prose")
SETUP_RCS = ("rc_uv", "rc_clone", "rc_checkout", "rc_sync")
CUDA_TEST = "test_spec_draft_graph"
# the session as written (the doc's parts 3 to 5)
COMMON_ARGS = {
    "target": "Qwen/Qwen2.5-1.5B-Instruct",
    "draft": "Qwen/Qwen2.5-0.5B-Instruct",
    "max_tokens": 128,
    "k": 6,
}
EAGER_ARGS = COMMON_ARGS | {
    "draft_graph": False,
    "draft_compile": False,
    "plain_graph": False,
    "runs": 3,
    "fixed": [6],
}
ARGS = {
    "eager1": EAGER_ARGS,
    "graph": COMMON_ARGS
    | {
        "draft_graph": True,
        "draft_compile": False,
        "plain_graph": True,
        "runs": 5,
        "fixed": [1, 2, 3, 4, 6, 8, 12],
    },
    "eager2": EAGER_ARGS,
}

# the prediction (docs/spec_graph_t4.md)
DRAFT_STEP_MS = (6.0, 13.0)  # item 2
CODE = (1.45, 2.2)  # item 3, against eager plain
REWRITE = (1.25, 1.9)  # item 4
PROSE = (1.0, 1.4)  # item 5
EAGER_LOSS = 0.95  # item 6: code under this in both eager parts
CODE_GRAPHED = (0.8, 1.3)  # item 7, against graphed plain
TARGET = 1.8  # the row: code against graphed plain, this or more


def _load(path: str) -> dict | None:
    try:
        with open(path) as f:
            d = json.load(f)
    except (OSError, ValueError):
        return None
    return d if isinstance(d, dict) else None


def _num(v) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return float(v) if math.isfinite(v) else None


def _in(v, band) -> bool:
    return v is not None and band[0] <= v <= band[1]


def _d(x) -> dict:
    return x if isinstance(x, dict) else {}


def _mean(xs: list) -> float | None:
    """The mean, or None when there is none or any value is missing."""
    return None if not xs or None in xs else statistics.fmean(xs)


def _same(a, b) -> bool:
    """Equal in value and in type (True is not 1 here)."""
    return type(a) is type(b) and a == b


def gpu_samples(path: str) -> dict:
    """Mean SM clock and power over the sampled rows, and the throttle
    reasons seen (the csv's last column, a bit mask in hex). The Kaggle
    script's own parser, copied: this module imports nothing from scripts/."""
    mhz, watts, reasons = [], [], set()
    try:
        rows = open(path, errors="replace").read().splitlines()[1:]
    except OSError:
        return {"n": 0}
    for row in rows:
        c = [x.strip() for x in row.split(",")]
        if len(c) < 6:
            continue
        try:
            m, w = float(c[1].split()[0]), float(c[2].split()[0])
        except (ValueError, IndexError):
            continue  # a row counts only with both readings
        mhz.append(m)
        watts.append(w)
        reasons.add(c[5])
    if not mhz:
        return {"n": 0}
    return {
        "n": len(mhz),
        "sm_mhz_mean": round(sum(mhz) / len(mhz), 1),
        "sm_mhz_min": min(mhz),
        "sm_mhz_max": max(mhz),
        "power_w_mean": round(sum(watts) / len(watts), 1),
        "throttle_reasons": sorted(reasons),
    }


def _runs(profile: dict | None, group: str) -> list[dict]:
    g = _d(_d(_d(profile).get("groups")).get(group))
    runs = _d(g.get("served")).get("runs")
    return [_d(r) for r in runs] if isinstance(runs, list) else []


def vs_eager_plain(profile: dict | None, group: str) -> float | None:
    """The group's speedup against eager plain: the mean over the served
    runs of decode_speedup."""
    return _mean([_num(r.get("decode_speedup")) for r in _runs(profile, group)])


def vs_graphed_plain(profile: dict | None, group: str) -> float | None:
    """The group's speedup against graphed plain: the graphed plain decode's
    seconds per token over the mean of the served runs' speculative one."""
    g = _d(_d(_d(profile).get("groups")).get(group))
    plain = _num(_d(g.get("plain_graph")).get("step_s"))
    spec = _mean([_num(r.get("spec_step_s")) for r in _runs(profile, group)])
    if plain is None or spec is None or plain <= 0 or spec <= 0:
        return None
    return plain / spec


def draft_step_ms(profile: dict | None, key: str = "draft_step_ms") -> float | None:
    return _num(_d(_d(_d(profile).get("costs")).get(key)).get("median"))


def session(out_dir: str) -> dict:
    j = lambda *n: _load(os.path.join(out_dir, *n))  # noqa: E731
    setup = j("setup.result.json") or {}
    tests = j("tests.result.json")
    parts = {}
    for p in PARTS:
        res = j(f"{p}.result.json")
        prof = j(p, PROFILE_JSON)
        want = ARGS.get(p) or {}
        parts[p] = {
            "rc": None if res is None else res.get("rc"),
            "present": prof is not None,
            "git": _d(_d(prof).get("environment")).get("git"),
            "git_dirty": _d(_d(prof).get("environment")).get("git_dirty"),
            "drafter": _d(prof).get("drafter"),
            "args": {k: _d(_d(prof).get("args")).get(k) for k in want},
            "profile": prof,
        }
    return {
        "setup": {
            k: setup.get(k)
            for k in ("sha", "dirty", *SETUP_RCS, "torch", "triton", "gpu", "nproc")
        },
        "tests": None
        if tests is None
        else {
            k: tests.get(k)
            for k in ("rc", "ok", "cuda_skipped", "last", "failed", "skipped")
        },
        "parts": parts,
    }


def _cuda_ran(t: dict) -> bool:
    """The CUDA test was not skipped: the script's flag says so, and no
    skip line it kept names that file."""
    sk = t.get("skipped")
    named = any(CUDA_TEST in str(x) for x in (sk if isinstance(sk, list) else [sk]))
    return t.get("cuda_skipped") is False and not named


def _as_written(part: dict, want: dict) -> bool:
    return all(_same(part["args"].get(k), v) for k, v in want.items())


def item_1(s: dict, ref: str) -> dict:
    """The session ran as written: the pinned commit, a clean tree, the
    tests passed with the CUDA test run, parts eager1, graph and eager2
    returned 0 with their profile from a clean tree and the arguments the
    doc writes, and in part graph every forward the drafter was asked for
    and the graphed plain decode were asked for replayed a graph."""
    st = s["setup"]
    sha = st.get("sha")
    t = s["tests"] or {}
    p = s["parts"]
    dr = _d(p["graph"]["drafter"])
    feeds, steps = dr.get("feeds"), dr.get("graph_steps")
    counted = all(
        isinstance(x, int) and not isinstance(x, bool) for x in (feeds, steps)
    )
    # the graphed plain decode's counts, kept per group as they stood then
    pgs = [
        _d(_d(v).get("plain_graph"))
        for v in _d(_d(p["graph"].get("profile")).get("groups")).values()
    ]
    plain_counted = bool(pgs) and all(
        isinstance(x, int) and not isinstance(x, bool)
        for g in pgs
        for x in (g.get("feeds"), g.get("graph_steps"))
    )
    checks = {
        "sha": bool(ref) and isinstance(sha, str) and sha.startswith(ref),
        "clean": _same(st.get("dirty"), ""),
        "setup_rc": all(_same(st.get(k), 0) for k in SETUP_RCS),
        "tests": t.get("ok") is True and _same(t.get("rc"), 0),
        "cuda_test": _cuda_ran(t),
        "rc": all(_same(p[k]["rc"], 0) for k in SCORED_PARTS),
        "file": all(p[k]["present"] for k in SCORED_PARTS),
        "git_clean": all(p[k]["git_dirty"] is False for k in SCORED_PARTS),
        "feeds": counted and feeds > 0,
        "graph_steps": counted and steps == feeds,
        "plain_steps": plain_counted
        and all(g["feeds"] > 0 and g["graph_steps"] == g["feeds"] for g in pgs),
        "as_written": all(_as_written(p[k], ARGS[k]) for k in SCORED_PARTS),
    }
    return {"hit": all(checks.values()), "checks": checks}


def row(one: dict, code_graphed: float | None) -> dict:
    """The doc's rule for the row, on code against graphed plain in part
    graph."""
    if not one["hit"] or code_graphed is None:
        name = "not called"
    else:
        name = "met" if code_graphed >= TARGET else "missed"
    return {"row": name, "code_vs_graphed_plain": code_graphed, "target": TARGET}


def items(s: dict, ref: str) -> tuple[dict, dict]:
    prof = {p: s["parts"][p]["profile"] for p in PARTS}
    one = item_1(s, ref)
    step = draft_step_ms(prof["graph"])
    code = vs_eager_plain(prof["graph"], "code")
    rewrite = vs_eager_plain(prof["graph"], "rewrite")
    prose = vs_eager_plain(prof["graph"], "prose")
    eager = {p: vs_eager_plain(prof[p], "code") for p in EAGER_PARTS}
    graphed = vs_graphed_plain(prof["graph"], "code")
    rw = row(one, graphed)
    return {
        "1": one,
        "2": {"hit": _in(step, DRAFT_STEP_MS), "draft_step_ms": step},
        "3": {"hit": _in(code, CODE), "code": code},
        "4": {"hit": _in(rewrite, REWRITE), "rewrite": rewrite},
        "5": {"hit": _in(prose, PROSE), "prose": prose},
        "6": {
            "hit": all(v is not None and v < EAGER_LOSS for v in eager.values()),
            "code": eager,
        },
        "7": {"hit": _in(graphed, CODE_GRAPHED), "code_vs_graphed_plain": graphed},
        "8": {"hit": rw["row"] == "missed", "row": rw["row"]},
    }, rw


def _accounting(part_dir: str) -> dict:
    """Per group, tokens per round and the draft, verify and other ms per
    round from bench/spec_draft_profile_summary.py; {} when it cannot be
    computed from this part's profile."""
    try:
        from bench.spec_draft_profile_summary import summarize as profile_summary

        groups = profile_summary(part_dir)["groups"]
        return {
            g: {
                "tokens_per_round": v["served"]["accounting"]["tokens_per_round"],
                "ms_per_round": dict(v["served"]["accounting"]["ms"]),
            }
            for g, v in groups.items()
        }
    except Exception:  # noqa: BLE001
        return {}


def _group_report(profile: dict | None, group: str, acc: dict) -> dict:
    g = _d(_d(_d(profile).get("groups")).get(group))
    runs = _runs(profile, group)
    sp = [_num(r.get("decode_speedup")) for r in runs]
    whole = bool(sp) and None not in sp
    exact = [_num(r.get("rows_exact")) for r in runs]
    rows = [_num(r.get("rows")) for r in runs]
    pg = _d(g.get("plain_graph"))
    pg_step = _num(pg.get("step_s"))
    bracket = g.get("plain_bracket_step_s")
    bracket = _mean([_num(x) for x in bracket] if isinstance(bracket, list) else [])
    fixed = {}
    for k, v in _d(g.get("fixed")).items():
        step = _num(_d(v).get("step_s"))
        ok = bracket is not None and step is not None and step > 0
        fixed[k] = {
            # against the eager plain runs either side of the fixed lengths
            "speedup": bracket / step if ok else None,
            "rows_exact": _d(v).get("rows_exact"),
        }
    return {
        "vs_eager_plain": {
            "mean": statistics.fmean(sp) if whole else None,
            "min": min(sp) if whole else None,
            "max": max(sp) if whole else None,
        },
        "rows_exact_min": min(exact) if exact and None not in exact else None,
        "rows": min(rows) if rows and None not in rows else None,
        "tokens_per_round": _d(acc.get(group)).get("tokens_per_round"),
        "ms_per_round": _d(acc.get(group)).get("ms_per_round"),
        "vs_graphed_plain": vs_graphed_plain(profile, group),
        "graphed_plain_tok_s": 1 / pg_step
        if pg_step is not None and pg_step > 0
        else None,
        "graphed_plain_rows_exact": pg.get("rows_exact"),
        # so far in the part: forwards asked of the graphed target, replays
        "graphed_plain_feeds": pg.get("feeds"),
        "graphed_plain_graph_steps": pg.get("graph_steps"),
        "fixed": fixed,
    }


def report(out_dir: str, s: dict) -> dict:
    """Unscored: per part its rc, the drafter's counts, the draft step
    through the graph beside the eager one, the GPU's samples, and per
    group the speedups, the rows that match plain decoding, the round's
    accounting and the fixed lengths."""
    parts = {}
    for p in PARTS:
        x = s["parts"][p]
        prof = x["profile"]
        acc = _accounting(os.path.join(out_dir, p)) if prof is not None else {}
        names = list(dict.fromkeys([*GROUPS, *_d(_d(prof).get("groups"))]))
        ok = _same(x["rc"], 0) and x["present"]
        parts[p] = {
            "rc": x["rc"],
            "status": "ok" if ok else "failed",
            "git": x["git"],
            "drafter": x["drafter"],
            "draft_step_ms": draft_step_ms(prof),
            "eager_draft_step_ms": draft_step_ms(prof, "eager_draft_step_ms"),
            "gpu": gpu_samples(os.path.join(out_dir, p, "gpu_samples.csv")),
            "groups": {g: _group_report(prof, g, acc) for g in names},
        }
    return {"parts": parts}


def summarize(out_dir: str, ref: str) -> dict:
    out_dir = str(out_dir)
    s = session(out_dir)
    it, rw = items(s, ref)
    rep = report(out_dir, s)
    for p in s["parts"].values():
        del p["profile"]  # read, not copied into the summary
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
    print(
        json.dumps(
            {
                "items": {k: v["hit"] for k, v in res["items"].items()},
                "row": res["row"]["row"],
                "code_vs_graphed_plain": res["row"]["code_vs_graphed_plain"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
