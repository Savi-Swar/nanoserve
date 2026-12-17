"""Score the T4 session of the target's verify through the CUDA-graphed step
(scripts/kaggle_spec_verify.py) against its prediction
(docs/spec_verify_t4.md).

Reads one session's out directory: setup.result.json, tests.result.json,
and per part (dg, gv, compiled) <part>.result.json (the profile's rc),
<part>/spec_draft_profile.json and <part>/gpu_samples.csv.

A group's speedup against graphed plain is the group's graphed plain
seconds per token (groups[g].plain_graph.step_s) over the mean of the
served runs' spec_step_s; against eager plain it is the mean of the served
runs' decode_speedup (both as bench/spec_graph_t4_summary.py defines them).
The graphed verify of 7 tokens is part gv's costs.verify_ms["7"].median.
Bands are inclusive. The row is met when item 1 holds and code against
graphed plain in part gv is 1.8x or more, missed when item 1 holds and it
is under, and not called otherwise. Nothing here raises on a partial or
broken session. The compiled part is reported, never scored.

    python -m bench.spec_verify_t4_summary out --ref <sha prefix> \\
        --out results/spec_verify_t4/summary.json
"""

from __future__ import annotations

import argparse
import json
import os

from bench import spec_graph_t4_summary as base
from bench.spec_graph_t4_summary import _d, _in, _load, _num, _same

PROFILE_JSON = base.PROFILE_JSON
SCORED_PARTS = ("dg", "gv")
PARTS = (*SCORED_PARTS, "compiled")
GROUPS = base.GROUPS
SETUP_RCS = base.SETUP_RCS
CUDA_TEST = base.CUDA_TEST
COMMON_ARGS = base.COMMON_ARGS | {
    "draft_graph": True,
    "draft_compile": False,
    "verify_compile": False,
    "plain_graph": True,
}
ARGS = {
    "dg": COMMON_ARGS | {"verify_graph": False, "runs": 3, "fixed": [6]},
    "gv": COMMON_ARGS
    | {"verify_graph": True, "runs": 5, "fixed": [1, 2, 3, 4, 6, 8, 12]},
}

# the prediction (docs/spec_verify_t4.md)
VERIFY7_MS = (15.0, 26.0)  # item 2: the graphed verify of 7 tokens
CODE = (1.2, 1.6)  # item 3, against graphed plain
REWRITE = (1.0, 1.4)  # item 4
PROSE = (0.75, 1.15)  # item 5
LEVER = (1.2, 1.6)  # item 6: code, part gv over part dg, against graphed plain
CODE_EAGER = (2.5, 3.6)  # item 7: code against eager plain
TARGET = 1.8


def verify7_ms(profile: dict | None, key: str = "verify_ms") -> float | None:
    v = _d(_d(_d(profile).get("costs")).get(key)).get("7")
    return _num(_d(v).get("median"))


def _counted(c) -> bool:
    """Replay counts that are whole numbers, above zero and all replays."""
    c = _d(c)
    f, g = c.get("feeds"), c.get("graph_steps")
    ok = all(isinstance(x, int) and not isinstance(x, bool) for x in (f, g))
    return ok and f > 0 and g == f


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
            "git_dirty": _d(_d(prof).get("environment")).get("git_dirty"),
            "drafter": _d(prof).get("drafter"),
            "verifier": _d(prof).get("verifier"),
            "args": {k: _d(_d(prof).get("args")).get(k) for k in want},
            "profile": prof,
        }
    return {
        "setup": {k: setup.get(k) for k in ("sha", "dirty", *SETUP_RCS, "gpu")},
        "tests": None
        if tests is None
        else {k: tests.get(k) for k in ("rc", "ok", "cuda_skipped", "last", "skipped")},
        "parts": parts,
    }


def item_1(s: dict, ref: str) -> dict:
    """The session as written: the pinned commit on a clean tree, the tests
    passed with the CUDA tests run, parts dg and gv returned 0 with their
    profiles from a clean tree and the arguments the doc writes; every
    graphed draft forward in both parts, and every graphed verify and
    graphed plain forward in part gv, replayed a graph."""
    st, t, p = s["setup"], s["tests"] or {}, s["parts"]
    sha = st.get("sha")
    pgs = [
        _d(_d(v).get("plain_graph"))
        for v in _d(_d(p["gv"].get("profile")).get("groups")).values()
    ]
    checks = {
        "sha": bool(ref) and isinstance(sha, str) and sha.startswith(ref),
        "clean": _same(st.get("dirty"), ""),
        "setup_rc": all(_same(st.get(k), 0) for k in SETUP_RCS),
        "tests": t.get("ok") is True and _same(t.get("rc"), 0),
        "cuda_test": base._cuda_ran(t),
        "rc": all(_same(p[k]["rc"], 0) for k in SCORED_PARTS),
        "file": all(p[k]["present"] for k in SCORED_PARTS),
        "git_clean": all(p[k]["git_dirty"] is False for k in SCORED_PARTS),
        "draft_steps": all(_counted(p[k]["drafter"]) for k in SCORED_PARTS),
        "verify_steps": _counted(p["gv"]["verifier"]),
        "plain_steps": bool(pgs) and all(_counted(g) for g in pgs),
        "as_written": all(
            all(_same(p[k]["args"].get(a), v) for a, v in ARGS[k].items())
            for k in SCORED_PARTS
        ),
    }
    return {"hit": all(checks.values()), "checks": checks}


def items(s: dict, ref: str) -> tuple[dict, dict]:
    prof = {p: s["parts"][p]["profile"] for p in PARTS}
    one = item_1(s, ref)
    v7 = verify7_ms(prof["gv"])
    g = {k: base.vs_graphed_plain(prof["gv"], k) for k in GROUPS}
    dg = base.vs_graphed_plain(prof["dg"], "code")
    lever = g["code"] / dg if g["code"] is not None and dg else None
    eager = base.vs_eager_plain(prof["gv"], "code")
    if not one["hit"] or g["code"] is None:
        name = "not called"
    else:
        name = "met" if g["code"] >= TARGET else "missed"
    rw = {"row": name, "code_vs_graphed_plain": g["code"], "target": TARGET}
    return {
        "1": one,
        "2": {"hit": _in(v7, VERIFY7_MS), "verify7_ms": v7},
        "3": {"hit": _in(g["code"], CODE), "code": g["code"]},
        "4": {"hit": _in(g["rewrite"], REWRITE), "rewrite": g["rewrite"]},
        "5": {"hit": _in(g["prose"], PROSE), "prose": g["prose"]},
        "6": {"hit": _in(lever, LEVER), "lever": lever, "dg_code": dg},
        "7": {"hit": _in(eager, CODE_EAGER), "code_vs_eager_plain": eager},
        "8": {"hit": name == "missed", "row": name},
    }, rw


def report(out_dir: str, s: dict) -> dict:
    """Unscored: per part its rc, replay counts, the graphed verify's and the
    eager verify's cost by length, the draft step, the GPU's samples, and
    per group the speedups, rows that match plain decoding, the round's
    accounting and the fixed lengths."""
    parts = {}
    for p in PARTS:
        x = s["parts"][p]
        prof = x["profile"]
        acc = base._accounting(os.path.join(out_dir, p)) if prof is not None else {}
        names = list(dict.fromkeys([*GROUPS, *_d(_d(prof).get("groups"))]))
        costs = _d(_d(prof).get("costs"))
        med = lambda key: {  # noqa: E731
            n: _num(_d(v).get("median")) for n, v in _d(costs.get(key)).items()
        }
        parts[p] = {
            "rc": x["rc"],
            "status": "ok" if _same(x["rc"], 0) and x["present"] else "failed",
            "drafter": x["drafter"],
            "verifier": x["verifier"],
            "draft_step_ms": base.draft_step_ms(prof),
            "plain_step_ms": _num(_d(costs.get("plain_step_ms")).get("median")),
            "verify_ms": med("verify_ms"),
            "eager_verify_ms": med("eager_verify_ms"),
            "gpu": base.gpu_samples(os.path.join(out_dir, p, "gpu_samples.csv")),
            "groups": {g: base._group_report(prof, g, acc) for g in names},
        }
    return {"parts": parts}


def summarize(out_dir: str, ref: str) -> dict:
    out_dir = str(out_dir)
    s = session(out_dir)
    it, rw = items(s, ref)
    rep = report(out_dir, s)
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
