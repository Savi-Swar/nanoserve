"""Score the T4 session of the drafter's merged catch-up
(scripts/kaggle_spec_catchup.py) against its prediction
(docs/spec_catchup_t4.md).

Reads one session's out directory: setup.result.json, tests.result.json,
and per part (gv, mc, compiled) <part>.result.json (the profile's rc),
<part>/spec_draft_profile.json and <part>/gpu_samples.csv.

A group's speedup against graphed plain is its graphed plain seconds per
token over the mean of the served runs' spec_step_s, and against eager
plain the mean of the served runs' decode_speedup (both as
bench/spec_graph_t4_summary.py defines them). The merged step's cost is
part mc's costs.draft_merged2_ms.median. The drafting per code round is
bench/spec_draft_profile_summary.py's accounting of the served runs. Bands
are inclusive. The row is met when item 1 holds and code against graphed
plain in part mc is 1.8x or more, missed when item 1 holds and it is under,
and not called otherwise. Nothing here raises on a partial or broken
session. The compiled part is reported, never scored.

    python -m bench.spec_catchup_t4_summary out --ref <sha prefix> \\
        --out results/spec_catchup_t4/summary.json
"""

from __future__ import annotations

import argparse
import json
import os

from bench import spec_graph_t4_summary as base
from bench import spec_verify_t4_summary as sv
from bench.spec_graph_t4_summary import _d, _in, _load, _num, _same

PROFILE_JSON = base.PROFILE_JSON
SCORED_PARTS = ("gv", "mc")
PARTS = (*SCORED_PARTS, "compiled")
GROUPS = base.GROUPS
SETUP_RCS = base.SETUP_RCS
COMMON_ARGS = base.COMMON_ARGS | {
    "draft_graph": True,
    "draft_compile": False,
    "verify_graph": True,
    "verify_compile": False,
    "plain_graph": True,
}
ARGS = {
    "gv": COMMON_ARGS | {"merge_catchup": False, "runs": 3, "fixed": [6]},
    "mc": COMMON_ARGS
    | {"merge_catchup": True, "runs": 5, "fixed": [1, 2, 3, 4, 6, 8, 12]},
}

# the prediction (docs/spec_catchup_t4.md)
MERGED_MS = (6.5, 10.0)  # item 2: the two catch-up tokens in one step
CODE = (1.35, 1.55)  # item 3, against graphed plain
REWRITE = (1.2, 1.42)  # item 4
PROSE = (0.95, 1.15)  # item 5
LEVER = (1.03, 1.12)  # item 6: code, part mc over part gv, against graphed plain
DRAFT_SAVED_MS = (2.5, 5.5)  # item 7: drafting per code round, gv minus mc
TARGET = 1.8


def merged_ms(profile: dict | None) -> float | None:
    return _num(_d(_d(_d(profile).get("costs")).get("draft_merged2_ms")).get("median"))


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
    passed with the CUDA tests run, parts gv and mc returned 0 with their
    profiles from a clean tree and the arguments the doc writes; in both,
    every graphed draft, verify and plain forward replayed a graph; part mc
    merged some catch-ups and part gv none."""
    st, t, p = s["setup"], s["tests"] or {}, s["parts"]
    sha = st.get("sha")
    pgs = [
        _d(_d(v).get("plain_graph"))
        for k in SCORED_PARTS
        for v in _d(_d(p[k].get("profile")).get("groups")).values()
    ]
    merged = {k: _d(p[k]["drafter"]).get("merged") for k in SCORED_PARTS}
    checks = {
        "sha": bool(ref) and isinstance(sha, str) and sha.startswith(ref),
        "clean": _same(st.get("dirty"), ""),
        "setup_rc": all(_same(st.get(k), 0) for k in SETUP_RCS),
        "tests": t.get("ok") is True and _same(t.get("rc"), 0),
        "cuda_test": base._cuda_ran(t),
        "rc": all(_same(p[k]["rc"], 0) for k in SCORED_PARTS),
        "file": all(p[k]["present"] for k in SCORED_PARTS),
        "git_clean": all(p[k]["git_dirty"] is False for k in SCORED_PARTS),
        "draft_steps": all(sv._counted(p[k]["drafter"]) for k in SCORED_PARTS),
        "verify_steps": all(sv._counted(p[k]["verifier"]) for k in SCORED_PARTS),
        "plain_steps": len(pgs) == 2 * len(GROUPS) and all(map(sv._counted, pgs)),
        "merged": _same(merged["gv"], 0)
        and isinstance(merged["mc"], int)
        and not isinstance(merged["mc"], bool)
        and merged["mc"] > 0,
        "as_written": all(
            all(_same(p[k]["args"].get(a), v) for a, v in ARGS[k].items())
            for k in SCORED_PARTS
        ),
    }
    return {"hit": all(checks.values()), "checks": checks}


def _draft_ms(out_dir: str, part: str, present: bool) -> float | None:
    if not present:
        return None
    acc = base._accounting(os.path.join(out_dir, part))
    return _num(_d(_d(acc.get("code")).get("ms_per_round")).get("draft"))


def items(s: dict, ref: str, out_dir: str) -> tuple[dict, dict]:
    prof = {p: s["parts"][p]["profile"] for p in PARTS}
    one = item_1(s, ref)
    m2 = merged_ms(prof["mc"])
    g = {k: base.vs_graphed_plain(prof["mc"], k) for k in GROUPS}
    gv = base.vs_graphed_plain(prof["gv"], "code")
    lever = g["code"] / gv if g["code"] is not None and gv else None
    d = {k: _draft_ms(out_dir, k, s["parts"][k]["present"]) for k in SCORED_PARTS}
    saved = d["gv"] - d["mc"] if None not in d.values() else None
    if not one["hit"] or g["code"] is None:
        name = "not called"
    else:
        name = "met" if g["code"] >= TARGET else "missed"
    rw = {"row": name, "code_vs_graphed_plain": g["code"], "target": TARGET}
    return {
        "1": one,
        "2": {"hit": _in(m2, MERGED_MS), "merged2_ms": m2},
        "3": {"hit": _in(g["code"], CODE), "code": g["code"]},
        "4": {"hit": _in(g["rewrite"], REWRITE), "rewrite": g["rewrite"]},
        "5": {"hit": _in(g["prose"], PROSE), "prose": g["prose"]},
        "6": {"hit": _in(lever, LEVER), "lever": lever, "gv_code": gv},
        "7": {"hit": _in(saved, DRAFT_SAVED_MS), "saved_ms": saved, "draft_ms": d},
        "8": {"hit": name == "missed", "row": name},
    }, rw


def report(out_dir: str, s: dict) -> dict:
    """Unscored: per part its rc, replay and merged counts, the graphed
    verify's cost by length, the draft step, one and two single catch-up
    steps beside the merged one, the GPU's samples, and per group the
    speedups, rows that match plain decoding, the round's accounting and
    the fixed lengths."""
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
            "catchup_ms": med("draft_catchup_ms"),
            "merged2_ms": merged_ms(prof),
            "plain_step_ms": _num(_d(costs.get("plain_step_ms")).get("median")),
            "verify_ms": med("verify_ms"),
            "gpu": base.gpu_samples(os.path.join(out_dir, p, "gpu_samples.csv")),
            "groups": {g: base._group_report(prof, g, acc) for g in names},
        }
    return {"parts": parts}


def summarize(out_dir: str, ref: str) -> dict:
    out_dir = str(out_dir)
    s = session(out_dir)
    it, rw = items(s, ref, out_dir)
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
