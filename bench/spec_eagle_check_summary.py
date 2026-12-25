"""Score the EAGLE draft-head check (docs/spec_eagle_check_t4.md) from a
session of scripts/kaggle_spec_eagle.py.

    python -m bench.spec_eagle_check_summary <out dir> --pinned <commit>

The check measures two things and models a third. Measured: how many tokens
a speculative round yields when the head drafts (an offline replay against
the target's own continuations), and what the forwards of such a round cost
through the engine's compiled graphed step. Modelled: the speedup over plain
decoding a served engine would show,

    speedup(k) = plain_step * tokens_per_round(k)
                 / (k * head_step + verify(k + 1) + ROUND_MS)

the round model PR 91's summary uses, with the head in the 0.5B drafter's
place. The plain step is the engine's best at batch 1 today: the compiled
graphed step with the skinny-GEMM table on.

The verdict is void (the session cannot be scored), go (the model's best
draft length reaches GO on the scored code prompts) or no_go. Bands and the
go line are fixed here before the session; the doc states them.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

GROUP = "scored_code"  # PR 91's row is the code group
KS = (2, 3, 4, 5, 6)
TARGET = 1.8  # the README row's target, times plain decoding
MODEL_HIGH = 1.04  # the round model was up to 3.6% off a served run (PR 91)
ROUND_MS = 0.05  # a round's time outside its forwards (PR 91: 0.04 to 0.05)
FUSE_MS = 0.05  # the head's fuse projection, which the one-layer cut lacks
GO = 1.65  # modelled speedup that sends the head to a full attempt
TF_AGREE = 0.99  # generated tokens the teacher-forced features give back
# the session the doc states ("The session"); item 1 holds a result to it
TRAIN_PROMPTS = {"code": 2400, "sql": 1200, "prose": 1200}
TRAIN_SECONDS = 1200
MAX_TOKENS = 128
REPS = 30  # timed repetitions a cost cell
SCORED_PROMPTS = 3
# the table-on plain step is timed twice, before the verify cells and after
# the head cell: the two medians must agree to this share of the first
BASELINE_AGREE = 0.03

# predicted, each [lo, hi]
PLAIN_BAND = (15.0, 16.6)  # ms, compiled graphed plain step, table off
TABLE_BAND = (0.6, 1.8)  # ms the table takes off that step
HEAD_BAND = (1.2, 2.6)  # ms, the one-layer cut's step with the table
TOKENS_BAND = (1.8, 3.4)  # tokens a round at k = 4, scored code prompts
SPEEDUP_BAND = (1.2, 2.0)  # modelled, best k, against the table-on plain


def _within(x, band) -> bool:
    return x is not None and band[0] <= x <= band[1]


def _d(x) -> dict:
    return x if isinstance(x, dict) else {}


def _median(cell, reps=None):
    c = _d(cell)
    v = c.get("median")
    if not isinstance(v, (int, float)) or v <= 0:
        return None
    if reps is not None and c.get("n") != reps:
        return None
    return float(v)


def load_dir(path: str) -> dict:
    """The session's files by name; a missing or broken one is absent."""
    root = Path(path)
    out = {}
    for name, rel in (
        ("setup", "setup.result.json"),
        ("tests", "tests.result.json"),
        ("summary", "summary.result.json"),
        ("costs", "check/costs.json"),
        ("result", "check/result.json"),
    ):
        try:
            d = json.loads((root / rel).read_text())
        except (OSError, ValueError):
            continue
        if isinstance(d, dict):
            out[name] = d
    return out


def costs_of(costs: dict) -> dict | None:
    """Medians of the cells the model reads, or None when one is missing or
    was timed with other than REPS repetitions."""
    if costs.get("reps") != REPS:
        return None
    plain = _median(costs.get("plain_step_ms"), REPS)
    table = _median(costs.get("plain_step_table_ms"), REPS)
    again = _median(costs.get("plain_step_table_again_ms"), REPS)
    head = _median(costs.get("head_step_ms"), REPS)
    verify = {
        n: _median(_d(costs.get("verify_table_ms")).get(str(n)), REPS)
        for n in range(1, max(KS) + 2)
    }
    gemv, head_gemv = _d(costs.get("gemv")), _d(costs.get("head_gemv"))
    if None in (plain, table, again, head) or None in verify.values():
        return None
    if not gemv.get("entries") or not head_gemv.get("entries"):
        return None  # the table did not load: the cells are not what they say
    return {
        "plain_step_ms": plain,
        "plain_step_table_ms": table,
        "plain_step_table_again_ms": again,
        "baseline_spread": abs(again - table) / table,
        "table_saves_ms": plain - table,
        "head_step_ms": head,
        "verify_table_ms": verify,
    }


def tokens_of(result: dict, group: str) -> dict | None:
    """tokens a round by draft length for one replay group, or None."""
    g = _d(_d(result.get("replay")).get(group))
    out = {}
    for k in KS:
        r = _d(g.get(str(k)))
        if not (
            isinstance(r.get("rounds"), int)
            and isinstance(r.get("tokens"), int)
            and r["rounds"] > 0
        ):
            return None
        out[k] = r["tokens"] / r["rounds"]
    return out


def model(costs: dict, tokens: dict, plain_ms: float) -> dict:
    """The round model at every draft length, and the best."""
    by_k = {}
    for k in KS:
        round_ms = (
            k * (costs["head_step_ms"] + FUSE_MS)
            + costs["verify_table_ms"][k + 1]
            + ROUND_MS
        )
        by_k[k] = {
            "tokens_per_round": tokens[k],
            "round_ms": round_ms,
            "speedup": plain_ms * tokens[k] / round_ms,
        }
    best = max(KS, key=lambda k: by_k[k]["speedup"])
    return {"by_k": by_k, "best_k": best, "speedup": by_k[best]["speedup"]}


def replay_ok(result: dict, scored: int) -> bool:
    """At every draft length the scored group's replay covers each scored
    sequence's tokens after its first, in a possible number of rounds: a
    round commits 1 to k + 1 tokens."""
    g = _d(_d(result.get("replay")).get(GROUP))
    want = scored * (MAX_TOKENS - 1)
    for k in KS:
        r = _d(g.get(str(k)))
        tokens, rounds = r.get("tokens"), r.get("rounds")
        if not (isinstance(tokens, int) and isinstance(rounds, int)):
            return False
        if tokens != want or not tokens / (k + 1) <= rounds <= tokens:
            return False
    return True


def data_ok(result: dict) -> bool:
    """The result is of the session the doc states: its prompts, tokens and
    training time, no training prompt equal or near a scored one, and the
    scored sequences replayed in full."""
    a, data, train = (
        _d(result.get("args")),
        _d(result.get("data")),
        _d(result.get("train")),
    )
    picked = _d(data.get("picked"))
    scored = _d(data.get("held_sequences")).get(GROUP)
    agree = data.get("teacher_forced_agreement_scored")
    seconds = train.get("seconds")
    return bool(
        all(a.get(f"train_{g}") == n for g, n in TRAIN_PROMPTS.items())
        and all(_d(picked.get(g)).get("train") == n for g, n in TRAIN_PROMPTS.items())
        and data.get("train_sequences") == sum(TRAIN_PROMPTS.values())
        and data.get("train_near_scored") == 0
        and a.get("max_tokens") == MAX_TOKENS
        and scored == SCORED_PROMPTS
        and isinstance(agree, (int, float))
        and agree >= TF_AGREE
        and replay_ok(result, SCORED_PROMPTS)
        and not a.get("max_steps")
        and a.get("train_seconds") == TRAIN_SECONDS
        and isinstance(seconds, (int, float))
        and seconds >= 0.95 * TRAIN_SECONDS
    )


def score(d: dict, pinned: str | None = None) -> dict:
    setup, tests = _d(d.get("setup")), _d(d.get("tests"))
    costs_file, result = _d(d.get("costs")), _d(d.get("result"))
    rcs = _d(_d(d.get("summary")).get("rc"))
    sha = setup.get("sha") or ""

    def at_pin(doc):
        env = _d(doc.get("environment"))
        git = env.get("git")
        return (
            isinstance(git, str)
            and len(git) >= 7
            and (pinned or "").startswith(git)
            and env.get("git_dirty") is False
        )

    clean = (
        bool(re.fullmatch(r"[0-9a-f]{40}", sha))
        and sha == pinned
        and setup.get("dirty") == ""
        and setup.get("rc_checkout") == 0
        and setup.get("rc_sync") == 0
        and "T4" in (setup.get("gpu") or "")
        and tests.get("ok") is True
        and all(rcs.get(p) == 0 for p in ("tests", "costs", "dry", "check"))
        and at_pin(costs_file)
        and at_pin(result)
    )
    costs = costs_of(costs_file)
    tokens = tokens_of(result, GROUP)
    have = costs is not None and tokens is not None and data_ok(result)
    # the baseline the go line reads did not move during the costs part
    steady = bool(have and costs["baseline_spread"] <= BASELINE_AGREE)
    m = m_pr91 = held = None
    if have:
        m = model(costs, tokens, costs["plain_step_table_ms"])
        # against the plain step PR 91 scored with: the table off
        m_pr91 = model(costs, tokens, costs["plain_step_ms"])
        held = {}
        for g in _d(result.get("replay")):
            t = tokens_of(result, g)
            if t is not None and g != GROUP:
                held[g] = model(costs, t, costs["plain_step_table_ms"])
    items = {
        "1": bool(clean and have and steady),
        "2": have and _within(costs["plain_step_ms"], PLAIN_BAND),
        "3": have and _within(costs["table_saves_ms"], TABLE_BAND),
        "4": have and _within(costs["head_step_ms"], HEAD_BAND),
        "5": have and _within(tokens[4], TOKENS_BAND),
        "6": have and _within(m["speedup"], SPEEDUP_BAND),
    }
    if not items["1"]:
        verdict = "void"
    elif m["speedup"] >= GO:
        verdict = "go"
    else:
        verdict = "no_go"
    return {
        "verdict": verdict,
        "items": items,
        "items_held": sum(bool(v) for v in items.values()),
        "group": GROUP,
        "baseline_steady": steady,
        "costs": costs,
        "tokens_per_round": tokens,
        "model": m,
        "model_vs_plain_without_table": m_pr91,
        "other_groups": held,
        # the model's best figure reaches the target with its error allowed for
        "target_by_model": bool(have and m["speedup"] >= TARGET * MODEL_HIGH),
        "go": GO,
        "target": TARGET,
        "sha": sha or None,
        "pinned": pinned,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--pinned", required=True, help="the cleared commit, 40 hex")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    s = score(load_dir(a.dir), a.pinned)
    text = json.dumps(s, indent=1)
    if a.out:
        Path(a.out).write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
