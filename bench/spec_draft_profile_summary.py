"""Where draft-model speculation's time goes, and what limits its speedup.

Reads the profile scripts/spec_draft_profile.py writes and answers, per
prompt group: is the speedup limited by acceptance, by the draft model's cost
or by the verify forward?

A round drafts k tokens (one catch-up forward of the draft model over the
tokens committed since its last round, then k-1 one-token forwards), verifies
them in one target forward of 1+k tokens, and commits the accepted prefix
plus the target's own token. So, against plain decoding at one target step
per token,

    speedup = tokens per round * plain step / round time
    round time = catch-up + (k-1) * draft step + verify(1+k) + other

`accounting` splits the measured rounds of the served (adaptive) policy this
way. `model` predicts a fixed draft length k from three measured things: the
survival curve S(j) = P(the first j drafted tokens are all accepted), taken
at the round starts of the longest fixed-length run; the per-forward costs;
and the other time per round. `ceilings` then removes one cost at a time
(perfect acceptance, a free draft, a verify forward at the price of one plain
step, no other time) and reports the best fixed k under each: the limit is
the term whose removal lifts the ceiling most.

    uv run python -m bench.spec_draft_profile_summary results/<dir> \\
        --out results/<dir>/summary.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics

TARGET = 1.8  # the roadmap row: 1.8x or better on greedy generation


def aggregate(rounds: list[dict]) -> dict:
    """Totals over one engine's rounds (DraftSpecEngine(profile=True).rounds):
    seconds in the draft, the verify forward and the rest of the round, the
    drafter's catch-up and one-token forwards, and by draft position how many
    rounds reached it (drafted that many tokens), tested it (everything
    before it matched) and accepted it."""
    width = max((r["drafted"] for r in rounds), default=0)
    reached, accepted, eligible = [0] * width, [0] * width, [0] * width
    for r in rounds:
        for j in range(r["drafted"]):
            reached[j] += 1
            accepted[j] += j < r["accepted"]
            # position j is tested only when everything before it matched
            eligible[j] += j <= r["accepted"]
    timed = [r for r in rounds if "catchup_s" in r]
    steps = [s for r in timed for s in r["step_s"]]
    return {
        "rounds": len(rounds),
        "drafted": sum(r["drafted"] for r in rounds),
        "accepted": sum(r["accepted"] for r in rounds),
        # every round commits its accepted drafts and the target's own token
        "committed": sum(r["accepted"] + 1 for r in rounds),
        "draft_s": sum(r["draft_s"] for r in rounds),
        "verify_s": sum(r["verify_s"] for r in rounds),
        "round_s": sum(r["round_s"] for r in rounds),
        "catchup_rounds": len(timed),
        "catchup_tokens": sum(r["catchup_tokens"] for r in timed),
        "catchup_s": sum(r["catchup_s"] for r in timed),
        "draft_steps": len(steps),
        "draft_step_s": sum(steps),
        "reached": reached,
        "accepted_at": accepted,
        "eligible": eligible,
    }


def survival(agg: dict) -> list[float]:
    """S(j), j = 1..: of the rounds that drafted at least j tokens, the share
    whose first j were all accepted. accepted_at[j-1] counts exactly those
    (acceptance stops at the first mismatch)."""
    return [a / n if n else 0.0 for a, n in zip(agg["accepted_at"], agg["reached"])]


def conditional(agg: dict) -> list[float | None]:
    """P(position j accepted | every position before it accepted), j = 1..:
    the per-position acceptance rate. None where no round got that far."""
    return [a / n if n else None for a, n in zip(agg["accepted_at"], agg["eligible"])]


def accounting(agg: dict, plain_step_s: float) -> dict:
    """The measured rounds as the identity in the module docstring: tokens
    per round over the round's time in plain steps, with that time split
    into draft, verify and other."""
    n = agg["rounds"]
    per = {
        "draft": agg["draft_s"] / n,
        "verify": agg["verify_s"] / n,
        "other": (agg["round_s"] - agg["draft_s"] - agg["verify_s"]) / n,
    }
    round_s = agg["round_s"] / n
    tok = agg["committed"] / n
    return {
        "tokens_per_round": tok,
        "drafted_per_round": agg["drafted"] / n,
        "accept_rate": agg["accepted"] / agg["drafted"] if agg["drafted"] else 0.0,
        "round_ms": 1e3 * round_s,
        "ms": {k: 1e3 * v for k, v in per.items()},
        "share": {k: v / round_s for k, v in per.items()},
        "plain_steps": {k: v / plain_step_s for k, v in per.items()},
        "round_plain_steps": round_s / plain_step_s,
        "speedup": tok * plain_step_s / round_s,
        "draft_ms_per_drafted_token": 1e3 * agg["draft_s"] / agg["drafted"]
        if agg["drafted"]
        else None,
        "draft_step_ms": 1e3 * agg["draft_step_s"] / agg["draft_steps"]
        if agg["draft_steps"]
        else None,
        "catchup_ms": 1e3 * agg["catchup_s"] / agg["catchup_rounds"]
        if agg["catchup_rounds"]
        else None,
        "catchup_tokens": agg["catchup_tokens"] / agg["catchup_rounds"]
        if agg["catchup_rounds"]
        else None,
    }


def tokens_per_round(s: list[float], k: int) -> float:
    """Expected tokens committed by a round that drafts k: the target's own
    token plus one per position whose prefix was all accepted."""
    return 1.0 + sum(s[:k])


def round_s(k: int, c: dict) -> float:
    """Seconds of a round that drafts k tokens, from the cost terms c:
    catchup_s, draft_step_s, verify_s (a list indexed by tokens verified,
    verify_s[n-1] for n tokens) and other_s."""
    return (
        c["catchup_s"] + (k - 1) * c["draft_step_s"] + c["verify_s"][k] + c["other_s"]
    )


def model(s: list[float], c: dict, plain_step_s: float) -> dict:
    """Predicted speedup of each fixed draft length the inputs cover."""
    kmax = min(len(s), len(c["verify_s"]) - 1)
    out = {}
    for k in range(1, kmax + 1):
        out[k] = tokens_per_round(s, k) * plain_step_s / round_s(k, c)
    return out


def best(pred: dict) -> dict:
    k = max(pred, key=lambda k: (pred[k], -k))
    return {"k": k, "speedup": pred[k]}


def ceilings(s: list[float], c: dict, plain_step_s: float) -> dict:
    """The best fixed k as measured, and with one term removed at a time."""
    n = len(c["verify_s"])
    cases = {
        "measured": (s, c),
        "perfect_acceptance": ([1.0] * len(s), c),
        "free_draft": (s, {**c, "catchup_s": 0.0, "draft_step_s": 0.0}),
        "verify_at_one_plain_step": (s, {**c, "verify_s": [plain_step_s] * n}),
        "no_other": (s, {**c, "other_s": 0.0}),
    }
    return {name: best(model(ss, cc, plain_step_s)) for name, (ss, cc) in cases.items()}


def limit(ceil: dict) -> str:
    """The single term whose removal lifts the ceiling most."""
    rest = {k: v["speedup"] for k, v in ceil.items() if k != "measured"}
    return max(rest, key=lambda k: rest[k])


def _median(xs):
    return statistics.median(xs) if xs else None


def group_summary(g: dict, costs: dict) -> dict:
    """One prompt group: the served policy's accounting, the fixed-length
    runs against the model, and the ceilings."""
    served = g["served"]
    plain_step_s = statistics.fmean(r["plain_step_s"] for r in served["runs"])
    acc = accounting(served["rounds"], plain_step_s)
    fixed = {int(k): v for k, v in g["fixed"].items()}
    longest = max(fixed)
    s = survival(fixed[longest]["rounds"])
    verify_s = [
        costs["verify_ms"][str(n)]["median"] / 1e3 for n in range(1, longest + 2)
    ]
    # catch-up and other time per round, as the fixed-length runs measured them
    cu = [
        v["rounds"]["catchup_s"] / v["rounds"]["catchup_rounds"]
        for v in fixed.values()
        if v["rounds"]["catchup_rounds"]
    ]
    other = [
        (v["rounds"]["round_s"] - v["rounds"]["draft_s"] - v["rounds"]["verify_s"])
        / v["rounds"]["rounds"]
        for v in fixed.values()
    ]
    c = {
        "catchup_s": statistics.fmean(cu),
        "draft_step_s": costs["draft_step_ms"]["median"] / 1e3,
        "verify_s": verify_s,
        "other_s": statistics.fmean(other),
    }
    pred = model(s, c, plain_step_s)
    bracket = statistics.fmean(g["plain_bracket_step_s"])
    measured = {
        k: {
            "speedup": bracket / v["step_s"],
            "tokens_per_round": v["rounds"]["committed"] / v["rounds"]["rounds"],
            "accounting": accounting(v["rounds"], bracket),
            "rows_exact": v["rows_exact"],
        }
        for k, v in sorted(fixed.items())
    }
    ceil = ceilings(s, c, plain_step_s)
    return {
        "plain_step_ms": 1e3 * plain_step_s,
        "served": {
            "speedup": {
                "mean": statistics.fmean(r["speedup"] for r in served["runs"]),
                "min": min(r["speedup"] for r in served["runs"]),
                "max": max(r["speedup"] for r in served["runs"]),
            },
            "decode_speedup": {
                "mean": statistics.fmean(r["decode_speedup"] for r in served["runs"]),
                "min": min(r["decode_speedup"] for r in served["runs"]),
                "max": max(r["decode_speedup"] for r in served["runs"]),
            },
            "rows_exact_min": min(r["rows_exact"] for r in served["runs"]),
            "accounting": acc,
            # outside the rounds: the draft model's prefill of each prompt
            "draft_prefill_ms_per_request": 1e3
            * served["start_s"]
            / served["requests"],
            "accept_by_position": conditional(served["rounds"]),
            "reached": served["rounds"]["reached"],
        },
        "survival": {
            "k": longest,
            "s": s,
            "reached": fixed[longest]["rounds"]["reached"],
        },
        "accept_by_position": conditional(fixed[longest]["rounds"]),
        "cost_terms_ms": {
            "catchup": 1e3 * c["catchup_s"],
            "draft_step": 1e3 * c["draft_step_s"],
            "verify": [1e3 * v for v in verify_s],
            "other": 1e3 * c["other_s"],
            "plain_step": 1e3 * plain_step_s,
        },
        "fixed": measured,
        "model": {str(k): v for k, v in pred.items()},
        # against the rounds alone (the model has no draft prefill in it)
        "model_error": {
            str(k): pred[k] / measured[k]["accounting"]["speedup"] - 1
            for k in measured
            if k in pred
        },
        "ceilings": ceil,
        "limit": limit(ceil),
        "target": TARGET,
        "reaches_target": {k: v["speedup"] >= TARGET for k, v in ceil.items()},
    }


def summarize(path: str) -> dict:
    d = json.loads((pathlib.Path(path) / "spec_draft_profile.json").read_text())
    costs = d["costs"]
    plain = costs["plain_step_ms"]["median"]
    out = {
        "environment": {
            k: d["environment"].get(k) for k in ("git", "git_dirty", "gpu", "date")
        },
        "args": d["args"],
        "device": d["target_device"],
        "dtype": d["dtype"],
        "costs_ms": {
            "context_len": costs["context_len"],
            "plain_step": plain,
            "draft_step": costs["draft_step_ms"]["median"],
            "draft_over_plain": costs["draft_step_ms"]["median"] / plain,
            "verify": {n: v["median"] for n, v in costs["verify_ms"].items()},
            "verify_over_plain": {
                n: v["median"] / plain for n, v in costs["verify_ms"].items()
            },
            "catchup": {n: v["median"] for n, v in costs["draft_catchup_ms"].items()},
        },
        "groups": {g: group_summary(v, costs) for g, v in d["groups"].items()},
    }
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("path")
    p.add_argument("--out")
    a = p.parse_args(argv)
    s = summarize(a.path)
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(s, indent=1) + "\n")
    print(
        json.dumps(
            {
                g: {
                    "served": round(v["served"]["speedup"]["mean"], 3),
                    "limit": v["limit"],
                    "ceilings": {
                        k: round(c["speedup"], 3) for k, c in v["ceilings"].items()
                    },
                }
                for g, v in s["groups"].items()
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
