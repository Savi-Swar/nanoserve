"""The draft-speculation profile: the engine's per-round record
(DraftSpecEngine(profile=True, adapt=...)), its scorer
(bench/spec_draft_profile_summary.py) on hand-made rounds, the runner
(scripts/spec_draft_profile.py) on tiny models, and the Kaggle script
(scripts/kaggle_spec_profile.py), read without running it.

Everything runs on tests/tiny.py (a 2-layer random Qwen2 in the real
ModelRunner): the target drafting for itself accepts every token, a wrapper
that corrupts chosen positions forces rejections there, and a second random
model as the draft is rejected almost everywhere.
"""

from __future__ import annotations

import importlib.util
import json
import math
import pathlib
import re

import pytest

from bench import spec_draft_profile_summary as ps
from server.engine import NaiveEngine
from server.request import Request, SamplingParams
from server.spec_draft import DraftSpecEngine, GreedyDrafter
from tests.tiny import EOS, tiny_runner

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts" / "spec_draft_profile.py"
KAGGLE = ROOT / "scripts" / "kaggle_spec_profile.py"
PROMPTS = ["hello world", "abc", "The quick brown fox jumps", "x"]
N = 24


def _load(path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # main() is behind __name__ == "__main__"
    return mod


@pytest.fixture(scope="module")
def m():
    return tiny_runner()


@pytest.fixture(scope="module")
def d():
    return tiny_runner(seed=1)


@pytest.fixture(scope="module")
def sp():
    return _load(RUNNER)


def _serve(eng, n=N, prompts=PROMPTS, ignore_eos=True):
    reqs = []
    for i, p in enumerate(prompts):
        r = Request(
            i, p, SamplingParams(max_tokens=n, temperature=0.0, ignore_eos=ignore_eos)
        )
        r.status = "queued"
        eng._process(r)
        reqs.append(r)
    return reqs


def _outs(eng, **kw):
    return [r.output_tokens for r in _serve(eng, **kw)]


@pytest.fixture(scope="module")
def ref(m):
    out = _outs(NaiveEngine(m))
    assert all(len(o) == N for o in out)
    assert len({t for o in out for t in o}) > 20  # outputs actually vary
    return out


class Scripted:
    """The real drafter, with a wrong token at chosen positions: bad maps the
    index of a propose call to the draft position it corrupts."""

    def __init__(self, inner, bad: dict[int, int]):
        self.inner = inner
        self.bad = bad
        self.calls = 0

    def start(self, ids):
        self.inner.start(ids)

    def propose(self, context, k, limit=None):
        out = list(self.inner.propose(context, k))
        p = self.bad.get(self.calls)
        self.calls += 1
        if p is not None and p < len(out):
            out[p] = (out[p] + 1) % 256
        return out

    def commit(self, n):
        self.inner.commit(n)


class Opaque:
    """A drafter the engine cannot time: no `times`, and its inner drafter
    is not under the name the engine looks for."""

    def __init__(self, real):
        self.real = real

    def start(self, ids):
        self.real.start(ids)

    def propose(self, context, k, limit=None):
        return self.real.propose(context, k)

    def commit(self, n):
        self.real.commit(n)


class HalfTimed(Opaque):
    """Has `times`, but records only every other propose."""

    times = None

    def propose(self, context, k, limit=None):
        out = self.real.propose(context, k)
        if len(self.times) * 2 < self.calls + 1:
            self.times.append((7, 0.5, [0.25] * (len(out) - 1)))
        self.calls += 1
        return out

    def start(self, ids):
        self.calls = 0
        self.real.start(ids)


BAD = {1: 0, 2: 0, 3: 1, 5: 2}


def _engines(m, d, **kw):
    """Full acceptance, scripted rejections, and a draft that rarely agrees."""
    return {
        "self": DraftSpecEngine(m, draft_model=m, **kw),
        "scripted": DraftSpecEngine(
            m, drafter_factory=lambda: Scripted(GreedyDrafter(m), BAD), **kw
        ),
        "other": DraftSpecEngine(m, draft_model=d, **kw),
    }


def _by_req(rounds):
    out: dict[int, list[dict]] = {}
    for r in rounds:
        out.setdefault(r["req"], []).append(r)
    return out


# --------------------------------------------------------------------------
# the engine
# --------------------------------------------------------------------------
def test_without_profile_nothing_is_recorded_and_tokens_are_naive(m, d, ref):
    for name, eng in _engines(m, d).items():
        assert eng.profile is False and eng.adapt is True
        assert _outs(eng) == ref, name
        assert eng.rounds == [] and eng.start_s == 0.0, name


def test_profile_does_not_change_the_tokens(m, d, ref):
    for name, eng in _engines(m, d, profile=True).items():
        assert _outs(eng) == ref, name
        assert eng.rounds, name
    assert _outs(DraftSpecEngine(m, draft_model=m, adapt=False, profile=True)) == ref


def test_one_entry_per_round_accounts_for_every_token(m, d):
    seen = set()
    for name, eng in _engines(m, d, profile=True).items():
        reqs = _serve(eng)
        # one verify forward per round, after each request's prefill
        assert len(eng.rounds) == eng.forwards - len(reqs), name
        assert sum(r["drafted"] for r in eng.rounds) == eng.proposed, name
        assert sum(r["accepted"] for r in eng.rounds) == eng.accepted, name
        assert eng.start_s > 0, name
        per = _by_req(eng.rounds)
        assert sorted(per) == [r.id for r in reqs], name
        for req in reqs:
            rounds = per[req.id]
            # with EOS ignored the drafter never drafts past the budget (k is
            # cut to max_tokens - output - 1), so nothing committed is dropped
            assert sum(r["accepted"] + 1 for r in rounds) == len(req.output_tokens) - 1
            for r in rounds:
                assert 0 <= r["accepted"] <= r["drafted"]
                assert r["src"] == "model"
                assert r["draft_s"] >= 0 and r["verify_s"] > 0
                assert r["round_s"] >= r["draft_s"] + r["verify_s"] - 1e-9
                seen.add(
                    "full"
                    if r["accepted"] == r["drafted"]
                    else "none"
                    if r["accepted"] == 0
                    else "part"
                )
    assert seen == {"full", "none", "part"}


def _catchup(rounds, prompt_len):
    """What the drafter's catch-up forward was fed each round: the context
    it does not hold yet. It starts one short of the prompt, runs to the end
    of its own draft less one, and is cropped to what was committed."""
    cur, ctx, out = prompt_len - 1, prompt_len + 1, []
    for r in rounds:
        n, acc = r["drafted"], r["accepted"]
        if n and r["src"] == "model":
            out.append(ctx - cur)
            cur = ctx + n - 1
        else:
            out.append(None)
        cur = min(cur, ctx + min(acc, max(0, n - 1)))
        ctx += acc + 1
    return out


def test_model_rounds_carry_the_drafters_forward_times(m, d):
    for name, eng in _engines(m, d, profile=True).items():
        reqs = _serve(eng)
        per = _by_req(eng.rounds)
        for req in reqs:
            rounds = per[req.id]
            want = _catchup(rounds, len(m.encode(req.prompt)))
            for i, (r, w) in enumerate(zip(rounds, want)):
                if r["drafted"] == 0:
                    assert not {"catchup_tokens", "catchup_s", "step_s"} & set(r)
                    continue
                assert r["catchup_tokens"] == w, (name, req.id, i)
                # the first round and a round after full acceptance feed two
                # tokens (the last draft and the target's own), others one
                full = i == 0 or rounds[i - 1]["accepted"] == rounds[i - 1]["drafted"]
                assert w == (2 if full else 1)
                assert r["catchup_s"] > 0
                assert len(r["step_s"]) == r["drafted"] - 1
                assert all(s > 0 for s in r["step_s"])
                # the catch-up and the steps are inside the draft's time
                assert r["catchup_s"] + sum(r["step_s"]) <= r["draft_s"] + 1e-9
    # the draft that never agrees ends every request on an empty draft
    other = _by_req(eng.rounds)
    assert all(rs[-1]["drafted"] == 0 for rs in other.values())
    assert all(r["drafted"] > 0 for rs in other.values() for r in rs[:-1])


def test_scripted_rejections_land_where_they_were_put(m):
    eng = DraftSpecEngine(
        m,
        drafter_factory=lambda: Scripted(GreedyDrafter(m), BAD),
        profile=True,
        adapt=False,
        start_k=4,
        max_k=4,
    )
    _serve(eng, prompts=PROMPTS[:1])
    got = [(r["drafted"], r["accepted"]) for r in eng.rounds]
    # 1 + 5 + 1 + 1 + 2 + 5 + 3 + 5 = 23 tokens: the last round drafts nothing
    assert got == [(4, 4), (4, 0), (4, 0), (4, 1), (4, 4), (4, 2), (4, 4), (0, 0)]


@pytest.mark.parametrize("k", [1, 3, 5])
def test_fixed_length_drafts_exactly_k_until_the_budget_cuts_it(m, d, ref, k):
    for name, eng in _engines(
        m, d, profile=True, adapt=False, start_k=k, max_k=k
    ).items():
        reqs = _serve(eng)
        assert [r.output_tokens for r in reqs] == ref
        for rounds in _by_req(eng.rounds).values():
            done = 1  # the first token comes from the prefill
            for r in rounds:
                assert r["drafted"] == min(k, N - done - 1), (name, k)
                done += r["accepted"] + 1
            assert done == N
            # k from the first round, shorter only at the request's end
            lens = [r["drafted"] for r in rounds]
            assert lens[0] == k and lens == sorted(lens, reverse=True)


def test_fixed_length_stays_at_start_k_below_max_k(m, d):
    # adapt=True would grow 2 -> 3 after the first fully accepted round
    eng = DraftSpecEngine(m, draft_model=m, profile=True, adapt=False, start_k=2)
    _serve(eng)
    assert eng.max_k == 6
    assert {r["drafted"] for r in eng.rounds} == {2, 1}
    assert all(r["accepted"] == r["drafted"] for r in eng.rounds)
    # ... and would halve 4 -> 2 -> 1 after rounds that accepted nothing
    eng = DraftSpecEngine(m, draft_model=d, profile=True, adapt=False)
    _serve(eng)
    assert eng.accepted == 0
    assert {r["drafted"] for r in eng.rounds} >= {4}
    assert all(
        r["drafted"] == 4 for rs in _by_req(eng.rounds).values() for r in rs[:-5]
    )


def test_adaptive_length_grows_after_full_and_halves_after_none(m, d):
    moves = set()
    for name, eng in _engines(m, d, profile=True, start_k=4, max_k=6).items():
        _serve(eng)
        for rounds in _by_req(eng.rounds).values():
            k, done = 4, 1
            for r in rounds:
                assert r["drafted"] == min(k, N - done - 1), name
                done += r["accepted"] + 1
                if r["drafted"] and r["accepted"] == r["drafted"]:
                    moves.add("grow" if k < 6 else "cap")
                    k = min(6, k + 1)
                elif r["drafted"] and r["accepted"] == 0:
                    moves.add("halve" if k > 1 else "floor")
                    k = max(1, k // 2)
                elif r["drafted"]:
                    moves.add("keep")
    assert moves == {"grow", "cap", "halve", "floor", "keep"}
    # the served default: 4, 5, 6, 6 under full acceptance
    eng = DraftSpecEngine(m, draft_model=m, profile=True)
    _serve(eng, n=40, prompts=PROMPTS[:1])
    assert [r["drafted"] for r in eng.rounds][:4] == [4, 5, 6, 6]


def test_a_drafter_without_times_is_profiled_without_catchup(m, ref):
    eng = DraftSpecEngine(
        m, drafter_factory=lambda: Opaque(GreedyDrafter(m)), profile=True
    )
    assert _outs(eng) == ref
    assert eng.rounds and eng.start_s > 0
    for r in eng.rounds:
        assert set(r) == {
            "req",
            "drafted",
            "accepted",
            "src",
            "draft_s",
            "verify_s",
            "round_s",
        }
    # the scorer reads such rounds: no catch-up, no steps
    agg = ps.aggregate(eng.rounds)
    assert agg["catchup_rounds"] == 0 and agg["draft_steps"] == 0
    assert agg["committed"] == sum(len(o) - 1 for o in ref)
    acc = ps.accounting(agg, 0.01)
    assert acc["catchup_ms"] is None and acc["draft_step_ms"] is None


def test_times_that_do_not_line_up_with_the_rounds_are_dropped(m, ref):
    made = []

    def factory():
        made.append(HalfTimed(GreedyDrafter(m)))
        return made[-1]

    eng = DraftSpecEngine(m, drafter_factory=factory, profile=True)
    assert _outs(eng) == ref
    assert len(made) == len(PROMPTS)
    for drafter, rounds in zip(made, _by_req(eng.rounds).values()):
        ran = [r for r in rounds if r["drafted"]]
        # the engine reset `times` and the drafter filled half of it
        assert 0 < len(drafter.times) < len(ran) == drafter.calls
    assert not any("catchup_s" in r or "step_s" in r for r in eng.rounds)


def test_lookup_rounds_carry_no_catchup_and_the_model_rounds_stay_aligned(m, ref):
    eng = DraftSpecEngine(m, draft_model=m, lookup=1, profile=True)
    reqs = _serve(eng)
    assert [r.output_tokens for r in reqs] == ref
    look = [r for r in eng.rounds if r["src"] == "lookup"]
    assert len(look) == eng.lookup_rounds > 0
    assert not any("catchup_s" in r or "step_s" in r for r in look)
    late = 0
    per = _by_req(eng.rounds)
    for req in reqs:
        rounds = per[req.id]
        assert sum(r["accepted"] + 1 for r in rounds) == len(req.output_tokens) - 1
        want = _catchup(rounds, len(m.encode(req.prompt)))
        for r, w in zip(rounds, want):
            assert r.get("catchup_tokens") == w
            if w is not None:
                assert len(r["step_s"]) == r["drafted"] - 1
                late += w > 2
    # after lookup rounds the draft model catches up on all they committed
    assert late > 0


def test_tokens_after_eos_are_counted_by_the_round_but_not_served(m):
    """With EOS honoured the round that drafts across it commits less than
    accepted + 1; the runner always ignores EOS, where the two are equal."""
    want = _serve(NaiveEngine(m), n=64, prompts=PROMPTS[2:3], ignore_eos=False)[0]
    assert want.output_tokens[-1] == EOS and len(want.output_tokens) == 33
    # drafts of 3, 4, 5, 6, 6 commit 4 + 5 + 6 + 7 + 7 = 29 after the first
    # token; the next round's 7 run 4 past the EOS at 33
    eng = DraftSpecEngine(m, draft_model=m, profile=True, start_k=3)
    got = _serve(eng, n=64, prompts=PROMPTS[2:3], ignore_eos=False)[0]
    assert got.output_tokens == want.output_tokens
    assert [r["accepted"] for r in eng.rounds] == [3, 4, 5, 6, 6, 6]
    over = sum(r["accepted"] + 1 for r in eng.rounds) - (len(got.output_tokens) - 1)
    assert over == 4
    assert ps.aggregate(eng.rounds)["committed"] == len(got.output_tokens) - 1 + over
    assert eng.committed == len(got.output_tokens)


# --------------------------------------------------------------------------
# the scorer, on hand-made rounds
# --------------------------------------------------------------------------
def _round(drafted, accepted, draft=0.004, verify=0.014, total=0.019, catchup=0.002):
    r = {
        "req": 0,
        "drafted": drafted,
        "accepted": accepted,
        "src": "model",
        "draft_s": draft,
        "verify_s": verify,
        "round_s": total,
    }
    if drafted and catchup is not None:
        r["catchup_tokens"] = 1 + (accepted == drafted)
        r["catchup_s"] = catchup
        r["step_s"] = [0.001] * (drafted - 1)
    return r


MIXED = [
    _round(3, 3),
    _round(3, 1),
    _round(2, 0),
    _round(1, 1, catchup=None),
    _round(0, 0, draft=0.0, verify=0.010, total=0.011),
]


def test_aggregate_counts_by_position():
    a = ps.aggregate(MIXED)
    assert a["rounds"] == 5 and a["drafted"] == 9 and a["accepted"] == 5
    assert a["committed"] == 10  # accepted + one target token per round
    assert a["reached"] == [4, 3, 2]
    assert a["accepted_at"] == [3, 1, 1]
    # tested: position 0 always; 1 by (3,3) and (3,1); 2 by (3,3) alone
    assert a["eligible"] == [4, 2, 1]
    assert a["draft_s"] == pytest.approx(0.016)
    assert a["verify_s"] == pytest.approx(0.066)
    assert a["round_s"] == pytest.approx(0.087)
    assert a["catchup_rounds"] == 3
    assert a["catchup_tokens"] == 2 + 1 + 1
    assert a["catchup_s"] == pytest.approx(0.006)
    assert a["draft_steps"] == 2 + 2 + 1
    assert a["draft_step_s"] == pytest.approx(0.005)


def test_aggregate_of_no_rounds_and_of_empty_drafts():
    a = ps.aggregate([])
    assert a["rounds"] == 0 and a["reached"] == [] and a["committed"] == 0
    assert ps.survival(a) == [] and ps.conditional(a) == []
    a = ps.aggregate([_round(0, 0), _round(0, 0)])
    assert a["rounds"] == 2 and a["committed"] == 2 and a["reached"] == []
    acc = ps.accounting(a, 0.01)
    assert acc["accept_rate"] == 0.0 and acc["draft_ms_per_drafted_token"] is None


def test_survival_and_conditional():
    a = ps.aggregate(MIXED)
    assert ps.survival(a) == pytest.approx([3 / 4, 1 / 3, 1 / 2])
    assert ps.conditional(a) == pytest.approx([3 / 4, 1 / 2, 1.0])
    # nobody got past a rejected first token: the later positions were
    # reached (drafted) but never tested
    a = ps.aggregate([_round(3, 0), _round(3, 0)])
    assert a["reached"] == [2, 2, 2] and a["eligible"] == [2, 0, 0]
    assert ps.survival(a) == [0.0, 0.0, 0.0]
    assert ps.conditional(a) == [0.0, None, None]
    # a position no round drafted
    assert ps.survival({"accepted_at": [0, 0], "reached": [5, 0]}) == [0.0, 0.0]
    assert ps.conditional({"accepted_at": [2, 0], "eligible": [4, 0]}) == [0.5, None]


def test_survival_is_the_product_of_the_conditionals_at_one_length():
    accepted = [4, 4, 3, 2, 2, 2, 1, 0, 0, 4]
    a = ps.aggregate([_round(4, x) for x in accepted])
    s, c = ps.survival(a), ps.conditional(a)
    assert s == pytest.approx([0.8, 0.7, 0.4, 0.3])
    assert c == pytest.approx([8 / 10, 7 / 8, 4 / 7, 3 / 4])
    for j in range(4):
        assert s[j] == pytest.approx(math.prod(c[: j + 1]))
    # not so with mixed lengths: a short round leaves the later positions
    assert ps.survival(ps.aggregate(MIXED))[1] < ps.survival(ps.aggregate(MIXED))[2]


def test_accounting_is_the_docstrings_identity():
    a = ps.aggregate(MIXED)
    plain = 0.010
    acc = ps.accounting(a, plain)
    assert acc["tokens_per_round"] == pytest.approx(2.0)
    assert acc["drafted_per_round"] == pytest.approx(1.8)
    assert acc["accept_rate"] == pytest.approx(5 / 9)
    assert acc["round_ms"] == pytest.approx(17.4)
    assert acc["ms"] == pytest.approx({"draft": 3.2, "verify": 13.2, "other": 1.0})
    assert sum(acc["share"].values()) == pytest.approx(1.0)
    assert acc["share"]["verify"] == pytest.approx(0.066 / 0.087)
    assert acc["plain_steps"] == pytest.approx(
        {"draft": 0.32, "verify": 1.32, "other": 0.1}
    )
    assert acc["round_plain_steps"] == pytest.approx(1.74)
    # speedup = tokens per round * plain step / round time
    assert acc["speedup"] == pytest.approx(2.0 * 0.010 / 0.0174)
    assert acc["speedup"] == pytest.approx(
        acc["tokens_per_round"] / acc["round_plain_steps"]
    )
    assert acc["draft_ms_per_drafted_token"] == pytest.approx(16 / 9)
    assert acc["draft_step_ms"] == pytest.approx(1.0)
    assert acc["catchup_ms"] == pytest.approx(2.0)
    assert acc["catchup_tokens"] == pytest.approx(4 / 3)
    # a slower plain step is a proportionally larger speedup
    assert ps.accounting(a, 0.020)["speedup"] == pytest.approx(2 * acc["speedup"])


S = [0.8, 0.5, 0.2]
C = {"catchup_s": 2.0, "draft_step_s": 1.0, "verify_s": [10, 11, 12, 14], "other_s": 1}
PLAIN = 10.0


def test_tokens_per_round():
    assert ps.tokens_per_round(S, 1) == pytest.approx(1.8)
    assert ps.tokens_per_round(S, 2) == pytest.approx(2.3)
    assert ps.tokens_per_round(S, 3) == pytest.approx(2.5)
    assert ps.tokens_per_round(S, 9) == pytest.approx(2.5)  # no curve past 3
    assert ps.tokens_per_round([1.0] * 5, 4) == 5.0


def test_round_s_verifies_one_more_token_than_it_drafts():
    # k drafts are 1 catch-up and k-1 steps; the verify forward has k+1 tokens
    assert ps.round_s(1, C) == 2 + 0 + 11 + 1
    assert ps.round_s(2, C) == 2 + 1 + 12 + 1
    assert ps.round_s(3, C) == 2 + 2 + 14 + 1
    with pytest.raises(IndexError):
        ps.round_s(4, C)


def test_model_covers_the_lengths_both_inputs_cover():
    pred = ps.model(S, C, PLAIN)
    assert pred == pytest.approx({1: 18 / 14, 2: 23 / 16, 3: 25 / 19})
    assert list(ps.model(S[:2], C, PLAIN)) == [1, 2]
    assert list(ps.model(S, {**C, "verify_s": [10, 11, 12]}, PLAIN)) == [1, 2]
    assert ps.model([], C, PLAIN) == {}


def test_best_takes_the_smaller_k_on_a_tie():
    assert ps.best({1: 1.2, 2: 1.5, 3: 1.5}) == {"k": 2, "speedup": 1.5}
    assert ps.best({3: 1.5, 2: 1.5, 1: 1.2}) == {"k": 2, "speedup": 1.5}
    assert ps.best({1: 2.0, 2: 1.0}) == {"k": 1, "speedup": 2.0}
    assert ps.best({1: 1.0, 2: 2.0}) == {"k": 2, "speedup": 2.0}


def test_each_ceiling_removes_only_its_own_term():
    c = ps.ceilings(S, C, PLAIN)
    assert list(c) == [
        "measured",
        "perfect_acceptance",
        "free_draft",
        "verify_at_one_plain_step",
        "no_other",
    ]
    want = {
        "measured": (2, 23 / 16),
        # 1 + k tokens over the same rounds: 20/14, 30/16, 40/19
        "perfect_acceptance": (3, 40 / 19),
        # no catch-up and no steps: 18/12, 23/13, 25/15
        "free_draft": (2, 23 / 13),
        # verify 10 at every length: 18/13, 23/14, 25/15
        "verify_at_one_plain_step": (3, 25 / 15),
        # 18/13, 23/15, 25/18
        "no_other": (2, 23 / 15),
    }
    for name, (k, speedup) in want.items():
        assert c[name]["k"] == k, name
        assert c[name]["speedup"] == pytest.approx(speedup), name
    assert ps.limit(c) == "perfect_acceptance"
    # the verify forward is priced at the plain step, not at its own
    # one-token time (verify_s[0], which no round's time reads)
    c9 = ps.ceilings(S, {**C, "verify_s": [9, 11, 12, 14]}, PLAIN)
    assert c9 == c
    # the inputs are not edited in place
    assert C["verify_s"] == [10, 11, 12, 14] and C["catchup_s"] == 2.0


def test_perfect_acceptance_changes_nothing_when_the_curve_is_one():
    c = ps.ceilings([1.0, 1.0, 1.0], C, PLAIN)
    assert c["perfect_acceptance"] == c["measured"]
    assert c["measured"]["k"] == 3
    assert c["measured"]["speedup"] == pytest.approx(40 / 19)
    for name in ("free_draft", "verify_at_one_plain_step", "no_other"):
        assert c[name]["speedup"] > c["measured"]["speedup"]


def test_limit_is_the_largest_ceiling_other_than_measured():
    def ceil(**kw):
        return {k: {"k": 1, "speedup": v} for k, v in kw.items()}

    assert ps.limit(ceil(measured=9.0, a=1.0, b=3.0, c=2.0)) == "b"
    assert ps.limit(ceil(a=1.0, measured=0.5, b=0.9)) == "a"
    assert ps.limit(ceil(measured=1.0, a=2.0, b=2.0)) == "a"  # first on a tie


# --- a whole profile, by hand ---------------------------------------------
def _hand_group():
    """Two fixed lengths. k=3 (the survival curve S above): 10 rounds, 1 ms
    catch-up, no other time. k=1: 4 rounds, 3 ms catch-up, 2 ms other."""
    k3 = [
        _round(3, a, draft=0.003, verify=0.014, total=0.017, catchup=0.001)
        for a in [3, 3, 2, 2, 2, 1, 1, 1, 0, 0]
    ]
    k1 = [
        _round(1, a, draft=0.003, verify=0.011, total=0.016, catchup=0.003)
        for a in [1, 1, 1, 0]
    ]
    return {
        "served": {
            "runs": [
                {
                    "plain_step_s": 0.009,
                    "speedup": 1.2,
                    "decode_speedup": 1.3,
                    "rows_exact": 3,
                },
                {
                    "plain_step_s": 0.011,
                    "speedup": 1.4,
                    "decode_speedup": 1.5,
                    "rows_exact": 2,
                },
            ],
            "rounds": ps.aggregate(MIXED),
            "start_s": 0.03,
            "requests": 6,
        },
        "fixed": {
            "1": {
                "start_s": 0.01,
                "tok_s": 100.0,
                "step_s": 0.008,
                "rows_exact": 3,
                "rounds": ps.aggregate(k1),
            },
            "3": {
                "start_s": 0.01,
                "tok_s": 150.0,
                "step_s": 0.0055,
                "rows_exact": 2,
                "rounds": ps.aggregate(k3),
            },
        },
        "plain_bracket_step_s": [0.010, 0.012],
        "plain_bracket_tok_s": [90.0, 80.0],
    }


def _stat(ms):
    return {"median": ms, "p10": ms, "p90": ms, "n": 3}


HAND_COSTS = {
    "context_len": 70,
    "reps": 3,
    "plain_step_ms": _stat(10.5),
    "verify_ms": {str(n): _stat(v) for n, v in zip(range(1, 5), [10, 11, 12, 14])},
    "draft_step_ms": _stat(1.0),
    "draft_catchup_ms": {str(n): _stat(1.0 + n) for n in range(1, 5)},
}


def test_group_summary_by_hand():
    g = ps.group_summary(_hand_group(), HAND_COSTS)
    # the plain step is the served runs' mean, not the costs' single context
    assert g["plain_step_ms"] == pytest.approx(10.0)
    sv = g["served"]
    assert sv["speedup"] == pytest.approx({"mean": 1.3, "min": 1.2, "max": 1.4})
    assert sv["decode_speedup"] == pytest.approx({"mean": 1.4, "min": 1.3, "max": 1.5})
    assert sv["rows_exact_min"] == 2
    assert sv["accounting"]["speedup"] == pytest.approx(2.0 * 0.010 / 0.0174)
    assert sv["draft_prefill_ms_per_request"] == pytest.approx(5.0)
    assert sv["accept_by_position"] == pytest.approx([3 / 4, 1 / 2, 1.0])
    assert sv["reached"] == [4, 3, 2]
    # the survival curve is the longest fixed run's
    assert g["survival"]["k"] == 3 and g["survival"]["reached"] == [10, 10, 10]
    assert g["survival"]["s"] == pytest.approx(S)
    assert g["accept_by_position"] == pytest.approx([8 / 10, 5 / 8, 2 / 5])
    # catch-up and other: the mean over the fixed lengths of each one's mean
    # per round (3 and 1 ms; 2 and 0 ms), whatever their round counts
    ct = g["cost_terms_ms"]
    assert ct["catchup"] == pytest.approx(2.0)
    assert ct["other"] == pytest.approx(1.0)
    assert ct["draft_step"] == pytest.approx(1.0)
    assert ct["verify"] == pytest.approx([10, 11, 12, 14])
    assert ct["plain_step"] == pytest.approx(10.0)
    # so the model and the ceilings are the ones worked out above
    assert g["model"] == pytest.approx({"1": 18 / 14, "2": 23 / 16, "3": 25 / 19})
    assert g["ceilings"]["measured"]["k"] == 2
    assert {k: v["k"] for k, v in g["ceilings"].items()} == {
        "measured": 2,
        "perfect_acceptance": 3,
        "free_draft": 2,
        "verify_at_one_plain_step": 3,
        "no_other": 2,
    }
    assert g["ceilings"]["perfect_acceptance"]["speedup"] == pytest.approx(40 / 19)
    assert g["limit"] == "perfect_acceptance"
    assert g["target"] == 1.8
    assert g["reaches_target"] == {
        "measured": False,
        "perfect_acceptance": True,
        "free_draft": False,
        "verify_at_one_plain_step": False,
        "no_other": False,
    }
    # the fixed runs, against the mean of the two plain runs around them
    fx = g["fixed"]
    assert list(fx) == [1, 3]
    assert fx[1]["speedup"] == pytest.approx(0.011 / 0.008)
    assert fx[3]["speedup"] == pytest.approx(2.0)
    assert fx[1]["tokens_per_round"] == pytest.approx(1.75)
    assert fx[3]["tokens_per_round"] == pytest.approx(2.5)
    assert fx[1]["accounting"]["speedup"] == pytest.approx(1.75 * 0.011 / 0.016)
    assert fx[3]["accounting"]["speedup"] == pytest.approx(2.5 * 0.011 / 0.017)
    assert fx[1]["rows_exact"] == 3 and fx[3]["rows_exact"] == 2
    # the model against the rounds alone, at the lengths that were run
    assert g["model_error"] == pytest.approx(
        {
            "1": (18 / 14) / (1.75 * 0.011 / 0.016) - 1,
            "3": (25 / 19) / (2.5 * 0.011 / 0.017) - 1,
        }
    )


def _hand_profile():
    return {
        "environment": {
            "date": "2026-12-17T01:00:00Z",
            "gpu": "Tesla T4",
            "load_avg": [0.1, 0.1, 0.1],
            "git": "abc1234",
            "git_dirty": False,
        },
        "args": {"runs": 2, "fixed": [1, 3], "groups": ["code", "prose"]},
        "target_device": "cuda:0",
        "dtype": "torch.float16",
        "costs": HAND_COSTS,
        "groups": {"code": _hand_group(), "prose": _hand_group()},
    }


def test_summarize_and_main_on_a_hand_made_directory(tmp_path, capsys):
    (tmp_path / "spec_draft_profile.json").write_text(json.dumps(_hand_profile()))
    s = ps.summarize(str(tmp_path))
    assert s["environment"] == {
        "git": "abc1234",
        "git_dirty": False,
        "gpu": "Tesla T4",
        "date": "2026-12-17T01:00:00Z",
    }
    assert s["args"]["fixed"] == [1, 3]
    assert s["device"] == "cuda:0" and s["dtype"] == "torch.float16"
    cm = s["costs_ms"]
    assert cm["context_len"] == 70
    assert cm["plain_step"] == 10.5 and cm["draft_step"] == 1.0
    assert cm["draft_over_plain"] == pytest.approx(1 / 10.5)
    assert cm["verify"] == {"1": 10, "2": 11, "3": 12, "4": 14}
    assert cm["verify_over_plain"]["4"] == pytest.approx(14 / 10.5)
    assert cm["catchup"] == {"1": 2.0, "2": 3.0, "3": 4.0, "4": 5.0}
    assert list(s["groups"]) == ["code", "prose"]
    # fixed's keys are ints here and strings once written
    want = json.loads(json.dumps(ps.group_summary(_hand_group(), HAND_COSTS)))
    assert json.loads(json.dumps(s["groups"]["code"])) == want

    out = tmp_path / "sub.json"
    assert ps.main([str(tmp_path), "--out", str(out)]) == 0
    assert json.loads(out.read_text()) == json.loads(json.dumps(s))
    assert out.read_text().endswith("}\n")
    line = json.loads(capsys.readouterr().out)
    assert list(line) == ["code", "prose"]
    for g in line.values():
        assert g["served"] == 1.3 and g["limit"] == "perfect_acceptance"
        assert g["ceilings"] == pytest.approx(
            {
                "measured": 23 / 16,
                "perfect_acceptance": 40 / 19,
                "free_draft": 23 / 13,
                "verify_at_one_plain_step": 25 / 15,
                "no_other": 23 / 15,
            },
            abs=6e-4,
        )
        # rounded to three places
        assert all(round(v, 3) == v for v in g["ceilings"].values())
    # without --out it only prints
    out.unlink()
    assert ps.main([str(tmp_path)]) == 0
    assert not out.exists()
    assert json.loads(capsys.readouterr().out) == line


# --------------------------------------------------------------------------
# the runner, on tiny models
# --------------------------------------------------------------------------
def test_stat_is_in_milliseconds(sp):
    sp_stat = sp.stat
    assert sp_stat([0.004]) == {"median": 4.0, "p10": 4.0, "p90": 4.0, "n": 1}
    got = sp_stat([0.001 * i for i in range(9, 0, -1)])
    assert got == pytest.approx({"median": 5.0, "p10": 1.0, "p90": 9.0, "n": 9})
    got = sp_stat([0.002, 0.004])
    assert got["median"] == pytest.approx(3.0) and got["n"] == 2
    assert got["p10"] < got["median"] < got["p90"]


def test_exact_rows_and_compact(sp):
    assert sp.exact_rows([[1, 2], [3], [4, 5]], [[1, 2], [9], [4, 5]]) == 2
    assert sp.exact_rows([], []) == 0
    rows = sp.compact([_round(3, 1), _round(1, 1, catchup=None), _round(0, 0)])
    assert rows == [
        [3, 1, 4.0, 14.0, 19.0, 1, 2.0],
        [1, 1, 4.0, 14.0, 19.0, None, None],
        [0, 0, 4.0, 14.0, 19.0, None, None],
    ]
    assert sp.compact([{**_round(2, 2), "draft_s": 0.0012344}])[0][2] == 1.234


def test_parse_args(sp):
    a = sp.parse_args(["--out", "x"])
    assert a.target == "Qwen/Qwen2.5-1.5B-Instruct"
    assert a.draft == "Qwen/Qwen2.5-0.5B-Instruct"
    assert (a.device, a.runs, a.max_tokens, a.k) == (None, 3, 128, 6)
    assert a.fixed == "1,2,3,4,6,8,12" and a.reps == 30 and a.groups is None
    with pytest.raises(SystemExit):
        sp.parse_args([])
    a = sp.parse_args("--out x --groups code prose --fixed 2,4 --reps 3".split())
    assert a.groups == ["code", "prose"] and a.fixed == "2,4" and a.reps == 3


def test_run_engine_serves_in_order_and_times_the_decode(m, d, sp, ref):
    ids = [m.encode(p) for p in PROMPTS]
    calls = []
    got = sp.run_engine(NaiveEngine(m), ids, N, lambda: calls.append(1))
    assert got["outs"] == ref
    assert len(calls) == 2  # before the clock starts and before it stops
    assert got["tok_s"] > 0 and got["step_s"] > 0
    # step_s is the decode alone (every token after each request's first),
    # so those steps fit in the wall time tok_s is over
    toks = sum(len(o) for o in got["outs"])
    assert got["step_s"] * (toks - len(ids)) <= toks / got["tok_s"]
    eng = DraftSpecEngine(m, draft_model=d, profile=True)
    spec = sp.run_engine(eng, ids, N, m.sync)
    assert sp.exact_rows(got["outs"], spec["outs"]) == len(PROMPTS)
    assert sorted({r["req"] for r in eng.rounds}) == [0, 1, 2, 3]
    assert ids == [m.encode(p) for p in PROMPTS]  # the prompts are not edited


def test_measure_costs_times_the_forwards_it_names(m, d, sp, ref, monkeypatch):
    ids = m.encode(PROMPTS[0])
    warm, max_n, reps = 5, 4, 3
    seen = {"t": [], "d": []}
    for key, runner in (("t", m), ("d", d)):

        def many(tokens, cache, cur, _key=key, _real=runner.decode_many):
            seen[_key].append((list(tokens), cur))
            return _real(tokens, cache, cur)

        monkeypatch.setattr(runner, "decode_many", many, raising=False)
    costs = sp.measure_costs(m, d, ids, max_n, reps, warm)
    assert costs["context_len"] == len(ids) + warm and costs["reps"] == reps
    assert list(costs["verify_ms"]) == ["1", "2", "3", "4"]
    assert list(costs["draft_catchup_ms"]) == ["1", "2", "3", "4"]
    every = [costs["plain_step_ms"], costs["draft_step_ms"]]
    every += list(costs["verify_ms"].values()) + list(
        costs["draft_catchup_ms"].values()
    )
    for s in every:
        # (with three repetitions p10 and p90 are extrapolated)
        assert s["n"] == reps and s["median"] > 0
        assert s["p10"] <= s["median"] <= s["p90"]
    # the verify forward of n tokens: the greedy tokens that follow the
    # context, fed at the context's end, WARM + reps times each
    base = len(ids) + warm
    assert len(seen["t"]) == max_n * (sp.WARM + reps)
    for i, (tokens, cur) in enumerate(seen["t"]):
        n = 1 + i // (sp.WARM + reps)
        assert cur == base and tokens == ref[0][warm : warm + n]
    assert [len(t) for t, _ in seen["d"]] == sorted([1, 2, 3, 4] * (sp.WARM + reps))
    assert all(cur == base for _, cur in seen["d"])


def test_the_runners_pieces_make_a_profile_the_scorer_reads(m, d, sp, tmp_path):
    """One group as scripts/spec_draft_profile.py main() builds it."""
    prompts = [m.encode(p) for p in PROMPTS]
    fixed, n = [1, 2, 4], 16
    costs = sp.measure_costs(m, d, prompts[0], max(fixed) + 1, 3, warm=4)

    def plain():
        return sp.run_engine(NaiveEngine(m), prompts, n, m.sync)

    def spec(**kw):
        eng = DraftSpecEngine(m, draft_model=d, profile=True, **kw)
        return eng, sp.run_engine(eng, prompts, n, m.sync)

    runs, rounds, start_s = [], [], 0.0
    for _ in range(2):
        p = plain()
        eng, s = spec(max_k=6)
        rounds += eng.rounds
        start_s += eng.start_s
        runs.append(
            {
                "plain_step_s": p["step_s"],
                "speedup": s["tok_s"] / p["tok_s"],
                "decode_speedup": p["step_s"] / s["step_s"],
                "rows_exact": sp.exact_rows(p["outs"], s["outs"]),
            }
        )
    ref = plain()
    fx, raw = {}, {}
    for k in fixed:
        eng, got = spec(max_k=k, start_k=k, adapt=False)
        fx[str(k)] = {
            "start_s": eng.start_s,
            "tok_s": got["tok_s"],
            "step_s": got["step_s"],
            "rows_exact": sp.exact_rows(ref["outs"], got["outs"]),
            "rounds": ps.aggregate(eng.rounds),
        }
        raw[str(k)] = sp.compact(eng.rounds)
        assert len(raw[str(k)]) == fx[str(k)]["rounds"]["rounds"]
        assert all(row[0] in (k, min(k, 1), 0) or row[0] < k for row in raw[str(k)])
    after = plain()
    group = {
        "served": {
            "runs": runs,
            "rounds": ps.aggregate(rounds),
            "start_s": start_s,
            "requests": 2 * len(prompts),
        },
        "fixed": fx,
        "plain_bracket_step_s": [ref["step_s"], after["step_s"]],
    }
    profile = {
        "environment": {"git": "abc1234", "git_dirty": True, "gpu": None, "date": "x"},
        "args": {"fixed": fixed},
        "target_device": str(m.device),
        "dtype": str(m.dtype),
        "costs": costs,
        "groups": {"tiny": group},
    }
    (tmp_path / "spec_draft_profile.json").write_text(json.dumps(profile, indent=1))
    out = tmp_path / "summary.json"
    assert ps.main([str(tmp_path), "--out", str(out)]) == 0
    g = json.loads(out.read_text())["groups"]["tiny"]
    assert g["served"]["rows_exact_min"] == len(prompts)
    assert all(v["rows_exact"] == len(prompts) for v in g["fixed"].values())
    assert g["served"]["draft_prefill_ms_per_request"] > 0
    assert g["survival"]["k"] == 4 and len(g["survival"]["s"]) == 4
    assert list(g["model"]) == ["1", "2", "3", "4"]
    assert list(g["model_error"]) == ["1", "2", "4"]
    assert all(v > 0 and math.isfinite(v) for v in g["model"].values())
    assert len(g["cost_terms_ms"]["verify"]) == 5
    assert g["cost_terms_ms"]["catchup"] > 0 and g["cost_terms_ms"]["other"] > 0
    # every fixed round commits accepted + 1 of the 15 tokens after the first
    for k in fixed:
        assert fx[str(k)]["rounds"]["committed"] == len(prompts) * (n - 1)
        assert g["fixed"][str(k)]["tokens_per_round"] >= 1.0
    assert g["limit"] in set(g["ceilings"]) - {"measured"}
    best = max(v["speedup"] for k, v in g["ceilings"].items() if k != "measured")
    assert g["ceilings"][g["limit"]]["speedup"] == best
    # removing the draft's cost, the other time or the rejections never
    # lowers the ceiling. (Pricing the verify forward at the runs' plain
    # step can: the verify times come from measure_costs' one context.)
    for name in ("perfect_acceptance", "free_draft", "no_other"):
        c = g["ceilings"][name]
        assert c["speedup"] >= g["ceilings"]["measured"]["speedup"] - 1e-12, name


def test_the_runners_main_on_tiny_models(m, d, sp, tmp_path, monkeypatch, capsys):
    """main() itself, with the two model names resolved to tiny runners."""
    loaded = []

    def runner(name, device=None, dtype=None):
        loaded.append((name, device, dtype))
        return {"tiny-target": m, "tiny-draft": d}[name]

    monkeypatch.setattr("server.model.ModelRunner", runner)
    out = tmp_path / "prof"
    argv = "--target tiny-target --draft tiny-draft --device cpu --runs 2 --k 6"
    argv += f" --max-tokens 12 --fixed 4,2 --reps 2 --groups code --out {out}"
    assert sp.main(argv.split()) == 0
    assert loaded == [("tiny-target", "cpu", None), ("tiny-draft", "cpu", m.dtype)]
    capsys.readouterr()
    prof = json.loads((out / "spec_draft_profile.json").read_text())
    assert prof["args"]["fixed"] == [2, 4] and "out" not in prof["args"]
    assert list(prof["costs"]["verify_ms"]) == ["1", "2", "3", "4", "5"]
    assert prof["costs"]["reps"] == 2
    g = prof["groups"]["code"]
    assert [r["order"] for r in g["served"]["runs"]] == [
        ["plain", "spec"],
        ["spec", "plain"],
    ]
    assert g["served"]["requests"] == 2 * 3 and g["served"]["start_s"] > 0
    assert all(r["rows_exact"] == r["rows"] == 3 for r in g["served"]["runs"])
    assert list(g["fixed"]) == ["2", "4"]
    for k, v in g["fixed"].items():
        assert v["rows_exact"] == 3 and v["start_s"] > 0
        assert v["rounds"]["committed"] == 3 * 11
        assert len(v["rounds"]["reached"]) == int(k)
    raw = json.loads((out / "spec_draft_profile_rounds.json").read_text())
    assert len(raw["code"]["served"]) == 2
    assert sum(len(x) for x in raw["code"]["served"]) == g["served"]["rounds"]["rounds"]
    assert {k: len(v) for k, v in raw["code"]["fixed"].items()} == {
        k: v["rounds"]["rounds"] for k, v in g["fixed"].items()
    }
    s = ps.summarize(str(out))
    assert s["device"] == "cpu" and s["args"]["runs"] == 2
    assert list(s["groups"]["code"]["model"]) == ["1", "2", "3", "4"]
    assert list(s["groups"]["code"]["model_error"]) == ["2", "4"]


def test_graph_plain_times_the_tokens_after_the_first(sp, monkeypatch):
    """Seconds per token after each request's first, as run_engine counts
    them: the first token comes from the prefill, not the timed loop."""

    class _G:
        feeds = 0

        def __init__(self):
            self.st = type("St", (), {"reqs": []})()
            self.held = []

        def acquire(self):
            self.held.append("acquire")

        def release(self):
            self.held.append("release")

        def start(self, ids):
            r = type("R", (), {"output_tokens": [7]})()
            self.st.reqs = [r]

        def propose(self, context, k):
            self.feeds += k
            return [1] * k

    clock = iter(float(i) for i in range(100))
    monkeypatch.setattr(sp.time, "perf_counter", lambda: next(clock))
    g = _G()
    got = sp.graph_plain(g, [[3, 4], [5]], 5, lambda: None)
    # one clock second around each request's 4 timed tokens
    assert got["step_s"] == 2 / 8
    assert got["outs"] == [[7, 1, 1, 1, 1]] * 2
    assert got["feeds"] == 8 and g.budget == 5 + 8
    assert g.held == ["acquire", "release"]


@pytest.mark.parametrize("graphs", [False, True])
def test_main_reports_the_graphed_states_own_replay_counts(
    m, d, sp, tmp_path, monkeypatch, capsys, graphs
):
    """--draft-graph and --plain-graph: the drafter's and the graphed plain
    decode's replays are the states' own counters, not the forwards asked
    for (with the graphs off they differ)."""
    if graphs:
        from server import paged_exec
        from server.kernels import graph_step
        from tests.test_lora_graphs import _Uncaptured

        monkeypatch.setattr(paged_exec, "_graphs_on", lambda model: True)
        monkeypatch.setattr(graph_step, "GraphedDecode", _Uncaptured)
    monkeypatch.setattr(
        "server.model.ModelRunner",
        lambda name, device=None, dtype=None: {"t": m, "d": d}[name],
    )
    out = tmp_path / "prof"
    argv = "--target t --draft d --device cpu --runs 1 --k 4 --max-tokens 10"
    argv += " --fixed 2 --reps 1 --groups code rewrite --draft-graph --plain-graph"
    assert sp.main([*argv.split(), "--out", str(out)]) == 0
    capsys.readouterr()
    prof = json.loads((out / "spec_draft_profile.json").read_text())
    dr = prof["drafter"]
    assert dr["feeds"] > 0
    assert dr["graph_steps"] == (dr["feeds"] if graphs else 0)
    seen = []
    for g in ("code", "rewrite"):
        pg = prof["groups"][g]["plain_graph"]
        assert pg["rows_exact"] == 3 and pg["step_s"] > 0
        # three requests of 9 timed tokens a group, counted so far
        seen.append(pg["feeds"])
        assert pg["graph_steps"] == (pg["feeds"] if graphs else 0)
    assert seen[1] - seen[0] == seen[0] == 3 * 9


@pytest.mark.parametrize("graphs", [False, True])
def test_main_with_the_graphed_verify(m, d, sp, tmp_path, monkeypatch, capsys, graphs):
    """--verify-graph: one verifier for every engine, its own costs and
    replay counts, the served tokens still plain greedy's."""
    if graphs:
        from server import paged_exec
        from server.kernels import graph_step
        from tests.test_lora_graphs import _Uncaptured

        monkeypatch.setattr(paged_exec, "_graphs_on", lambda model: True)
        monkeypatch.setattr(graph_step, "GraphedDecode", _Uncaptured)
    monkeypatch.setattr(
        "server.model.ModelRunner",
        lambda name, device=None, dtype=None: {"t": m, "d": d}[name],
    )
    out = tmp_path / "prof"
    argv = "--target t --draft d --device cpu --runs 1 --k 4 --max-tokens 10"
    argv += " --fixed 2,5 --reps 1 --groups code --draft-graph --verify-graph"
    argv += " --plain-graph"
    assert sp.main([*argv.split(), "--out", str(out)]) == 0
    capsys.readouterr()
    prof = json.loads((out / "spec_draft_profile.json").read_text())
    c = prof["costs"]
    assert (
        list(c["verify_ms"])
        == list(c["eager_verify_ms"])
        == [str(n) for n in range(1, 7)]
    )
    assert prof["args"]["verify_graph"] is True
    v = prof["verifier"]
    assert v["feeds"] > 0 and v["graph_steps"] == (v["feeds"] if graphs else 0)
    g = prof["groups"]["code"]
    assert all(r["rows_exact"] == r["rows"] == 3 for r in g["served"]["runs"])
    assert all(x["rows_exact"] == 3 for x in g["fixed"].values())
    # one verify step a round, every round of every run
    rounds = g["served"]["rounds"]["rounds"] + sum(
        x["rounds"]["rounds"] for x in g["fixed"].values()
    )
    # plus the cost measurement: 64 + 6 one-token steps to warm the context,
    # then (WARM + reps) timed steps for each length 1 to 6
    costs = 64 + 6 + 6 * (sp.WARM + c["reps"])
    assert v["feeds"] == rounds + costs


def test_main_with_the_merged_catchup(m, d, sp, tmp_path, monkeypatch, capsys):
    """--merge-catchup: the drafter's merged steps counted, their cost timed,
    the served tokens still plain greedy's."""
    from server import paged_exec
    from server.kernels import graph_step
    from tests.test_lora_graphs import _Uncaptured

    monkeypatch.setattr(paged_exec, "_graphs_on", lambda model: True)
    monkeypatch.setattr(graph_step, "GraphedDecode", _Uncaptured)
    monkeypatch.setattr(
        "server.model.ModelRunner",
        lambda name, device=None, dtype=None: {"t": m, "d": d}[name],
    )
    out = tmp_path / "prof"
    argv = "--target t --draft d --device cpu --runs 1 --k 4 --max-tokens 10"
    argv += " --fixed 2,5 --reps 1 --groups code --draft-graph --verify-graph"
    argv += " --plain-graph --merge-catchup"
    assert sp.main([*argv.split(), "--out", str(out)]) == 0
    capsys.readouterr()
    prof = json.loads((out / "spec_draft_profile.json").read_text())
    assert prof["args"]["merge_catchup"] is True
    assert "median" in prof["costs"]["draft_merged2_ms"]
    dr = prof["drafter"]
    assert dr["merged"] > 0 and dr["graph_steps"] == dr["feeds"]
    g = prof["groups"]["code"]
    assert all(r["rows_exact"] == r["rows"] == 3 for r in g["served"]["runs"])
    assert all(x["rows_exact"] == 3 for x in g["fixed"].values())


def test_main_with_the_graphed_plain_paired(m, d, sp, tmp_path, monkeypatch, capsys):
    """--pair-graphed: every served run times the graphed plain decode next to
    the speculative one (in both orders), with each arm's wall-clock window;
    --plain-compile reaches the plain decode's state."""
    from server import paged_exec, spec_draft
    from server.kernels import graph_step
    from tests.test_lora_graphs import _Uncaptured

    monkeypatch.setattr(paged_exec, "_graphs_on", lambda model: True)
    monkeypatch.setattr(graph_step, "GraphedDecode", _Uncaptured)
    monkeypatch.setattr(
        "server.model.ModelRunner",
        lambda name, device=None, dtype=None: {"t": m, "d": d}[name],
    )
    built = []
    real = spec_draft.GraphedDrafter

    class Recorded(real):
        def __init__(self, model, *a, **k):
            built.append((model, k.get("compile", False)))
            super().__init__(model, *a, **k)

    monkeypatch.setattr(spec_draft, "GraphedDrafter", Recorded)
    out = tmp_path / "prof"
    argv = "--target t --draft d --device cpu --runs 2 --k 4 --max-tokens 10"
    argv += " --fixed 2 --reps 1 --groups code --draft-graph --verify-graph"
    argv += " --plain-graph --merge-catchup --plain-compile --pair-graphed"
    assert sp.main([*argv.split(), "--out", str(out)]) == 0
    capsys.readouterr()
    assert built == [(d, False), (m, True)]
    prof = json.loads((out / "spec_draft_profile.json").read_text())
    assert prof["args"]["pair_graphed"] is True and prof["args"]["plain_compile"]
    assert isinstance(prof["environment"]["utc_offset_s"], int)
    g = prof["groups"]["code"]
    runs = g["served"]["runs"]
    assert [r["order"] for r in runs] == [
        ["plain", "gplain", "spec"],
        ["spec", "gplain", "plain"],
    ]
    for r in runs:
        assert r["vs_graphed_plain"] == r["gplain_step_s"] / r["spec_step_s"]
        assert r["gplain_rows_exact"] == r["rows_exact"] == 3
        w = r["windows"]
        assert sorted(w) == ["gplain", "plain", "spec"]
        spans = sorted(w[n] for n in r["order"])
        assert spans == [w[n] for n in r["order"]]  # in the order run
        assert all(a <= b for a, b in spans)
        assert all(x[1] <= y[0] for x, y in zip(spans, spans[1:]))
    assert all(len(x["window"]) == 2 for x in g["fixed"].values())
    assert len(g["plain_graph"]["window"]) == 2
    assert len(g["plain_bracket_windows"]) == 2


def test_unpaired_runs_keep_their_two_arms(m, d, sp, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        "server.model.ModelRunner",
        lambda name, device=None, dtype=None: {"t": m, "d": d}[name],
    )
    out = tmp_path / "prof"
    argv = "--target t --draft d --device cpu --runs 2 --k 4 --max-tokens 6"
    argv += " --fixed 2 --reps 1 --groups code"
    assert sp.main([*argv.split(), "--out", str(out)]) == 0
    capsys.readouterr()
    runs = json.loads((out / "spec_draft_profile.json").read_text())["groups"]["code"][
        "served"
    ]["runs"]
    assert [r["order"] for r in runs] == [["plain", "spec"], ["spec", "plain"]]
    assert all(sorted(r["windows"]) == ["plain", "spec"] for r in runs)
    assert all("vs_graphed_plain" not in r for r in runs)


def test_the_graphed_plain_rows_are_matched_against_eager_plain(
    m, d, sp, tmp_path, monkeypatch, capsys
):
    """Spec's outputs made to differ on one row: spec matches 2 rows, the
    graphed plain decode still all 3 (it is compared with eager plain)."""
    from server import paged_exec
    from server.kernels import graph_step
    from tests.test_lora_graphs import _Uncaptured

    monkeypatch.setattr(paged_exec, "_graphs_on", lambda model: True)
    monkeypatch.setattr(graph_step, "GraphedDecode", _Uncaptured)
    monkeypatch.setattr(
        "server.model.ModelRunner",
        lambda name, device=None, dtype=None: {"t": m, "d": d}[name],
    )
    real = sp.run_engine

    def run(eng, prompts, max_tokens, sync):
        got = real(eng, prompts, max_tokens, sync)
        if type(eng).__name__ == "DraftSpecEngine":
            got["outs"][0] = got["outs"][0][:-1] + [got["outs"][0][-1] + 1]
        return got

    monkeypatch.setattr(sp, "run_engine", run)
    out = tmp_path / "prof"
    argv = "--target t --draft d --device cpu --runs 2 --k 4 --max-tokens 8"
    argv += " --fixed 2 --reps 1 --groups code --draft-graph --verify-graph"
    argv += " --plain-graph --pair-graphed"
    assert sp.main([*argv.split(), "--out", str(out)]) == 0
    capsys.readouterr()
    runs = json.loads((out / "spec_draft_profile.json").read_text())["groups"]["code"][
        "served"
    ]["runs"]
    assert all(r["rows_exact"] == 2 and r["gplain_rows_exact"] == 3 for r in runs)


@pytest.fixture
def _tokyo():
    """The process nine hours east of UTC (no daylight saving there)."""
    import os
    import time

    old = os.environ.get("TZ")
    os.environ["TZ"] = "Asia/Tokyo"
    time.tzset()
    yield
    if old is None:
        del os.environ["TZ"]
    else:
        os.environ["TZ"] = old
    time.tzset()


def test_the_runner_records_the_machines_utc_offset(
    m, d, sp, tmp_path, monkeypatch, capsys, _tokyo
):
    monkeypatch.setattr(
        "server.model.ModelRunner",
        lambda name, device=None, dtype=None: {"t": m, "d": d}[name],
    )
    out = tmp_path / "prof"
    argv = "--target t --draft d --device cpu --runs 1 --k 4 --max-tokens 4"
    argv += " --fixed 2 --reps 1 --groups code"
    assert sp.main([*argv.split(), "--out", str(out)]) == 0
    capsys.readouterr()
    env = json.loads((out / "spec_draft_profile.json").read_text())["environment"]
    assert env["utc_offset_s"] == 9 * 3600


@pytest.mark.parametrize("flag", ["--pair-graphed", "--plain-compile"])
def test_the_plain_flags_need_the_graphed_plain(sp, tmp_path, flag, capsys):
    with pytest.raises(SystemExit):
        sp.main(["--out", str(tmp_path), flag])
    assert "need --plain-graph" in capsys.readouterr().err


# --------------------------------------------------------------------------
# the Kaggle script, read without running it
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def kg():
    return _load(KAGGLE)


def test_the_script_runs_the_profile_the_readme_row_needs(kg, sp):
    cmd = kg.profile_cmd()
    assert cmd.startswith(".venv/bin/python scripts/spec_draft_profile.py ")
    for part in (
        "--device cuda",
        "--target Qwen/Qwen2.5-1.5B-Instruct",
        "--draft Qwen/Qwen2.5-0.5B-Instruct",
        "--runs 5",
        "--fixed 1,2,3,4,6,8,12",
        f"--out {kg.OUT}",
    ):
        assert part in cmd, part
    # ... and the runner parses it
    a = sp.parse_args(cmd.split()[2:])
    assert (a.device, a.runs, a.max_tokens, a.k, a.reps) == ("cuda", 5, 128, 6, 30)
    assert a.target == "Qwen/Qwen2.5-1.5B-Instruct"
    assert a.draft == "Qwen/Qwen2.5-0.5B-Instruct"
    assert a.fixed == "1,2,3,4,6,8,12" and a.out == kg.OUT and a.groups is None


def test_the_script_runs_these_tests_first_and_caps_each_part(kg):
    assert "pytest" in kg.TESTS
    assert kg.TESTS.split()[-1] == "tests/" + pathlib.Path(__file__).name
    assert kg.TESTS.split()[-1] == "tests/test_spec_draft_profile.py"
    assert kg.CAPS_S == {"tests": 600, "profile": 1800, "summary": 300}
    src = KAGGLE.read_text()
    assert 'SHA = os.environ.get("NANOSERVE_SHA", "__SHA__")' in src.splitlines()
    # the tests come before the profile, and a failure stops the session
    assert src.index("sh(TESTS,") < src.index('rcs = {"profile": profile()}')
    assert src.index('raise SystemExit("the profile tests did not pass")') < src.index(
        'rcs = {"profile": profile()}'
    )
    assert "bench.spec_draft_profile_summary" in src


@pytest.mark.parametrize(
    "sha", ["__SHA__", "", "abc1234", "a" * 39, "a" * 41, "A" * 40, "g" * 40]
)
def test_the_script_refuses_a_sha_that_is_not_40_hex(kg, monkeypatch, sha):
    assert kg.SHA == "__SHA__" or re.fullmatch(r"[0-9a-f]{40}", kg.SHA)
    monkeypatch.setattr(kg, "SHA", sha)
    monkeypatch.setattr(kg.os, "makedirs", lambda *a, **kw: pytest.fail("ran"))
    monkeypatch.setattr(kg, "sh", lambda *a, **kw: pytest.fail("ran"))
    with pytest.raises(SystemExit, match="40-hex"):
        kg.main()


ROW = "2026/12/17 01:00:0{}.000, {} MHz, {} W, 50, 40 %, {}"


def test_gpu_samples_reads_the_csv(kg, tmp_path):
    p = tmp_path / "gpu_samples.csv"
    head = "timestamp, clocks.sm [MHz], power.draw [W], temperature.gpu, "
    head += "utilization.gpu [%], clocks_throttle_reasons.active"
    rows = [
        ROW.format(0, 1200, "30.50", "0x0000000000000000"),
        ROW.format(1, 1500, "60.25", "0x0000000000000004"),
        ROW.format(2, 1590, "70.00", "0x0000000000000000"),
        "2026/12/17 01:00:03.000, 1300 MHz",  # cut short by the kill
        ROW.format(4, "[N/A]", "55.00", "0x0000000000000020"),
        "",
    ]
    p.write_text("\n".join([head] + rows) + "\n")
    assert kg.gpu_samples(str(p)) == {
        "n": 3,
        "sm_mhz_mean": 1430.0,
        "sm_mhz_min": 1200.0,
        "sm_mhz_max": 1590.0,
        "power_w_mean": 53.6,
        "throttle_reasons": ["0x0000000000000000", "0x0000000000000004"],
    }
    p.write_text(head + "\n" + rows[0] + "\n")
    assert kg.gpu_samples(str(p))["n"] == 1
    assert kg.gpu_samples(str(p))["power_w_mean"] == 30.5


def test_gpu_samples_of_nothing(kg, tmp_path):
    assert kg.gpu_samples(str(tmp_path / "missing.csv")) == {"n": 0}
    p = tmp_path / "empty.csv"
    p.write_text("")
    assert kg.gpu_samples(str(p)) == {"n": 0}
    p.write_text("timestamp, clocks.sm [MHz], power.draw [W]\n")
    assert kg.gpu_samples(str(p)) == {"n": 0}
