"""GraphedDrafter (server/spec_draft.py): the draft model stepped through the
paged decode path. On the tiny model on CPU: it proposes what GreedyDrafter
proposes through every catch-up and rollback, the engine's output stays the
naive engine's, and with the CUDA-graph stand-in every drafted token is a
replay."""

from __future__ import annotations

import pytest

from server.engine import NaiveEngine
from server.request import Request, SamplingParams
from server.spec_draft import DraftSpecEngine, GraphedDrafter, GreedyDrafter
from tests.tiny import tiny_runner

PROMPTS = ["The quick brown fox", "def f(x):\n    return", "aaaa bbbb aaaa"]
N = 40


def _serve(eng, prompts=PROMPTS, n=N):
    outs = []
    for i, p in enumerate(prompts):
        r = Request(
            i, p, SamplingParams(max_tokens=n, temperature=0.0, ignore_eos=True)
        )
        r.status = "queued"
        eng._process(r)
        outs.append(list(r.output_tokens))
    return outs


@pytest.fixture
def stand_in(monkeypatch):
    """The graphed state off CUDA: a bucket's graph reruns its forward."""
    from server import paged_exec
    from server.kernels import graph_step
    from tests.test_lora_graphs import _Uncaptured

    monkeypatch.setattr(paged_exec, "_graphs_on", lambda model: True)
    monkeypatch.setattr(graph_step, "GraphedDecode", _Uncaptured)


def _script(drafter, ids, rounds):
    """Drive a drafter as the engine would: propose k, accept `acc` of them,
    then the target commits one token of its own (here: 7 + round)."""
    drafter.start(ids)
    context = list(ids) + [5]
    got = []
    for i, (k, acc) in enumerate(rounds):
        d = drafter.propose(context, k)
        got.append(d)
        acc = min(acc, len(d))
        drafter.commit(len(context) + min(acc, len(d) - 1))
        context += d[:acc] + [7 + i]
    return got


ROUNDS = [(4, 4), (6, 0), (3, 1), (1, 1), (1, 0), (5, 4), (6, 6), (2, 1)]


@pytest.mark.parametrize("graphs", [False, True])
def test_it_proposes_what_the_eager_drafter_proposes(graphs, request):
    if graphs:
        request.getfixturevalue("stand_in")
    ids = list(b"hello, world")
    want = _script(GreedyDrafter(tiny_runner(seed=1)), ids, ROUNDS)
    g = GraphedDrafter(tiny_runner(seed=1), max_ctx=256)
    assert _script(g, ids, ROUNDS) == want
    # a second request on the same drafter replaces the row
    ids2 = list(b"another prompt entirely")
    want2 = _script(GreedyDrafter(tiny_runner(seed=1)), ids2, ROUNDS[::-1])
    assert _script(g, ids2, ROUNDS[::-1]) == want2
    assert g.st.size == 1
    fed = sum(k for k, _ in ROUNDS)  # one catch-up token a round here, k-1 more
    if graphs:
        # every token fed was a replay; a full acceptance feeds one more
        assert g.graph_steps >= 2 * fed
    else:
        assert g.graph_steps == 0


@pytest.mark.parametrize("graphs", [False, True])
def test_the_engines_output_is_the_naive_engines(graphs, request):
    if graphs:
        request.getfixturevalue("stand_in")
    m = tiny_runner()
    want = _serve(NaiveEngine(m))
    eager = DraftSpecEngine(m, draft_model=tiny_runner(seed=1))
    assert _serve(eager) == want
    eng = DraftSpecEngine(m, draft_model=tiny_runner(seed=1), draft_graph=True)
    assert _serve(eng) == want
    # the same drafts, so the same rounds
    for k in ("forwards", "proposed", "accepted", "committed"):
        assert eng.stats()[k] == eager.stats()[k], k
    assert (eng.stats()["draft_graph_steps"] > 0) == graphs
    assert eager.stats()["draft_graph_steps"] == 0


def test_the_target_drafting_for_itself_accepts_everything():
    m = tiny_runner()
    eng = DraftSpecEngine(m, draft_model=tiny_runner(), draft_graph=True)
    assert _serve(eng) == _serve(NaiveEngine(m))
    s = eng.stats()
    assert s["accepted"] == s["proposed"] > 0


def test_profile_times_the_graphed_drafters_forwards(stand_in):
    m = tiny_runner()
    eng = DraftSpecEngine(
        m, draft_model=tiny_runner(seed=1), draft_graph=True, profile=True
    )
    want = _serve(NaiveEngine(m))
    assert _serve(eng) == want
    model_rounds = [r for r in eng.rounds if r["drafted"] and r["src"] == "model"]
    assert model_rounds and all("catchup_s" in r for r in model_rounds)
    assert all(len(r["step_s"]) == r["drafted"] - 1 for r in model_rounds)
    assert all(r["catchup_tokens"] >= 1 for r in model_rounds)
    # a later engine run without profile stops the clock reads
    eng.profile = False
    _serve(eng, PROMPTS[:1])
    assert eng.graphed.times is None


def test_the_hybrid_drafter_wraps_the_graphed_one(stand_in):
    m = tiny_runner()
    eng = DraftSpecEngine(
        m, draft_model=tiny_runner(seed=1), draft_graph=True, lookup=2
    )
    assert _serve(eng) == _serve(NaiveEngine(m))
    assert eng.stats()["draft_graph_steps"] > 0


def test_the_reservation_covers_the_request_and_its_longest_draft():
    m = tiny_runner()
    eng = DraftSpecEngine(m, draft_model=tiny_runner(seed=1), draft_graph=True, max_k=6)
    _serve(eng, PROMPTS[:1], n=20)
    assert eng.graphed.budget == 20 + 6 + 2
    g = eng.graphed
    # the row never grew past what was reserved
    assert g.st.true_len[0] <= len(PROMPTS[0].encode()) + g.budget


def test_a_prompt_that_leaves_no_room_is_refused():
    g = GraphedDrafter(tiny_runner(seed=1), max_ctx=32)
    with pytest.raises(ValueError, match="no room"):
        g.start(list(range(40)))
