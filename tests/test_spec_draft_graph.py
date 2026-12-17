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
    # a full acceptance feeds one more token the round after
    assert g.feeds >= 2 * fed
    # with graphs every forward asked for was a replay; without, none was
    assert g.graph_steps == (g.feeds if graphs else 0)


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
    s = eng.stats()
    assert s["draft_feeds"] > 0
    assert s["draft_graph_steps"] == (s["draft_feeds"] if graphs else 0)
    assert eager.stats()["draft_graph_steps"] == eager.stats()["draft_feeds"] == 0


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


def test_a_drafter_passed_in_is_shared_between_engines(stand_in):
    m = tiny_runner()
    g = GraphedDrafter(tiny_runner(seed=1), max_ctx=256)
    want = _serve(NaiveEngine(m))
    a = DraftSpecEngine(m, draft_graph=g)
    b = DraftSpecEngine(m, draft_graph=g, adapt=False, start_k=3, max_k=3)
    assert a.graphed is g and b.graphed is g
    assert _serve(a) == want and _serve(b) == want
    assert g.graph_steps == g.feeds > 0


def test_release_gives_the_model_its_own_attention_back():
    from server.kernels.paged_attention_triton import ATTN_NAME

    m = tiny_runner(seed=1)
    own = m.model.config._attn_implementation
    ids = list(b"hello, world")
    want = _script(GreedyDrafter(tiny_runner(seed=1)), ids, ROUNDS)
    g = GraphedDrafter(m, max_ctx=256)
    assert m.model.config._attn_implementation == ATTN_NAME != own
    g.release()
    assert m.model.config._attn_implementation == own
    # eager again: the plain engine runs on it as on an untouched model
    assert _serve(NaiveEngine(m), PROMPTS[:1]) == _serve(
        NaiveEngine(tiny_runner(seed=1)), PROMPTS[:1]
    )
    g.acquire()
    assert m.model.config._attn_implementation == ATTN_NAME
    assert _script(g, ids, ROUNDS) == want
    g.release()
    assert m.model.config._attn_implementation == own


def test_compile_reaches_the_state(monkeypatch):
    seen = {}

    class _State:
        def __init__(self, *a, **k):
            seen.update(k)

    import server.paged_exec as pe

    monkeypatch.setattr(pe, "PagedBatchState", _State)
    GraphedDrafter(tiny_runner(seed=1), compile=True)
    assert seen["graph_compile"] is True and seen["graphs"] is True
    assert seen["graph_buckets"] == (1,)
    GraphedDrafter(tiny_runner(seed=1))
    assert seen["graph_compile"] is False


@pytest.mark.skipif(
    not __import__("torch").cuda.is_available(), reason="needs CUDA: real graphs"
)
def test_on_cuda_every_draft_forward_replays_a_graph(monkeypatch):
    """The real recording, on the session's draft model: every forward the
    drafter is asked for replays a graph, and it proposes what the same
    paged step proposes with the graphs off (as tests/test_graph_step.py
    holds the engine to)."""
    from server import paged_exec
    from server.model import ModelRunner

    runner = ModelRunner("Qwen/Qwen2.5-0.5B-Instruct", device="cuda")
    ids = runner.tokenizer.encode("def fibonacci(n):\n    if n < 2:")
    g = GraphedDrafter(runner, max_ctx=512)
    got = _script(g, ids, ROUNDS)
    assert g.graph_steps == g.feeds > 0
    with monkeypatch.context() as mp:
        mp.setattr(paged_exec, "_graphs_on", lambda model: False)
        e = GraphedDrafter(runner, max_ctx=512)
    want = _script(e, ids, ROUNDS)
    assert e.graph_steps == 0 and e.feeds == g.feeds
    assert got == want


def test_commit_resets_every_length_the_state_keeps():
    """The rollback is both lengths: _lens_t places the writes, true_len
    is what the step's guard (T_max) and the eager path's max_len read. Both
    stay at the drafter's own length through rounds of rejections."""
    g = GraphedDrafter(tiny_runner(seed=1), max_ctx=256)
    ids = list(b"hello, world")
    g.start(ids)
    context = list(ids) + [5]
    for i, (k, acc) in enumerate(ROUNDS):
        d = g.propose(context, k)
        acc = min(acc, len(d))
        n = len(context) + min(acc, len(d) - 1)
        g.commit(n)
        assert g.st.true_len[0] == int(g.st._lens_t[0]) == g.cur == n, i
        context += d[:acc] + [7 + i]
    # never longer than the tokens kept, whatever was fed and dropped
    assert g.feeds > g.cur - len(ids)


# --- the target's verify through the graph (GraphedVerifier) ---------------


@pytest.mark.parametrize("draft_graph", [False, True])
@pytest.mark.parametrize("graphs", [False, True])
def test_a_graphed_verify_serves_the_naive_engines_tokens(graphs, draft_graph, request):
    if graphs:
        request.getfixturevalue("stand_in")
    m = tiny_runner()
    want = _serve(NaiveEngine(m))
    eager = DraftSpecEngine(m, draft_model=tiny_runner(seed=1))
    assert _serve(eager) == want
    eng = DraftSpecEngine(
        m, draft_model=tiny_runner(seed=1), verify_graph=True, draft_graph=draft_graph
    )
    assert _serve(eng) == want
    s = eng.stats()
    # the same drafts and the same verdicts, so the same rounds
    for k in ("forwards", "proposed", "accepted", "committed"):
        assert s[k] == eager.stats()[k], k
    # one verify step a round after each request's prefill
    assert s["verify_feeds"] == s["forwards"] - len(PROMPTS) > 0
    assert s["verify_graph_steps"] == (s["verify_feeds"] if graphs else 0)
    assert eager.stats()["verify_feeds"] == eager.stats()["verify_graph_steps"] == 0
    # the plain engine after it runs on the model's own attention
    assert _serve(NaiveEngine(m), PROMPTS[:1]) == want[:1]


def test_the_verifier_keeps_its_lengths_at_the_committed_tokens():
    from server.spec_draft import GraphedVerifier

    m = tiny_runner()
    v = GraphedVerifier(m, max_ctx=256)
    ids = list(b"hello, world")
    first = v.start(ids)
    assert v.cur == v.st.true_len[0] == len(ids)
    want = _serve(NaiveEngine(m), ["hello, world"], n=12)[0]
    assert first == want[0]
    # feed the true continuation two at a time, rejecting one each round
    context, n = list(ids) + [first], len(ids)
    while len(context) - len(ids) < 10:
        nxt = want[len(context) - len(ids)]
        preds = v.verify([context[n], nxt + 1])  # a wrong draft
        assert preds[0] == nxt
        n += 1
        v.commit(n)
        assert v.cur == v.st.true_len[0] == n
        context.append(preds[0])
    assert context[len(ids) :] == want[:10]
    assert v.feeds == 9


def test_a_verifier_passed_in_is_shared(stand_in):
    from server.spec_draft import GraphedVerifier

    m = tiny_runner()
    v = GraphedVerifier(m, max_ctx=256)
    want = _serve(NaiveEngine(m))
    a = DraftSpecEngine(m, draft_model=tiny_runner(seed=1), verify_graph=v)
    b = DraftSpecEngine(
        m, draft_model=tiny_runner(seed=1), verify_graph=v, adapt=False, start_k=2
    )
    assert a.verifier is v and b.verifier is v
    assert _serve(a) == want and _serve(b) == want
    assert v.graph_steps == v.feeds > 0


def test_a_sampled_request_takes_the_eager_path():
    m = tiny_runner()
    eng = DraftSpecEngine(m, draft_model=tiny_runner(seed=1), verify_graph=True)
    r = Request(0, "abc", SamplingParams(max_tokens=8, temperature=0.8))
    r.status = "queued"
    eng._process(r)
    assert len(r.output_tokens) == 8
    assert eng.fallback == 1 and eng.stats()["verify_feeds"] == 0


@pytest.mark.skipif(
    not __import__("torch").cuda.is_available(), reason="needs CUDA: real graphs"
)
def test_on_cuda_every_verify_replays_a_graph(monkeypatch):
    """The real recording, on the session's target: every verify step the
    verifier is asked for replays a graph, and its argmaxes are the same
    paged step's with the graphs off."""
    from server import paged_exec
    from server.model import ModelRunner
    from server.spec_draft import GraphedVerifier

    runner = ModelRunner("Qwen/Qwen2.5-1.5B-Instruct", device="cuda")
    ids = runner.tokenizer.encode("def fibonacci(n):\n    if n < 2:")

    def script(v):
        out = [v.start(ids)]
        n = len(ids)
        for k in (6, 1, 3, 12, 2):
            preds = v.verify([out[-1]] + [out[-1]] * k)  # drafts mostly wrong
            out.append(preds[0])
            n += 1
            v.commit(n)
        return out

    g = GraphedVerifier(runner, max_ctx=512, max_k=12)
    got = script(g)
    assert g.graph_steps == g.feeds == 5
    g.release()
    with monkeypatch.context() as mp:
        mp.setattr(paged_exec, "_graphs_on", lambda model: False)
        e = GraphedVerifier(runner, max_ctx=512, max_k=12)
    assert script(e) == got and e.graph_steps == 0
    e.release()


def _spy(monkeypatch):
    """Record every attention swap on the target, delegating to the real one."""
    from server.kernels import paged_attention_triton as pat

    calls = []
    use, restore = pat.use_triton_attention, pat.restore_attention

    def spy_use(model, fused_rope=None):
        calls.append(("use", id(model), fused_rope))
        return use(model, fused_rope=fused_rope)

    def spy_restore(model, prev):
        calls.append(("restore", id(model), prev))
        return restore(model, prev)

    monkeypatch.setattr(pat, "use_triton_attention", spy_use)
    monkeypatch.setattr(pat, "restore_attention", spy_restore)
    return calls


def _attn(m):
    return m.model.config._attn_implementation


def test_the_verifier_holds_the_paged_attention_only_inside_a_request(monkeypatch):
    m = tiny_runner()
    before = _attn(m)
    calls = _spy(monkeypatch)
    eng = DraftSpecEngine(m, draft_model=tiny_runner(seed=1), verify_graph=True)
    mine = [c for c in calls if c[1] == id(m.model)]
    # built released, and every install on this model is the unfused rotary
    assert [c[0] for c in mine] == ["use", "restore"] and _attn(m) == before
    assert all(c[2] is False for c in mine if c[0] == "use")
    calls.clear()
    want = _serve(NaiveEngine(m))
    assert _serve(eng) == want and _attn(m) == before
    mine = [c[:1] + c[2:] for c in calls if c[1] == id(m.model)]
    assert mine == [("use", False), ("restore", before)] * len(PROMPTS)
    # a sampled request swaps nothing
    calls.clear()
    r = Request(0, "abc", SamplingParams(max_tokens=4, temperature=0.8))
    r.status = "queued"
    eng._process(r)
    assert not [c for c in calls if c[1] == id(m.model)] and _attn(m) == before


def test_a_failed_verify_still_gives_the_attention_back(monkeypatch):
    m = tiny_runner()
    before = _attn(m)
    eng = DraftSpecEngine(m, draft_model=tiny_runner(seed=1), verify_graph=True)

    def boom(tokens):
        raise RuntimeError("verify failed")

    monkeypatch.setattr(eng.verifier, "verify", boom)
    r = Request(0, "abc", SamplingParams(max_tokens=8, temperature=0.0))
    r.status = "queued"
    with pytest.raises(RuntimeError, match="verify failed"):
        eng._process(r)
    assert _attn(m) == before


@pytest.mark.parametrize("which", ["verify", "draft"])
def test_a_request_past_the_graphed_context_takes_the_eager_decode(which):
    from server.spec_draft import GraphedDrafter, GraphedVerifier

    m, d = tiny_runner(), tiny_runner(seed=1)
    kw = (
        {"verify_graph": GraphedVerifier(m, max_ctx=256)}
        if which == "verify"
        else {"draft_graph": GraphedDrafter(d, max_ctx=256)}
    )
    eng = DraftSpecEngine(m, draft_model=d, **kw)
    want = _serve(NaiveEngine(m), ["hello, world"], n=300)
    assert _serve(eng, ["hello, world"], n=300) == want
    assert eng.fallback == 1
    # one that fits still speculates
    assert _serve(eng, ["hello, world"], n=100) == _serve(
        NaiveEngine(m), ["hello, world"], n=100
    )
    assert eng.fallback == 1 and eng.proposed > 0


# --- the drafter's catch-up in one step (merge_catchup) ----------------------


@pytest.mark.parametrize("graphs", [False, True])
@pytest.mark.parametrize("verify", [False, True])
def test_a_merged_catchup_serves_the_naive_engines_tokens(graphs, verify, request):
    if graphs:
        request.getfixturevalue("stand_in")
    m, d = tiny_runner(), tiny_runner(seed=1)
    want = _serve(NaiveEngine(m))
    one = DraftSpecEngine(
        m, draft_model=d, draft_graph=GraphedDrafter(d), verify_graph=verify
    )
    assert _serve(one) == want
    two = DraftSpecEngine(
        m,
        draft_model=d,
        draft_graph=GraphedDrafter(d, merge_catchup=True),
        verify_graph=verify,
    )
    assert _serve(two) == want
    a, b = one.stats(), two.stats()
    # the same drafts and verdicts: only the drafter's forwards change
    for k in ("forwards", "proposed", "accepted", "committed"):
        assert a[k] == b[k], k
    assert a["draft_merged"] == 0 < b["draft_merged"]
    assert b["draft_feeds"] == a["draft_feeds"] - b["draft_merged"]
    assert b["draft_graph_steps"] == (b["draft_feeds"] if graphs else 0)


def test_two_tokens_in_one_step_are_two_steps(stand_in):
    d = tiny_runner(seed=1)
    ids = list(b"hello, world")
    g1, g2 = (
        GraphedDrafter(d, max_ctx=256),
        GraphedDrafter(d, max_ctx=256, merge_catchup=True),
    )
    for g in (g1, g2):
        g.start(ids)
    a = [int(g1._feed(t)) for t in (5, 9)][-1]
    b = int(g2._feed_two([5, 9]))
    assert a == b
    assert g2.st.true_len[0] == int(g2.st._lens_t[0]) == len(ids) + 2
    assert (g1.feeds, g2.feeds, g2.merged) == (2, 1, 1)
    # the next single step continues from both
    assert int(g1._feed(3)) == int(g2._feed(3))


def test_the_merged_drafter_records_bucket_1_fused_and_bucket_2_apart(
    stand_in, monkeypatch
):
    from server.kernels import fused_rope_attention as fra
    from server.kernels import paged_attention_triton as pat

    asked = []
    use = pat.use_triton_attention

    def spy(model, fused_rope=None):
        asked.append(fused_rope)
        return use(model, fused_rope=False)  # the fused launch needs CUDA

    monkeypatch.setattr(pat, "use_triton_attention", spy)
    monkeypatch.setattr(fra, "engine_default", lambda runner: True)
    g = GraphedDrafter(tiny_runner(seed=1), max_ctx=256, merge_catchup=True)
    # install, bucket 1, bucket 2, reinstall
    assert asked == [True, True, False, True]
    assert sorted(g.st._graphed.graphs) == [1, 2]
    asked.clear()
    GraphedDrafter(tiny_runner(seed=1), max_ctx=256)
    assert asked == [True]  # one bucket, no hook


@pytest.mark.skipif(
    not __import__("torch").cuda.is_available(), reason="needs CUDA: real graphs"
)
def test_on_cuda_the_merged_catchup_drafts_the_same_tokens():
    """The real recordings, on the session's draft model: bucket 1 with the
    fused launch, bucket 2 without; every forward replays, and the merged
    drafter proposes what the two-step one does."""
    from server.model import ModelRunner

    d = ModelRunner("Qwen/Qwen2.5-0.5B-Instruct", device="cuda")
    ids = d.tokenizer.encode("def fibonacci(n):\n    if n < 2:")
    g1 = GraphedDrafter(d, max_ctx=512)
    g2 = GraphedDrafter(d, max_ctx=512, merge_catchup=True)
    outs = []
    for g in (g1, g2):
        g.acquire()
        outs.append(_script(g, ids, ROUNDS))
        g.release()
    assert outs[0] == outs[1]
    assert g2.merged > 0 and g2.feeds == g1.feeds - g2.merged
    assert g1.graph_steps == g1.feeds and g2.graph_steps == g2.feeds


@pytest.mark.parametrize("compile_", [False, True])
@pytest.mark.parametrize("merge", [False, True])
def test_the_engine_flags_reach_the_states_it_builds(monkeypatch, compile_, merge):
    """graph_compile and merge_catchup go to the drafter and verifier the
    engine builds; both are off unless asked for."""
    import server.spec_draft as sd

    seen = {}

    class _Drafter:
        def __init__(self, model, **k):
            seen["drafter"] = k

    class _Verifier:
        def __init__(self, model, **k):
            seen["verifier"] = k

        def release(self):
            pass

    monkeypatch.setattr(sd, "GraphedDrafter", _Drafter)
    monkeypatch.setattr(sd, "GraphedVerifier", _Verifier)
    m = tiny_runner(seed=0)
    kw = {"graph_compile": True} if compile_ else {}
    kw |= {"merge_catchup": True} if merge else {}
    DraftSpecEngine(
        m, draft_model=m, draft_graph=True, verify_graph=True, max_k=5, **kw
    )
    assert seen["drafter"] == {"compile": compile_, "merge_catchup": merge}
    assert seen["verifier"] == {"max_k": 5, "compile": compile_}


def test_the_engine_flags_leave_a_state_passed_in_alone(stand_in):
    m, d = tiny_runner(seed=0), tiny_runner(seed=1)
    gd = GraphedDrafter(d)
    eng = DraftSpecEngine(
        m, draft_model=d, draft_graph=gd, graph_compile=True, merge_catchup=True
    )
    assert eng.graphed is gd and gd.merge is False
