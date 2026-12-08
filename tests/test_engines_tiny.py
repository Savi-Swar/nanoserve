"""The scheduler and the real service, in CI, on a tiny random Qwen2.

Same oracle as tests/test_equivalence.py (every batched/paged/speculative
path decodes token-for-token like naive greedy), plus the service behaviour
the README claims: atomic admission and 503 shedding under a burst, stop
strings, streaming, cancel mid-stream returning every KV block, rejection
of a request that can never fit, timeout eviction, and drain. Real engines,
real HF forward, real paged KV store; only the weights are random and
small (tests/tiny.py).
"""

from __future__ import annotations

import threading
import time

import pytest

from server.model import sample
from server.request import Request, SamplingParams
from tests.tiny import EOS, tiny_runner

PROMPTS = ["hello world", "abc", "The quick brown fox jumps", "x"]
N = 24


@pytest.fixture(autouse=True)
def _every_prefix_hit_counts(monkeypatch):
    # these prompts are short, so their hits reuse fewer tokens than the
    # served threshold (server/paged_exec.PREFIX_MIN_TOKENS); take every hit
    monkeypatch.setattr("server.paged_exec.PREFIX_MIN_TOKENS", 0)


def _sp(n=N, **kw):
    return SamplingParams(max_tokens=n, temperature=0.0, ignore_eos=True, **kw)


def _reqs(prompts=PROMPTS, n=N):
    return [Request(i, p, _sp(n)) for i, p in enumerate(prompts)]


@pytest.fixture(scope="module")
def m():
    return tiny_runner()


@pytest.fixture(scope="module")
def ref(m):
    out = []
    for p in PROMPTS:
        logits, kv, cur = m.prefill(m.encode(p))
        toks = [sample(logits, _sp())]
        while len(toks) < N:
            logits, kv, cur = m.decode(toks[-1], kv, cur)
            toks.append(sample(logits, _sp()))
        out.append(toks)
    assert len({t for o in out for t in o}) > 20  # outputs actually vary
    return out


def _drain(st):
    while st.any_active:
        st.step()


# --------------------------------------------------------------------------
# equivalence: the oracle, on every state the engines are built from
# --------------------------------------------------------------------------
def test_naive_engine_matches_reference(m, ref):
    from server.engine import NaiveEngine

    eng = NaiveEngine(m)
    for r, want in zip(_reqs(), ref):
        eng._process(r)
        assert r.output_tokens == want


def test_contiguous_batch_and_midstream_admission(m, ref):
    from server.batched import BatchState

    st = BatchState(m)
    reqs = _reqs()
    st.add(reqs[:2])
    for _ in range(5):
        st.step()
    st.add(reqs[2:])
    _drain(st)
    assert [r.output_tokens for r in reqs] == ref


@pytest.mark.parametrize("block_size", [4, 16])
def test_paged_state_across_block_boundaries(m, ref, block_size):
    from server.paged_exec import PagedBatchState

    st = PagedBatchState(m, num_blocks=128, block_size=block_size)
    reqs = _reqs()
    st.add(reqs[:3])
    for _ in range(3):
        st.step()
    st.add(reqs[3:])
    _drain(st)
    assert [r.output_tokens for r in reqs] == ref
    st.evict(list(range(st.size)))
    assert st.alloc.num_free == 128


def test_prefix_cache_hits_stay_exact(m):
    from server.paged_exec import PagedBatchState

    system = "You are a terse assistant. " * 3
    prompts = [system + "hi", system + "bye", system + "hi"]
    want = []
    for p in prompts:
        logits, kv, cur = m.prefill(m.encode(p))
        toks = [sample(logits, _sp(12))]
        while len(toks) < 12:
            logits, kv, cur = m.decode(toks[-1], kv, cur)
            toks.append(sample(logits, _sp(12)))
        want.append(toks)
    st = PagedBatchState(m, num_blocks=128, block_size=4, prefix_cache=True)
    for i, p in enumerate(prompts):  # one at a time so later ones hit
        r = Request(i, p, _sp(12))
        st.add([r])
        _drain(st)
        assert r.output_tokens == want[i]
        if i:
            assert r.cached_tokens > 0
        st.evict([0])


def test_prefix_hits_of_different_lengths_share_one_forward(m):
    """Several hits admitted together run as one batch: pasts of different
    cached lengths left-padded, suffixes of different lengths left-padded.
    Each row decodes exactly its naive greedy output, each writes its
    suffix after its own cached blocks, and every block comes back."""
    from server.paged_exec import PagedBatchState

    long_pre = "You are a terse assistant who answers in one line. " * 2
    short_pre = "Be brief. " * 2
    seeds = [long_pre + "seed", short_pre + "seed"]
    prompts = [
        long_pre + "hi",
        short_pre + "what is a hash map, in one line?",
        long_pre + "the quick brown fox jumps over",
        "no shared prefix here",
    ]

    def naive(p, n=12):
        logits, kv, cur = m.prefill(m.encode(p))
        toks = [sample(logits, _sp(n))]
        while len(toks) < n:
            logits, kv, cur = m.decode(toks[-1], kv, cur)
            toks.append(sample(logits, _sp(n)))
        return toks

    st = PagedBatchState(m, num_blocks=256, block_size=4, prefix_cache=True)
    st.add([Request(i, p, _sp(1)) for i, p in enumerate(seeds)])
    _drain(st)
    st.evict(list(range(st.size)))
    reqs = [Request(10 + i, p, _sp(12)) for i, p in enumerate(prompts)]
    calls = []
    orig = st._add_prefix
    st._add_prefix = lambda hits: (calls.append(len(hits)), orig(hits))[1]
    st.add(reqs)
    _drain(st)
    assert calls == [3]  # the three hits in one forward, the miss apart
    cached = [r.cached_tokens for r in reqs]
    assert cached[0] > 0 and cached[1] > 0 and cached[2] > 0
    assert len({cached[0], cached[1]}) == 2  # different past lengths
    for r, p in zip(reqs, prompts):
        assert r.output_tokens == naive(p)
    st.evict(list(range(st.size)))
    assert st.alloc.num_free == 256


@pytest.mark.parametrize("together", [False, True])
def test_batched_hits_pin_their_blocks_in_a_full_pool(m, together):
    """With the free list empty, a hit's fresh blocks come from evicting the
    least recently used cached blocks. Two hits admitted together must not
    let the first one's allocation evict a block the second one matched
    (it would then share a block holding the first one's suffix KV).
    Seeded so the second hit's preamble is the oldest in the LRU."""
    from server.paged_exec import PagedBatchState

    a = "You are a terse assistant who answers in one line. " * 2
    b = "Be brief and polite when you reply to people. " * 2
    c = "Answer with a single word only, nothing else please. " * 2

    def naive(p, n=8):
        logits, kv, cur = m.prefill(m.encode(p))
        toks = [sample(logits, _sp(n))]
        while len(toks) < n:
            logits, kv, cur = m.decode(toks[-1], kv, cur)
            toks.append(sample(logits, _sp(n)))
        return toks

    st = PagedBatchState(m, num_blocks=256, block_size=4, prefix_cache=True)
    for i, pre in enumerate([b, a, c]):  # LRU order: b, a, c
        st.add([Request(i, pre + "seed", _sp(1))])
        _drain(st)
        st.evict(list(range(st.size)))
    al = st.alloc
    al.add_seq(9999, len(al.free) * 4)  # drain the free list
    assert not al.free
    prompts = [a + "hi there my friend", b + "what is a hash map"]
    reqs = [Request(10 + i, p, _sp(8)) for i, p in enumerate(prompts)]
    if together:
        st.add(reqs)
    else:
        for r in reqs:
            st.add([r])
    _drain(st)
    assert al.evictions > 0  # the pool really was tight
    for r, p in zip(reqs, prompts):
        assert r.output_tokens == naive(p), p
    st.evict(list(range(st.size)))
    al.free_seq(9999)
    assert al.num_free == 256


def test_speculative_states_match_reference(m, ref):
    from server.spec_batched import SpecPagedState
    from server.spec_draft import DraftSpecEngine

    st = SpecPagedState(m, num_blocks=256, block_size=8, ngram=2, draft=4)
    reqs = _reqs()
    st.add(reqs)
    _drain(st)
    assert [r.output_tokens for r in reqs] == ref
    eng = DraftSpecEngine(m, draft_model=m, max_k=4)
    for r, want in zip(_reqs(), ref):
        r.status = "queued"
        eng._process(r)
        assert r.output_tokens == want


# --------------------------------------------------------------------------
# the real InferenceService on the paged engine
# --------------------------------------------------------------------------
@pytest.fixture
def svc(m):
    from server.service import InferenceService

    s = InferenceService(m, engine="paged", max_batch=4, max_queue=6, num_blocks=64)
    yield s
    s.stop()


def test_info_reports_the_effective_device_and_dtype(svc, m):
    import http.client
    import json
    import threading
    from http.server import ThreadingHTTPServer

    from server.service import make_handler

    info = svc.info()
    assert info["engine"] == "paged" and info["tp"] == 1
    assert info["dtype"] == str(m.dtype) == info["weights_dtype"]
    assert info["device"] == str(m.device)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(svc))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        c = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=5)
        c.request("GET", "/info")
        r = c.getresponse()
        assert r.status == 200 and json.loads(r.read()) == info
        # bench.compare records exactly this per cell
        from bench.compare import Server, ServerSpec

        srv = Server(ServerSpec("nanoserve/x", [], httpd.server_address[1]), "")
        assert srv.fetch_info() == info
    finally:
        httpd.shutdown()


def test_generate_and_stream_match_reference(svc, m, ref):
    out = svc.generate(PROMPTS[0], max_tokens=N, ignore_eos=True)
    assert out["status"] == "done" and out["tokens"] == N
    assert out["text"] == m.decode_text(ref[0])
    rid, st = svc.begin_stream(PROMPTS[2], max_tokens=N, ignore_eos=True)
    assert "".join(svc.stream_tokens(rid, st)) == m.decode_text(ref[2])
    assert svc.engine.state.alloc.num_free == 64


@pytest.mark.parametrize(
    "engine", ["paged_fused", "paged_fused_graph", "paged_fused_graph_compiled"]
)
def test_service_serves_the_fused_engines(m, ref, engine):
    """serve.py exposes the fused and graphed engines (the T4 comparison
    runs them). Off CUDA they take the gather fallback, so the output must
    still equal naive greedy and every block must come back."""
    from server.service import InferenceService

    s = InferenceService(m, engine=engine, max_batch=4, num_blocks=64)
    try:
        outs = [s.generate(p, max_tokens=N, ignore_eos=True) for p in PROMPTS[:2]]
        assert [o["text"] for o in outs] == [m.decode_text(r) for r in ref[:2]]
        assert s.engine.state.alloc.num_free == 64
    finally:
        s.stop()


def test_stop_string_cuts_and_reports_stop(svc, m, ref):
    full = m.decode_text(ref[2])
    stop = full[8:10]
    out = svc.generate(PROMPTS[2], max_tokens=N, ignore_eos=True, stop=[stop])
    assert out["finish_reason"] == "stop"
    assert out["text"] == full[: full.index(stop)]


def test_burst_is_admitted_atomically_and_the_rest_shed(m):
    """20 concurrent requests against max_queue=6 while the engine is held:
    exactly 6 are admitted and 14 get a 503 (None), then all 6 complete."""
    from server.service import InferenceService

    gate = threading.Event()
    real = m.model.forward

    def held(*a, **k):
        gate.wait(10)
        return real(*a, **k)

    m.model.forward = held
    s = InferenceService(m, engine="paged", max_batch=4, max_queue=6, num_blocks=64)
    try:
        results = [None] * 20
        start = threading.Barrier(20)

        def call(i):
            start.wait()
            results[i] = s.generate("burst", max_tokens=4, ignore_eos=True)

        threads = [threading.Thread(target=call, args=(i,)) for i in range(20)]
        for t in threads:
            t.start()
        t0 = time.perf_counter()
        while sum(r is not None for r in results) + s.queue_depth() < 20:
            if time.perf_counter() - t0 > 5:
                break
            shed = s.metrics.shed
            if shed == 14:
                break
            time.sleep(0.01)
        assert s.metrics.shed == 14 and s.queue_depth() == 6
        gate.set()
        for t in threads:
            t.join(10)
        served = [r for r in results if r is not None]
        assert len(served) == 6 and all(r["status"] == "done" for r in served)
        assert s.queue_depth() == 0 and s.metrics.accepted == 6
        assert "nanoserve_requests_shed_total 14" in s.prometheus()
    finally:
        gate.set()
        m.model.forward = real
        s.stop()


def test_cancel_mid_stream_returns_every_block(svc):
    rid, st = svc.begin_stream("a long one", max_tokens=200, ignore_eos=True)
    it = svc.stream_tokens(rid, st)
    for _ in range(3):
        next(it)
    svc.cancel(rid)
    rest = list(it)
    assert len(rest) < 200
    t0 = time.perf_counter()
    while svc.queue_depth() and time.perf_counter() - t0 < 5:
        time.sleep(0.01)
    assert svc.queue_depth() == 0
    assert svc.engine.state.alloc.num_free == 64
    assert svc.metrics.cancelled == 1


def test_request_that_can_never_fit_is_rejected_not_wedged(svc):
    out = svc.generate("big", max_tokens=64 * 16, ignore_eos=True)  # > whole pool
    assert out["status"] == "rejected"
    ok = svc.generate("small", max_tokens=4, ignore_eos=True)  # engine still alive
    assert ok["status"] == "done"


def test_timeout_evicts_and_frees_blocks(m):
    from server.service import InferenceService

    s = InferenceService(
        m, engine="paged", max_batch=2, num_blocks=64, request_timeout=0.05
    )
    try:
        out = s.generate("slow", max_tokens=400, ignore_eos=True)
        assert out["status"] == "timeout" and out["tokens"] < 400
        assert s.engine.state.alloc.num_free == 64 and s.metrics.timed_out == 1
    finally:
        s.stop()


def test_drain_finishes_in_flight_work_and_refuses_new(svc):
    results = []
    t = threading.Thread(
        target=lambda: results.append(svc.generate("drain me", max_tokens=16))
    )
    t.start()
    time.sleep(0.05)
    assert svc.drain(timeout=10) is True
    t.join(10)
    assert results and results[0]["status"] == "done"
    assert svc.generate("late", max_tokens=4) is None  # draining: shed


def test_eos_ends_a_request_when_not_ignored(m):
    from server.engine import NaiveEngine

    real = m.model.forward

    def eos_after_3(*a, **k):
        out = real(*a, **k)
        out.logits[..., EOS] = 1e9 if eos_after_3.calls >= 3 else -1e9
        eos_after_3.calls += 1
        return out

    eos_after_3.calls = 0
    m.model.forward = eos_after_3
    try:
        r = Request(0, "stop soon", SamplingParams(max_tokens=50, temperature=0.0))
        NaiveEngine(m)._process(r)
        assert r.output_tokens[-1] == EOS and len(r.output_tokens) == 4
    finally:
        m.model.forward = real


def test_stream_never_emits_a_split_character_placeholder(m):
    """Bytes of one character arriving in different tokens: the stream holds
    the partial character back, so the concatenated stream equals the final
    text exactly (no U+FFFD that the final text does not have)."""
    from server.service import InferenceService

    real = m.model.forward
    script = [0xE4, 0xB8, 0xAD, ord("!"), 0xF0, 0x9F, 0x98, 0x80]  # 中 ! 😀

    def scripted(*a, **k):
        out = real(*a, **k)
        out.logits[..., :] = -1e9
        out.logits[..., script[scripted.n % len(script)]] = 1e9
        scripted.n += 1  # one row: prefill, then one call per decode step
        return out

    scripted.n = 0
    m.model.forward = scripted
    s = InferenceService(m, engine="paged", max_batch=1, num_blocks=16)
    try:
        rid, st = s.begin_stream("go", max_tokens=8, ignore_eos=True)
        pieces = list(s.stream_tokens(rid, st))
    finally:
        m.model.forward = real
        s.stop()
    assert "".join(pieces) == "中!😀"
    assert all("\ufffd" not in p for p in pieces)


@pytest.mark.parametrize("prefix_cache", [False, True])
@pytest.mark.parametrize("overlap", [False, True])
def test_overlapped_steps_stay_exact_through_churn(m, overlap, prefix_cache):
    """Overlap issues step N+1 before step N's tokens are read. Under churn
    (more requests than batch slots, staggered max_tokens so rows finish
    while a step is in flight, arrivals mid-decode) every request must get
    exactly its solo greedy output, every token must reach on_token once and
    in order, and every block must come back. With the prefix cache the
    prompts share a preamble, so later requests prefill only their suffix
    from blocks earlier ones (and their replies) left in the pool."""
    from server.engine import FusedPagedEngine

    lens = [5, 17, 9, 24, 3, 12, 20, 7]
    pre = "A shared preamble for every request. " if prefix_cache else ""
    prompts = [
        pre + PROMPTS[i % len(PROMPTS)] + "!" * (i // len(PROMPTS))
        for i in range(len(lens))
    ]

    def solo(p, n):
        logits, kv, cur = m.prefill(m.encode(p))
        toks = [sample(logits, _sp(n))]
        while len(toks) < n:
            logits, kv, cur = m.decode(toks[-1], kv, cur)
            toks.append(sample(logits, _sp(n)))
        return toks

    want = [solo(p, n) for p, n in zip(prompts, lens)]
    seen: dict[int, list[int]] = {}
    done = threading.Event()
    finished = []

    def on_finish(r):
        finished.append(r)
        if len(finished) == len(lens):
            done.set()

    eng = FusedPagedEngine(
        m,
        on_finish=on_finish,
        on_token=lambda r, t: seen.setdefault(r.id, []).append(t),
        max_batch=3,
        num_blocks=64,
        block_size=4,
        overlap=overlap,
        prefix_cache=prefix_cache,
    )
    eng.start()
    try:
        reqs = [Request(i, p, _sp(n)) for i, (p, n) in enumerate(zip(prompts, lens))]
        for i, r in enumerate(reqs):
            eng.submit(r)
            if i % 3 == 2:
                time.sleep(0.01)  # some arrive mid-decode
        assert done.wait(60)
    finally:
        eng.stop()
    for r, w in zip(reqs, want):
        assert r.status == "done"
        assert r.output_tokens == w, r.id
        assert seen[r.id] == w, r.id
    assert eng.state.alloc.num_free == 64
    if prefix_cache:
        assert eng.state.alloc.hits > 0
        assert sum(r.cached_tokens > 0 for r in reqs) > 0


def test_overlapped_evict_indexes_only_known_tokens(m):
    """With overlap, a finished row can be evicted after one more step wrote
    its last token's KV, so true_len is one past the non-overlapped count.
    The prefix index must cover exactly the positions with a known token
    and written KV, and a later request that shares them must hit and stay
    exact."""
    from server.paged_exec import PagedBatchState

    st = PagedBatchState(m, num_blocks=64, block_size=4, prefix_cache=True)
    r = Request(0, "hello world, a longer prompt", _sp(9))
    st.add([r])
    _drain(st)
    ids = list(st.ids[0])
    assert st.true_len[0] == len(ids) + 9 - 1
    st.true_len[0] += 1  # as if an overlapped step wrote the last token's KV
    toks = ids + r.output_tokens
    st.evict([0])
    bs = 4
    assert len(st.alloc.match(toks + [0])) == len(toks) // bs
    # never more than the known tokens, even if true_len ran further
    st2 = PagedBatchState(m, num_blocks=64, block_size=4, prefix_cache=True)
    r2 = Request(1, "hello world, a longer prompt", _sp(9))
    st2.add([r2])
    _drain(st2)
    st2.true_len[0] += 5
    st2.evict([0])
    assert len(st2.alloc.match(toks + [0] * 8)) == len(toks) // bs


@pytest.mark.parametrize("engine", ["paged_fused", "paged_fused_graph"])
def test_service_runs_the_prefix_cache_on_the_fused_engines(m, engine):
    """--prefix-cache reaches the fused and graphed engines; a repeated
    preamble hits and the text equals the uncached service's."""
    from server.service import InferenceService

    pre = "You are a terse assistant. " * 3
    prompts = [pre + "hi", pre + "bye", pre + "hi"]
    outs = {}
    for pc in (False, True):
        s = InferenceService(
            m, engine=engine, max_batch=4, num_blocks=64, prefix_cache=pc
        )
        try:
            outs[pc] = [
                s.generate(p, max_tokens=12, ignore_eos=True)["text"] for p in prompts
            ]
            if pc:
                assert s.engine.state.alloc.hits >= 2
        finally:
            s.stop()
    assert outs[True] == outs[False]


def test_short_hits_are_prefilled_with_the_batch(m):
    """A hit that reuses fewer than prefix_min_tokens is not worth a serial
    batch-1 forward: it is prefilled with the batch, uncached, and stays
    exact; admission does not count it as shared either."""
    from server.paged_exec import PagedBatchState

    pre = "You are a terse assistant. " * 3
    st = PagedBatchState(
        m, num_blocks=128, block_size=4, prefix_cache=True, prefix_min_tokens=10_000
    )
    for i, p in enumerate([pre + "hi", pre + "bye"]):
        r = Request(i, p, _sp(8))
        assert st.alloc.match(r.input_ids(m)) if i else True  # a match exists
        assert st._hit(r.input_ids(m)) == []
        st.add([r])
        _drain(st)
        assert r.cached_tokens == 0
        st.evict([0])
    assert st.alloc.hits == 0


def test_prefix_cache_is_refused_where_it_would_be_ignored(m):
    from server.service import InferenceService

    with pytest.raises(ValueError, match="prefix_cache is not supported"):
        InferenceService(m, engine="spec_cont", max_batch=2, prefix_cache=True)


def test_info_has_no_verify_attention_for_plain_engines(svc):
    assert svc.info()["verify_attn"] is None
