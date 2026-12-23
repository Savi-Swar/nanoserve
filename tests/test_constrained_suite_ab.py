"""bench/constrained_suite.py's --concurrency and --ab-rounds, on CPU: the
tiny model through the real service, and a stand-in service for timing."""

from __future__ import annotations

import json
import threading
import time

import pytest

from bench import constrained_suite as cs
from server.service import InferenceService
from tests.tiny import tiny_runner


@pytest.fixture(scope="module")
def svc():
    s = InferenceService(tiny_runner(), engine="paged", max_batch=4, num_blocks=128)
    yield s
    s.stop()


def test_concurrent_requests_decode_what_one_at_a_time_does(svc):
    cases = cs.make_cases(12, 3)
    one = cs.run_suite(svc, cases, 40, concurrency=1)
    four = cs.run_suite(svc, cases, 40, concurrency=4)
    assert [r["id"] for r in four["per_case"]] == [c["id"] for c in cases]
    assert [r["tokens"] for r in four["per_case"]] == [
        r["tokens"] for r in one["per_case"]
    ]
    # the same cases fail in both (on the byte-level tiny model a 40-token
    # cap can be too small to close a document from the start)
    assert [v["id"] for v in four["violations"]] == [v["id"] for v in one["violations"]]
    assert not four["errors"]
    assert four["completion_tokens"] == one["completion_tokens"] > 0


def test_ab_arms_decode_the_same_tokens_per_case(svc):
    cases = cs.make_cases(8, 1)
    res = cs.run_suite(svc, cases, 40, concurrency=4)
    lengths = {r["id"]: max(1, r["tokens"]) for r in res["per_case"]}
    ab = cs.ab_rounds(svc, cases, lengths, rounds=2, k=4, concurrency=4, max_tokens=40)
    assert ab["tokens_equal"]
    assert [x["first"] for x in ab["rounds"]] == ["constrained", "plain"]
    assert [x["cases"] for x in ab["rounds"]] == [[0, 1, 2, 3], [4, 5, 6, 7]]
    for x in ab["rounds"]:
        assert x["constrained"]["tokens"] == sum(lengths[i] for i in x["cases"])


class Stub:
    """A service whose constrained requests take twice the time per token,
    on a clock the test owns; it records how many requests overlap. With
    natural[prompt] set, a constrained request decodes that many tokens
    unless its budget (max_tokens) leaves fewer than 2 to spare, when the
    budget closes the document early, as TokenConstraint's does."""

    def __init__(self, clock, natural=None, factor=None):
        self.clock, self.live, self.peak = clock, 0, 0
        self.natural = natural or {}
        self.factor = factor or (lambda prompt: 2.0)
        self.calls, self.budgets = [], []
        self.lock = threading.Lock()

    def generate(self, prompt, max_tokens=64, schema=None, ignore_eos=False):
        with self.lock:
            self.live += 1
            self.peak = max(self.peak, self.live)
            self.calls.append("c" if schema is not None else "p")
            n = max_tokens
            if schema is not None:
                self.budgets.append(max_tokens)
                if prompt in self.natural:
                    n = self.natural[prompt]
                    if max_tokens < n + 2:
                        n = max(1, max_tokens - 2)
            self.clock[0] += n * (self.factor(prompt) if schema is not None else 1.0)
        time.sleep(0.01)
        with self.lock:
            self.live -= 1
        return {"status": "done", "text": "{}", "tokens": n}


@pytest.fixture
def clock(monkeypatch):
    t = [0.0]
    monkeypatch.setattr(cs.time, "perf_counter", lambda: t[0])
    return t


def test_the_ratio_is_plain_over_constrained_wall_time_per_order(clock):
    lengths = {i: 10 + i for i in range(12)}
    st = Stub(clock, {str(i): n for i, n in lengths.items()})
    cases = [
        {"id": i, "prompt": str(i), "schema": {"type": "object"}} for i in range(12)
    ]
    ab = cs.ab_rounds(st, cases, lengths, rounds=4, k=3, concurrency=3, max_tokens=160)
    assert [x["ratio"] for x in ab["rounds"]] == [0.5] * 4
    assert ab["ratio_mean"] == 0.5
    assert ab["ratio_by_first"] == {"constrained": 0.5, "plain": 0.5}
    assert [x["first"] for x in ab["rounds"]] == ["constrained", "plain"] * 2
    # each round runs its first arm's requests before the second arm's
    assert st.calls[:6] == ["c"] * 3 + ["p"] * 3
    assert st.calls[6:12] == ["p"] * 3 + ["c"] * 3
    assert ab["tokens_equal"]


def test_the_constrained_arm_keeps_the_suites_budget(clock):
    # The T4 session at 826cb04 gave the constrained arm max_tokens equal to
    # the case's own length; the budget then closed documents early and the
    # arms decoded different token counts (results/constrained_t4).
    lengths = {i: 20 + i for i in range(8)}
    st = Stub(clock, {str(i): n for i, n in lengths.items()})
    cases = [
        {"id": i, "prompt": str(i), "schema": {"type": "object"}} for i in range(8)
    ]
    ab = cs.ab_rounds(st, cases, lengths, rounds=2, k=4, concurrency=2, max_tokens=160)
    assert st.budgets == [160] * 8
    assert ab["tokens_equal"]
    for x in ab["rounds"]:
        assert x["constrained"]["tokens"] == sum(lengths[i] for i in x["cases"])


def test_a_budget_under_the_natural_length_reads_as_unequal(clock):
    # what the T4 session hit: the constrained arm comes out shorter
    lengths = {i: 20 + i for i in range(4)}
    st = Stub(clock, {str(i): n for i, n in lengths.items()})
    cases = [
        {"id": i, "prompt": str(i), "schema": {"type": "object"}} for i in range(4)
    ]
    ab = cs.ab_rounds(st, cases, lengths, rounds=2, k=2, concurrency=1, max_tokens=10)
    for x in ab["rounds"]:
        assert x["constrained"]["tokens"] < x["plain"]["tokens"]
    assert ab["tokens_equal"] is False


def test_the_ratio_by_first_arm_keeps_the_orders_apart(clock):
    # one case per round; odd cases (plain-first rounds) cost 4x per
    # constrained token, even cases (constrained-first rounds) 2x
    lengths = {i: 10 for i in range(4)}
    st = Stub(
        clock,
        {str(i): 10 for i in range(4)},
        factor=lambda prompt: 4.0 if int(prompt) % 2 else 2.0,
    )
    cases = [
        {"id": i, "prompt": str(i), "schema": {"type": "object"}} for i in range(4)
    ]
    ab = cs.ab_rounds(st, cases, lengths, rounds=4, k=1, concurrency=1, max_tokens=160)
    assert [x["ratio"] for x in ab["rounds"]] == [0.5, 0.25, 0.5, 0.25]
    assert ab["ratio_by_first"] == {"constrained": 0.5, "plain": 0.25}
    assert ab["ratio_mean"] == 0.375


def test_concurrency_overlaps_that_many_requests(clock):
    st = Stub(clock)
    cases = [{"id": i, "prompt": "p", "schema": {"type": "object"}} for i in range(16)]
    cs.run_suite(st, cases, 8, concurrency=8)
    assert st.peak == 8
    st.peak = 0
    cs.run_suite(st, cases, 8, concurrency=1)
    assert st.peak == 1


def test_rounds_wrap_around_the_cases(clock):
    st = Stub(clock)
    cases = [{"id": i, "prompt": "p", "schema": {"type": "object"}} for i in range(5)]
    lengths = {i: 4 for i in range(5)}
    ab = cs.ab_rounds(st, cases, lengths, rounds=3, k=2, concurrency=1, max_tokens=4)
    assert [x["cases"] for x in ab["rounds"]] == [[0, 1], [2, 3], [4]]


def test_main_writes_the_ab_block(monkeypatch, tmp_path):
    import server.model

    m = tiny_runner()
    monkeypatch.setattr(server.model, "ModelRunner", lambda *a, **k: m)
    monkeypatch.setattr(m, "warmup", lambda: None, raising=False)
    out = tmp_path / "s.json"
    argv = [
        "--cases", "8", "--max-tokens", "40", "--baseline", "0",
        "--concurrency", "4", "--max-batch", "4",
        "--ab-rounds", "2", "--ab-cases", "4", "--out", str(out),
    ]  # fmt: skip
    assert cs.main(argv) == 0
    d = json.loads(out.read_text())
    assert d["args"]["concurrency"] == 4 and d["args"]["ab_rounds"] == 2
    assert d["summary"]["violations"] == 0 and d["summary"]["cases"] == 8
    assert len(d["ab"]["rounds"]) == 2 and d["ab"]["tokens_equal"]
    assert set(d["ab"]["ratio_by_first"]) == {"constrained", "plain"}
    assert all("tokens" in r for r in d["per_case"])
