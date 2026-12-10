"""NANOSERVE_PREFILL_FIRST (server/engine.py): a burst whose first request
arrives alone is admitted in two prefills with no decode step between them,
a row that has started decoding never loses a step, the skips stop when the
batch is full, and the rule is on unless turned off."""

from __future__ import annotations

import os
import subprocess
import sys
import threading

import pytest

from server.engine import PagedContinuousEngine
from server.request import Request, SamplingParams
from tests.tiny import tiny_runner

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _req(i: int, n: int = 6) -> Request:
    return Request(
        i, f"hello {i}", SamplingParams(max_tokens=n, temperature=0.0, ignore_eos=True)
    )


class Traced:
    """A paged engine whose state records admissions and decode steps in
    order. on_add[k] / on_step[k]: requests to submit while the k-th add or
    step runs, i.e. requests that arrive during that prefill or step."""

    def __init__(
        self,
        prefill_first: bool,
        max_batch: int = 8,
        on_add=None,
        on_step=None,
        num_blocks: int = 256,
    ):
        self.done: list[Request] = []
        self.all_done = threading.Event()
        self.expect = 0
        self.eng = PagedContinuousEngine(
            tiny_runner(),
            on_finish=self._fin,
            max_batch=max_batch,
            num_blocks=num_blocks,
        )
        self.eng.prefill_first = prefill_first
        self.log: list[tuple] = []
        st = self.eng.state
        add, step = st.add, st.step
        on_add, on_step = on_add or {}, on_step or {}

        def add_w(reqs):
            k = sum(1 for e in self.log if e[0] == "add")
            self.log.append(("add", [r.id for r in reqs]))
            out = add(reqs)
            for r in on_add.get(k, []):
                self.submit(r)
            return out

        def step_w():
            k = sum(1 for e in self.log if e[0] == "step")
            self.log.append(("step", st.size))
            out = step()
            for r in on_step.get(k, []):
                self.submit(r)
            return out

        st.add, st.step = add_w, step_w

    def _fin(self, r):
        self.done.append(r)
        if len(self.done) == self.expect:
            self.all_done.set()

    def submit(self, r: Request):
        self.expect += 1
        self.eng.submit(r)

    def run(self, first: list[Request], timeout: float = 60) -> list[tuple]:
        self.eng.start()
        for r in first:
            self.submit(r)
        assert self.all_done.wait(timeout), "the engine stopped making progress"
        self.eng.stop()
        return self.log


def test_burst_is_admitted_without_a_step_between_the_prefills():
    t = Traced(True, on_add={0: [_req(1), _req(2), _req(3)]})
    log = t.run([_req(0)])
    assert log[:3] == [("add", [0]), ("add", [1, 2, 3]), ("step", 4)]
    assert all(r.status == "done" and r.num_output == 6 for r in t.done)


def test_off_the_lone_request_takes_a_step_first():
    t = Traced(False, on_add={0: [_req(1), _req(2), _req(3)]})
    log = t.run([_req(0)])
    assert log[:3] == [("add", [0]), ("step", 1), ("add", [1, 2, 3])]


def test_a_row_that_has_decoded_keeps_its_steps():
    # row 0 decodes twice, then request 1 arrives; request 2 arrives during
    # request 1's prefill. Row 0 has decoded, so the step comes before 2.
    t = Traced(True, on_step={1: [_req(1)]}, on_add={1: [_req(2)]})
    log = t.run([_req(0)])
    i = log.index(("add", [1]))
    assert log[i + 1] == ("step", 2)
    assert ("add", [2]) in log[i + 2 :]


def test_the_skips_stop_when_the_batch_is_full():
    # every prefill brings one more arrival: at most max_batch admissions
    # run before the first step, and that step holds the full batch
    on_add = {k: [_req(k + 1)] for k in range(12)}
    t = Traced(True, max_batch=4, on_add=on_add)
    log = t.run([_req(0)])
    first = next(i for i, e in enumerate(log) if e[0] == "step")
    assert [e[0] for e in log[:first]] == ["add"] * 4
    assert log[first] == ("step", 4)
    assert len(t.done) == 13


def test_tokens_match_with_and_without_the_rule():
    outs = {}
    for flag in (False, True):
        t = Traced(flag, on_add={0: [_req(1), _req(2), _req(3)]})
        t.run([_req(0)])
        outs[flag] = {r.id: list(r.output_tokens) for r in t.done}
    assert outs[True] == outs[False]


@pytest.mark.parametrize(
    "value,expect", [(None, "True"), ("0", "False"), ("1", "True")]
)
def test_flag_is_on_unless_turned_off(value, expect):
    # on by default since docs/l4_packed.md#result
    env = {k: v for k, v in os.environ.items() if k != "NANOSERVE_PREFILL_FIRST"}
    if value is not None:
        env["NANOSERVE_PREFILL_FIRST"] = value
    out = subprocess.run(
        [sys.executable, "-c", "import server.engine as e; print(e.PREFILL_FIRST)"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip() == expect


def test_a_row_that_decoded_once_keeps_its_steps():
    # row 0 has decoded exactly once (two tokens) when request 1 arrives;
    # request 2 arrives during request 1's prefill: the step comes first
    t = Traced(True, on_step={0: [_req(1)]}, on_add={1: [_req(2)]})
    log = t.run([_req(0)])
    i = log.index(("add", [1]))
    assert log[i + 1] == ("step", 2)


def test_a_full_pool_does_not_spin():
    # two rows fit in the pool and the batch has room for four. A burst of
    # eleven arrives during the first prefill: the queue stays non-empty and
    # every row holds one token while nothing more fits. A pass that admits
    # nothing must step (and free blocks), not go back to admission.
    on_add = {0: [_req(k) for k in range(1, 11)]}
    t = Traced(True, max_batch=4, on_add=on_add, num_blocks=2)
    log = t.run([_req(0)], timeout=30)
    assert len(t.done) == 11 and all(r.num_output == 6 for r in t.done)
    assert max(n for k, n in log if k == "step") <= 2
