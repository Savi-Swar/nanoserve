"""NANOSERVE_SKIP_IDLE_STEP (server/engine.py): with overlapped decode, a
batch whose rows all reach their length limit at step N issues no step N+1.
Same tokens, one launch fewer per such batch, every step still issued when
only some rows end, and on unless turned off."""

from __future__ import annotations

import os
import subprocess
import sys
import threading

import pytest

from server.engine import FusedPagedEngine
from server.request import Request, SamplingParams
from tests.tiny import tiny_runner

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _run(skip: bool, lens: list[int]):
    """One batch of len(lens) requests with these max_tokens, all queued
    before the engine starts so they are admitted together."""
    done, ev = [], threading.Event()

    def fin(r):
        done.append(r)
        if len(done) == len(lens):
            ev.set()

    eng = FusedPagedEngine(tiny_runner(), on_finish=fin, max_batch=8, num_blocks=64)
    eng.skip_idle_step = skip
    st = eng.state
    assert eng.overlap and st.can_overlap() is not None
    log = []
    la, re = st.launch, st.retire

    def launch(prev=None):
        log.append(("launch", st.size))
        return la(prev)

    def retire(f):
        out = re(f)
        log.append(("retire", tuple(out[0]), tuple(out[1])))
        return out

    st.launch, st.retire = launch, retire
    for i, n in enumerate(lens):
        eng.submit(
            Request(
                i,
                f"prompt {i}",
                SamplingParams(max_tokens=n, temperature=0.0, ignore_eos=True),
            )
        )
    eng.start()
    assert ev.wait(30), "the engine stopped making progress"
    eng.stop()
    toks = {r.id: list(r.output_tokens) for r in done}
    return toks, log


def launches(log):
    return sum(1 for e in log if e[0] == "launch")


def test_a_batch_ending_together_issues_no_idle_step():
    a, la = _run(False, [6, 6, 6, 6])
    b, lb = _run(True, [6, 6, 6, 6])
    assert a == b and all(len(v) == 6 for v in b.values())
    # five decode steps make tokens 2 to 6; without the skip a sixth runs
    # for nothing and is drained (its retire gets no rows)
    assert launches(la) == 6 and launches(lb) == 5
    assert ("retire", (), ()) in la and ("retire", (), ()) not in lb


def test_rows_ending_apart_keep_every_step():
    # row 0 ends a step before the rest: the step after its last is needed
    a, la = _run(False, [5, 6, 6])
    b, lb = _run(True, [5, 6, 6])
    # rows 1 and 2 need step 5 (row 0's last was step 4): the skip leaves
    # the launches as they were
    assert a == b and launches(lb) == launches(la) == 5
    assert ("retire", (), ()) not in la and ("retire", (), ()) not in lb


def test_a_lone_short_row_ends_without_an_idle_step():
    a, la = _run(False, [2])
    b, lb = _run(True, [2])
    assert a == b and launches(lb) == 1 and launches(la) == 2


@pytest.mark.parametrize(
    "value,expect", [(None, "True"), ("0", "False"), ("1", "True")]
)
def test_flag_is_on_unless_turned_off(value, expect):
    # on by default since docs/l4_packed.md#result
    env = {k: v for k, v in os.environ.items() if k != "NANOSERVE_SKIP_IDLE_STEP"}
    if value is not None:
        env["NANOSERVE_SKIP_IDLE_STEP"] = value
    out = subprocess.run(
        [sys.executable, "-c", "import server.engine as e; print(e.SKIP_IDLE_STEP)"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip() == expect


def _rows(*rows):
    """A stand-in engine whose state holds rows of (num_output, max_tokens,
    active)."""
    import types

    reqs = [
        types.SimpleNamespace(
            num_output=n, sampling=types.SimpleNamespace(max_tokens=m)
        )
        for n, m, _ in rows
    ]
    st = types.SimpleNamespace(reqs=reqs, active=[a for _, _, a in rows])
    return types.SimpleNamespace(state=st)


@pytest.mark.parametrize(
    "rows,expect",
    [
        # every row one token short: the step in flight ends them all
        (((5, 6, True), (5, 6, True)), True),
        # one row two short: it needs the next step
        (((5, 6, True), (4, 6, True)), False),
        # a row that ended early (EOS) no longer counts
        (((5, 6, True), (2, 6, False)), True),
        # no row is near its limit
        (((1, 6, True), (1, 6, True)), False),
    ],
)
def test_all_end_next(rows, expect):
    assert FusedPagedEngine._all_end_next(_rows(*rows)) is expect


def test_the_overlap_is_kept_until_the_last_step():
    # the step before the last is still issued ahead: only the step after
    # the last one is left out
    _, lb = _run(True, [6, 6, 6, 6])
    kinds = [e[0] for e in lb]
    assert kinds == ["launch", "launch"] + ["retire", "launch"] * 3 + [
        "retire",
        "retire",
    ]
