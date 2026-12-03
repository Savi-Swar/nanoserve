"""Stop sequences and stop token ids through the real service and engine:
the text is cut before the stop, finish_reason is "stop", a stream never
emits text past the cut, and the engine's blocks come back.

Guarded (loads Qwen2.5-0.5B on CPU):
    RUN_SLOW=1 python -m pytest tests/test_stop_sequences.py -q
"""

import os

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_SLOW") != "1", reason="set RUN_SLOW=1 (loads the model)"
)

MODEL = "Qwen/Qwen2.5-0.5B"
PROMPT = "Count slowly: 1, 2, 3, 4,"
N = 16


@pytest.fixture(scope="module")
def svc():
    import torch

    from server.model import ModelRunner
    from server.service import InferenceService

    torch.set_num_threads(2)
    m = ModelRunner(MODEL, device="cpu")
    m.warmup()
    s = InferenceService(m, engine="paged", max_batch=4, num_blocks=128)
    yield s
    s.stop()


def _drain(svc, rid, st):
    return "".join(svc.stream_tokens(rid, st))


def test_stop_string_cuts_text_and_reports_stop(svc):
    full = svc.generate(PROMPT, max_tokens=N, ignore_eos=True)
    text = full["text"]
    assert full["tokens"] == N and full["finish_reason"] == "length"
    # a stop string that first occurs strictly inside the output
    mid = len(text) // 2
    stop = text[mid : mid + 3]
    idx = text.index(stop)
    assert 0 < idx < len(text) - 3

    out = svc.generate(PROMPT, max_tokens=N, ignore_eos=True, stop=[stop])
    assert out["text"] == text[:idx]
    assert out["finish_reason"] == "stop"
    assert 0 < out["tokens"] < N
    assert svc.engine.state.alloc.num_free == 128


def test_stream_never_emits_past_the_stop(svc):
    full = svc.generate(PROMPT, max_tokens=N, ignore_eos=True)["text"]
    mid = len(full) // 2
    stop = full[mid : mid + 2]
    idx = full.index(stop)
    rid, st = svc.begin_stream(PROMPT, max_tokens=N, ignore_eos=True, stop=[stop])
    joined = _drain(svc, rid, st)
    assert joined == full[:idx]
    assert st.req.stop_hit and st.req.status == "done"
    assert svc.engine.state.alloc.num_free == 128


def test_stop_token_id_ends_before_that_token(svc):
    rid, st = svc.begin_stream(PROMPT, max_tokens=N, ignore_eos=True)
    _drain(svc, rid, st)
    toks = list(st.req.output_tokens)
    assert len(toks) == N
    stop_id = toks[6]
    first = toks.index(stop_id)
    out = svc.generate(PROMPT, max_tokens=N, ignore_eos=True, stop_token_ids=[stop_id])
    assert out["tokens"] == first
    assert out["text"] == svc.m.decode_text(toks[:first])
    assert out["finish_reason"] == "stop"


def test_stop_that_never_matches_changes_nothing(svc):
    a = svc.generate(PROMPT, max_tokens=N, ignore_eos=True)
    b = svc.generate(PROMPT, max_tokens=N, ignore_eos=True, stop=["ZZZZ"])
    assert a["text"] == b["text"] and b["finish_reason"] == "length"
    rid, st = svc.begin_stream(PROMPT, max_tokens=N, ignore_eos=True, stop=["ZZZZ"])
    assert _drain(svc, rid, st) == a["text"]
