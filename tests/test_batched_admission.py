"""The paged engine admits every pending request that fits in one add()
call, so a burst of N arrivals costs one batched prefill instead of N
sequential ones, and the outputs are unchanged.

Guarded (loads Qwen2.5-0.5B on CPU):
    RUN_SLOW=1 python -m pytest tests/test_batched_admission.py -q
"""

import os
import time

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_SLOW") != "1", reason="set RUN_SLOW=1 (loads the model)"
)

MODEL = "Qwen/Qwen2.5-0.5B"
N = 6
PROMPTS = [
    "The cat",
    "Once upon a time",
    "1+1=",
    "What is the capital of France?",
    "Red green blue.",
    "print('hi')",
]


@pytest.fixture(scope="module")
def model():
    import torch

    from server.model import ModelRunner

    torch.set_num_threads(2)
    m = ModelRunner(MODEL, device="cpu")
    m.warmup()
    return m


def _naive(m, prompt):
    from server.model import sample
    from server.request import SamplingParams

    sp = SamplingParams(max_tokens=N, temperature=0.0, ignore_eos=True)
    logits, kv, cur = m.prefill(m.encode(prompt))
    toks = [sample(logits, sp)]
    while len(toks) < N:
        logits, kv, cur = m.decode(toks[-1], kv, cur)
        toks.append(sample(logits, sp))
    return toks


def _run_engine(m, prompts, **kw):
    from server.engine import ENGINES
    from server.request import Request, SamplingParams

    done = []
    eng = ENGINES["paged"](m, on_finish=lambda r: done.append(r), **kw)
    calls = []
    real_add = eng.state.add

    def spy(reqs):
        calls.append(len(reqs))
        return real_add(reqs)

    eng.state.add = spy
    reqs = [
        Request(i, p, SamplingParams(max_tokens=N, temperature=0.0, ignore_eos=True))
        for i, p in enumerate(prompts)
    ]
    # queue everything before the engine thread starts so one scheduling
    # pass sees the whole burst
    for r in reqs:
        eng.submit(r)
    eng.start()
    t0 = time.time()
    while len(done) < len(reqs) and time.time() - t0 < 120:
        time.sleep(0.05)
    eng.stop()
    return reqs, calls, eng


def test_burst_is_one_batched_prefill_and_token_exact(model):
    reqs, calls, eng = _run_engine(model, PROMPTS, max_batch=16, num_blocks=512)
    assert calls and calls[0] == len(PROMPTS), calls
    assert sum(calls) == len(PROMPTS)
    for r in reqs:
        assert r.status == "done"
        assert r.output_tokens == _naive(model, r.prompt), r.prompt
    assert eng.state.alloc.num_free == 512


def test_budget_caps_the_batch_without_overdrawing(model):
    # 24 blocks of 16 tokens: each request reserves ceil((prompt+6)/16) = 1
    # block, max_batch 4 caps the first admission at four; the remaining two
    # are admitted on a later pass once there is room
    reqs, calls, eng = _run_engine(
        model, PROMPTS, max_batch=4, num_blocks=24, block_size=16
    )
    assert calls[0] == 4, calls
    assert sum(calls) == len(PROMPTS)
    assert max(calls) <= 4
    for r in reqs:
        assert r.output_tokens == _naive(model, r.prompt), r.prompt
    assert eng.state.alloc.num_free == 24


def test_pool_smaller_than_the_burst_admits_what_fits(model):
    # 3 blocks of 16: three requests fit (one block each), three wait and
    # get admitted as the first ones release their blocks
    reqs, calls, eng = _run_engine(
        model, PROMPTS, max_batch=16, num_blocks=3, block_size=16
    )
    assert calls[0] == 3, calls
    assert sum(calls) == len(PROMPTS)
    for r in reqs:
        assert r.output_tokens == _naive(model, r.prompt), r.prompt
    assert eng.state.alloc.num_free == 3
