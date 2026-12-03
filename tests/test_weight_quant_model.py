"""Weight-only quantization on the real 0.5B (CPU).

Quantization is an approximation, so quality is gated, not exactness: int8
must stay close to the unquantized model (perplexity and top-1 agreement on
a teacher-forced reference), int4 within a looser bound. What must stay
exact is everything built on top: the paged batched engine decodes a
quantized model token-for-token like naive decoding of the same quantized
model. Thresholds carry margin over the measured 0.5B values (int8: +0.7%
perplexity, 0.99 agreement; int4: +22%, 0.84; results/weight_quant_smoke.json).

    RUN_SLOW=1 python -m pytest tests/test_weight_quant_model.py -q
"""

import os
import statistics

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_SLOW") != "1", reason="set RUN_SLOW=1 (loads the model)"
)

MODEL = "Qwen/Qwen2.5-0.5B"


@pytest.fixture(scope="module")
def reference():
    import torch

    from bench.weight_quant_study import PASSAGE, PROMPTS, greedy, perplexity, render
    from server.model import ModelRunner

    torch.set_num_threads(2)
    m = ModelRunner(MODEL, device="cpu")
    prompts = [render(m.tokenizer, p) for p in PROMPTS]
    refs = [greedy(m, p, 32) for p in prompts]
    return perplexity(m, PASSAGE), prompts, refs


@pytest.mark.parametrize(
    "mode,max_ppl_rise,min_agree", [("int8", 0.03, 0.95), ("int4", 0.40, 0.70)]
)
def test_quality_against_unquantized(reference, mode, max_ppl_rise, min_agree):
    from bench.weight_quant_study import PASSAGE, agreement, perplexity
    from server.model import ModelRunner

    base_ppl, prompts, refs = reference
    m = ModelRunner(MODEL, device="cpu", quant=mode)
    assert m.quant_report["layers"] == 24 * 7 and not m.quant_report["skipped"]
    ppl = perplexity(m, PASSAGE)
    agree = statistics.fmean(agreement(m, p, r) for p, r in zip(prompts, refs))
    assert ppl / base_ppl - 1 < max_ppl_rise, (ppl, base_ppl)
    assert agree > min_agree, agree


@pytest.mark.parametrize("mode", ["int8", "int4"])
def test_batching_stays_exact_on_a_quantized_model(mode):
    from server.model import ModelRunner, sample
    from server.paged_exec import PagedBatchState
    from server.request import Request, SamplingParams

    m = ModelRunner(MODEL, device="cpu", quant=mode)
    prompts = [
        "List three prime numbers.",
        "Write a haiku about winter.",
        "def add(a, b):",
    ]
    n = 16
    want = []
    for p in prompts:
        sp = SamplingParams(max_tokens=n, temperature=0.0, ignore_eos=True)
        logits, kv, cur = m.prefill(m.encode(p))
        toks = [sample(logits, sp)]
        while len(toks) < n:
            logits, kv, cur = m.decode(toks[-1], kv, cur)
            toks.append(sample(logits, sp))
        want.append(toks)
    reqs = [
        Request(i, p, SamplingParams(max_tokens=n, temperature=0.0, ignore_eos=True))
        for i, p in enumerate(prompts)
    ]
    st = PagedBatchState(m, num_blocks=64, block_size=16)
    st.add(reqs)
    while st.any_active:
        st.step()
    for r, w in zip(reqs, want):
        assert r.output_tokens == w, r.prompt
