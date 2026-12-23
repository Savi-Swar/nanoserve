"""bench/lora_study.py --quality on the tiny model: the comparison's arithmetic,
a run that leaves the model as it found it, and the wiring check: with the
int8 bank swapped for a second fp bank, int8 agrees with fp16 everywhere."""

from __future__ import annotations

import argparse
import json

import pytest
import torch

from bench import lora_study as lq
from tests.tiny import tiny_runner


def _args(**k):
    base = dict(adapters=3, rank=4, tokens=16, chunk=2, std=0.3)
    return argparse.Namespace(**{**base, **k})


def test_compare_reads_top1_kl_and_the_largest_difference():
    g = torch.Generator().manual_seed(0)
    ref = torch.randn(2, 4, 10, generator=g)
    same = lq.logit_compare(ref, ref.clone())
    assert same["top1"] == [1.0, 1.0] and same["max_diff"] == [0.0, 0.0]
    assert max(abs(v) for v in same["kl"]) < 1e-6
    got = ref.clone()
    # row 1, position 2: a new argmax 5 units above the old maximum
    got[1, 2, ref[1, 2].argmin()] = ref[1, 2].max() + 5
    c = lq.logit_compare(ref, got)
    assert c["top1"] == [1.0, 0.75]
    assert c["kl"][0] == pytest.approx(0, abs=1e-6) and c["kl"][1] > 0
    assert c["max_diff"][1] == pytest.approx(
        float(ref[1, 2].max() - ref[1, 2].min()) + 5
    )


def test_a_run_scores_every_adapter_and_leaves_the_model_plain():
    from server.lora import LoRALinear

    m = tiny_runner()
    res = lq.quality(m, _args())
    assert [r["adapter"] for r in res["adapters"]] == ["a0", "a1", "a2"]
    for r in res["adapters"]:
        assert 0.0 <= r["top1_int8"] <= 1.0 and r["kl_int8"] >= -1e-6
    p = res["pooled"]
    # at this strength the adapters move the tiny model's argmax
    assert p["top1_adapter"] < 1.0 and p["kl_adapter"] > p["kl_int8"]
    assert p["slot_bytes"]["int8"] < p["slot_bytes"]["fp"]
    attn = m.model.model.layers[0].self_attn
    assert not isinstance(attn.q_proj, LoRALinear) and m.lora is None


def test_with_two_fp_banks_int8_agrees_everywhere(monkeypatch):
    """The wiring: if the 'int8' bank is a second fp bank, the comparison
    must find no difference, so a difference it reports is the int8
    weights."""
    import server.lora

    real = server.lora.LoRABank

    def fp_only(*a, quant=None, **k):
        return real(*a, **k)

    monkeypatch.setattr(server.lora, "LoRABank", fp_only)
    res = lq.quality(tiny_runner(), _args())
    p = res["pooled"]
    assert p["top1_int8"] == 1.0 and p["max_logit_diff"] == 0.0
    assert p["top1_adapter"] < 1.0  # while the adapters still move the output


def test_main_writes_the_file(monkeypatch, tmp_path):
    import server.model

    m = tiny_runner()
    monkeypatch.setattr(server.model, "ModelRunner", lambda *a, **k: m)
    out = tmp_path / "q.json"
    args = ["--adapters", "2", "--rank", "4", "--tokens", "8", "--chunk", "2"]
    assert lq.main(["--quality", *args, "--std", "0.3", "--out", str(out)]) == 0
    d = json.loads(out.read_text())
    assert len(d["adapters"]) == 2 and d["args"]["tokens"] == 8
    assert "top1_int8" in d["pooled"] and d["env"]["device"] == "cpu"


def test_a_bank_whose_loads_copy_async_is_drained_before_rows_name_it(monkeypatch):
    """On CUDA the first loads stage into pinned buffers and land in slots
    only when their copy completes; the T4 profile's quality run read
    slots before that (KeyError 'a0'). Faked here: copies stay in flight
    until synchronized."""
    from server.lora import LoRABank
    from tests.test_lora_async_copy import FakeEvent, FakeStream, _Ctx

    monkeypatch.setattr(torch.cuda, "Stream", FakeStream)
    monkeypatch.setattr(torch.cuda, "Event", FakeEvent)
    monkeypatch.setattr(torch.cuda, "stream", _Ctx)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: None)
    monkeypatch.setattr(LoRABank, "_pinning", lambda self: True)
    monkeypatch.setattr(
        LoRABank,
        "_alloc_pinned",
        lambda self, shape, dtype: torch.zeros(shape, dtype=dtype),
    )
    res = lq.quality(tiny_runner(), _args())
    assert len(res["adapters"]) == 3
    assert any(e.syncs for e in FakeEvent.made)  # copies did go async


def test_logit_compare_is_kl_of_ref_from_got():
    # ref [0, 0] -> p = (.5, .5); got [0, ln 3] -> q = (.25, .75):
    # KL(p || q) = 0.5 ln(4/3) = 0.1438, KL(q || p) = 0.1308
    import math

    ref = torch.zeros(1, 1, 2)
    got = torch.tensor([[[0.0, math.log(3.0)]]])
    r = lq.logit_compare(ref, got)
    assert r["kl"][0] == pytest.approx(0.5 * math.log(4 / 3), rel=1e-5)
    assert r["kl"][0] != pytest.approx(0.25 * math.log(0.5) + 0.75 * math.log(1.5))
    assert r["top1"] == [0.0] and r["max_diff"][0] == pytest.approx(math.log(3.0))


def test_pool_quality_takes_the_lowest_top1_and_the_largest_diff():
    rows = [
        {"top1_int8": t, "top1_adapter": 0.5, "kl_int8": k, "kl_adapter": 0.1,
         "max_logit_diff": d}
        for t, k, d in ((1.0, 0.001, 0.2), (0.96, 0.003, 0.9), (0.99, 0.002, 0.4))
    ]  # fmt: skip
    p = lq.pool_quality(rows)
    assert p["min_top1_int8"] == 0.96 and p["max_logit_diff"] == 0.9
    assert p["top1_int8"] == pytest.approx((1.0 + 0.96 + 0.99) / 3)
    assert p["kl_int8"] == pytest.approx(0.002)


def test_token_agreement_counts_whole_rows_only():
    a = lq.token_agreement([[1, 2, 3], [4, 5], [6, 7]], [[1, 2], [4, 5], [6, 9]])
    assert a == {"rows": 3, "identical": 1, "first_diff": [2, 2, 1]}
