"""bench/lora_study.py --int8-ab: the int8 arms, their order in the scored
run, the two banks taking turns on one model, the token comparison, and the
refusal of a captured run whose int8 arms did not launch the int8 kernel."""

from __future__ import annotations

import pytest

from bench import lora_study as ls
from tests.test_lora_study import _run_main, _swap_setup

SCORED = "mixed_k,hotswap_kat,idle_ks,mixed_k8,hotswap_kat8"


def test_the_int8_arms_follow_the_others_and_parse_their_suffix():
    assert ls.INT8_CONDITIONS == ("mixed_k8", "hotswap_kat8")
    assert ls.conditions(True, True, True, True) == (
        ls.conditions(True, True, True) + ls.INT8_CONDITIONS
    )
    assert [c for c in ls.conditions(True, True, True, True) if ls.int8(c)] == list(
        ls.INT8_CONDITIONS
    )
    assert ls.arm("hotswap_kat8") == ("hotswap", True, True, True)
    assert ls.arm("mixed_k8") == ("mixed", True, False, False)
    assert ls.levers("hotswap_kat8") == (False, False)
    assert ls.levers("mixed_k8") == (False, False)
    assert ls.INT8_VS == {"mixed_k8": "mixed_k", "hotswap_kat8": "hotswap_kat"}
    assert not ls.int8("base") and not ls.int8("idle_ks")


def test_int8_ab_needs_swap_ab():
    with pytest.raises(SystemExit):
        ls.parse_args(["--kernel-ab", "--int8-ab"])
    a = ls.parse_args(["--kernel-ab", "--swap-ab", "--int8-ab"])
    assert a.int8_ab and not ls.parse_args([]).int8_ab


def test_in_the_scored_run_each_pair_runs_in_each_order_six_times_of_twelve():
    conds = ls.only(ls.conditions(True, True, True, True), SCORED)
    assert conds == (
        "base",
        "mixed_k",
        "hotswap_kat",
        "idle_ks",
        "mixed_k8",
        "hotswap_kat8",
    )
    for i8, fp in ls.INT8_VS.items():
        first = [
            o.index(i8) < o.index(fp)
            for o in (ls.rotation(conds, r) for r in range(12))
        ]
        assert sum(first) == 6, i8


def test_token_agreement_counts_identical_rows_and_the_first_difference():
    want = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    got = [[1, 2, 3], [4, 0, 6], [0, 8, 9]]
    assert ls.token_agreement(want, got) == {
        "rows": 3,
        "identical": 1,
        "first_diff": [3, 1, 0],
    }
    with pytest.raises(ValueError):
        ls.token_agreement(want, got[:2])


def test_a_captured_run_refuses_int8_arms_off_the_int8_kernel():
    steps = {c: {"graph": 5, "eager": 0, "alt": 0} for c in ("mixed_k", "mixed_k8")}
    ok = {
        "mixed_k": {"kernel": 28, "reference": 0, "int8": 0},
        "mixed_k8": {"kernel": 28, "reference": 0, "int8": 28},
    }
    assert ls.refusal(steps, True, ok) is None
    none = {**ok, "mixed_k8": {"kernel": 0, "reference": 28, "int8": 0}}
    assert "mixed_k8 did not launch only the int8 kernel" in ls.refusal(
        steps, True, none
    )
    part = {**ok, "mixed_k8": {"kernel": 28, "reference": 0, "int8": 27}}
    assert "(27 of 28, 0 reference)" in ls.refusal(steps, True, part)
    stray = {**ok, "mixed_k": {"kernel": 28, "reference": 0, "int8": 1}}
    assert ls.refusal(steps, True, stray) == "mixed_k launched the int8 kernel 1 times"
    assert ls.refusal(steps, False, none) is None  # off CUDA: nothing captured


def test_the_banks_take_turns_on_the_model():
    from server.lora import LoRABank, LoRALinear

    m, bank, a, pool, prompts = _swap_setup()
    bank.detach()
    b8 = LoRABank(
        m.model, max_adapters=bank.max_adapters, max_rank=bank.max_rank, quant="int8"
    )
    for k in range(a.adapters):
        b8.load(f"a{k}", pool[k])
    b8.apply_pending()
    b8.detach()
    bank.attach()
    attn = m.model.model.layers[0].self_attn
    ls.run_once(m, b8, "mixed_k8", prompts, a, pool)
    assert attn.q_proj is b8.layers[(0, "q_proj")] and m.lora is b8
    ls.run_once(m, bank, "mixed_k", prompts, a, pool)
    assert attn.q_proj is bank.layers[(0, "q_proj")] and m.lora is bank
    ls.run_once(m, bank, "base", prompts, a, pool)
    assert not isinstance(attn.q_proj, LoRALinear) and m.lora is None
    # the hot-swap arm on the int8 bank swaps and then restores its adapters
    _, swaps, _ = ls.run_once(m, b8, "hotswap_kat8", prompts, a, pool)
    assert swaps > 0 and sorted(b8.slots) == sorted(f"a{k}" for k in range(a.adapters))


@pytest.mark.parametrize("graphs", [False, True])
def test_the_study_runs_the_int8_arms_end_to_end(monkeypatch, tmp_path, graphs):
    seen = []
    orig = ls.run_once

    def run_once(runner, bank, cond, prompts, a, pool):
        if a.max_tokens != 4:
            seen.append((cond, bank.quant))
        return orig(runner, bank, cond, prompts, a, pool)

    monkeypatch.setattr(ls, "run_once", run_once)
    extra = ["--swap-ab", "--fixed-ab", "--int8-ab", "--only", SCORED]
    res = _run_main(
        monkeypatch, tmp_path, "cpu", *extra, *(["--graphs"] if graphs else []), runs=2
    )
    assert res["valid"] is True
    conds = list(res["conditions"])
    assert conds == [
        "base",
        "mixed_k",
        "hotswap_kat",
        "idle_ks",
        "mixed_k8",
        "hotswap_kat8",
    ]
    # every timed run on the bank its condition names
    assert len(seen) == 2 * len(conds)
    for cond, quant in seen:
        assert quant == ("int8" if ls.int8(cond) else None), cond
    assert set(res["tokens"]) == set(conds) and all(res["tokens_stable"].values())
    assert all(len(t) == 3 for t in res["tokens"].values())  # --batch 3
    assert set(res["int8_vs_fp16"]) == {"mixed_k8", "hotswap_kat8"}
    for v in res["int8_vs_fp16"].values():
        assert v["rows"] == 3 and len(v["first_diff"]) == 3
    assert res["env"]["slot_bytes"]["int8"] < res["env"]["slot_bytes"]["fp"]
    for c, row in res["conditions"].items():
        assert row["delta_launches"]["int8"] == 0, c  # no Triton launch on CPU


def test_the_study_drains_both_banks_before_any_run(monkeypatch, tmp_path):
    """As in the quality run: with async copies in flight after the loads,
    the study still sees all its adapters in both banks."""
    import torch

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
    names = []
    orig = ls.run_once

    def run_once(runner, bank, cond, prompts, a, pool):
        names.append(sorted(n for n in bank.slots if n.startswith("a")))
        return orig(runner, bank, cond, prompts, a, pool)

    monkeypatch.setattr(ls, "run_once", run_once)
    extra = ["--swap-ab", "--int8-ab", "--only", "mixed_k,mixed_k8"]
    res = _run_main(monkeypatch, tmp_path, "cpu", *extra)
    assert res["valid"] is True
    assert names and all(n == ["a0", "a1", "a2"] for n in names)
